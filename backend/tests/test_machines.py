import asyncio
import ipaddress
import json
import socket
import time

import pytest
from test_assistant import OLLAMA, Run, model, snap
from test_backend import web  # noqa: F401  (fixture)

import advisor
import assistant
import machines
import server
from machines import Cluster, Link, Names, Network, Workers, clean_sensors, listed_pcs, machine, neighbours, new_code, overview, rpc_hosts, strong
from providers import Provider, loaded_entry, model_entry

CODE = "K7M2-PX9T-4HWR-Q3ZD"
A, B, EVIL = ("192.168.1.2", 8792), ("192.168.1.3", 8792), ("192.168.1.66", 8792)
CARD = {"name": "Card X", "vram_used_gb": 4.0, "vram_total_gb": 24.0, "load": 7.0, "temp_c": 40.0}


def pc(name="DESK", **over):
    return machine("self", name, "192.168.1.2", "app", **{"cpu": "CPU Y", "cpu_pct": 5.0, "ram_used_gb": 10.0, "ram_total_gb": 64.0, "gpus": [CARD], "engines": ["Ollama"],
                                                           "models": ["a-7b"], "installed": 3, "tps": 12.5, **over})


def handshake(a, b, now=100.0):
    """a says hello, b answers, a sends its status, b sends its own."""
    answer = b.receive(a.pack(), A, now)
    assert a.receive(answer, B, now) is None
    for x, y, src, m in ((a, b, A, pc("DESK")), (b, a, B, pc("LAPTOP"))):
        for _, data in x.statuses(m, now):
            assert y.receive(data, src, now) is None


@pytest.fixture
def pair():
    a, b = Link(CODE, 1), Link(CODE.lower().replace("-", " "), 2)  # typed in another way, still the same code
    handshake(a, b)
    return a, b


# ------------------------------------------------------------ the protocol

def test_two_pcs_see_each_other(pair):
    a, b = pair
    m = b.machines(100)[0]
    assert (m["name"], m["address"], m["online"], m["source"], m["gpus"], m["models"], m["tps"]) == ("DESK", A[0], True, "app", [CARD], ["a-7b"], 12.5)
    assert [x["name"] for x in a.machines(100)] == ["LAPTOP"]
    assert b.receive(a.pack(), A, 101) is None  # it is already there: a hello needs no answer


def test_latency_does_not_depend_on_the_clocks():
    a, b = Link(CODE, 1), Link(CODE, 2)
    skew = 1e6  # the clocks have nothing in common
    a.receive(b.receive(a.pack(), A, 100 + skew), B, 100)
    for i in range(4):
        t = 101.0 + i
        [(_, data)] = a.statuses(pc(), t)
        b.receive(data, A, t + 0.004 + skew)
        [(_, data)] = b.statuses(pc(), t + 0.5 + skew)
        a.receive(data, B, t + 0.502)  # 4 ms there, 2 ms back
    assert a.machines(105)[0]["latency_ms"] == pytest.approx(6, abs=0.2)


def test_what_does_not_verify_is_ignored_in_silence(pair):
    a, b = pair
    good = a.pack(b.me, machines.pack_status(pc("NEW"), a.id, [0, 0]))
    other = Link("ZZ7M-2PX9-T4HW-RQ3D", 3)
    bad = [b"", b"x", b"NTL1", good[:-1], good + b"x", bytes(76), b"\xff" * 1200, b"NTL1" + b"\0" * 80, other.pack(), other.pack(b.me, b"{}"), good.ljust(1201, b"x")]
    bad += [good[:i] + bytes([good[i] ^ 1]) + good[i + 1:] for i in range(0, len(good), 7)]  # one bit changed anywhere
    for i, data in enumerate(bad):
        assert b.receive(data, EVIL, 101 + i) is None, data
    assert [m["name"] for m in b.machines(101)] == ["DESK"] and len(b.sessions) == 1
    b.receive(good, A, 200)
    assert [m["name"] for m in b.machines(200)] == ["NEW"]
    big = a.pack(b.me, b" " * 1300)  # signed, but too long
    b.receive(big, A, 201)
    assert b.sessions[a.me].seen == 200


def test_recorded_datagrams_are_worthless(pair):
    a, b = pair
    status = a.statuses(pc(), 101)[0][1]
    b.receive(status, A, 101)
    b.receive(status, EVIL, 120)  # again, later
    assert not b.machines(120)[0]["online"]
    restarted, third = Link(CODE, 2), Link(CODE, 3)
    for x in (restarted, third):  # b after a restart, and another PC with the same code
        assert x.receive(status, A, 130) is None and not x.sessions
    hello = a.pack()
    answer = restarted.receive(hello, EVIL, 131)  # this only proves that somebody is there, to who had recorded it
    assert len(answer) == len(hello) and not restarted.sessions and not restarted.machines(131)


def test_an_old_datagram_cannot_undo_a_newer_one(pair):
    a, b = pair
    old, new = a.statuses(pc("OLD"), 101)[0][1], a.statuses(pc("NEW"), 102)[0][1]
    b.receive(new, A, 102)
    b.receive(old, A, 102)
    assert b.machines(102)[0]["name"] == "NEW"


def test_answers_are_limited(pair):
    b = Link(CODE, 2)
    answers = [b.receive(Link.pack(pair[0]), ("192.168.1.9", 1000 + i), 100) for i in range(200)]
    assert sum(x is not None for x in answers) <= machines.PER_SOURCE_S
    assert sum(b.receive(pair[0].pack(), A, 100) is not None for _ in range(20)) <= machines.HELLO_REPLIES_S
    assert b.receive(pair[0].pack(), ("8.8.8.8", 8792), 105) is None  # not a private address
    assert b.receive(b.pack(), A, 105) is None  # its own broadcast comes back


def test_a_pc_that_vanishes_and_returns(pair):
    a, b = pair
    m = b.machines(100 + machines.OFFLINE_S)[0]
    assert (m["online"], m["name"], m["models"], m["tps"], m["cpu_pct"], m["gpus"][0]["load"]) == (False, "DESK", [], 0, -1, -1)
    assert not b.statuses(pc(), 110)
    again = Link(CODE, 1)  # the program was restarted: the same PC, not a second one
    handshake(again, b, 120)
    assert [m["online"] for m in b.machines(120)] == [True]
    assert not b.machines(121 + machines.FORGET_S)


def test_a_status_always_fits_and_says_nothing_private():
    long = pc("é" * 40, cpu="漢" * 48, gpus=[{**CARD, "name": "漢" * 48}] * 12, engines=["e" * 32] * 12, models=["漢" * 60] * 12)
    data = machines.pack_status(long, "0" * 12, [2 ** 53, 5000.0])
    assert len(Link(CODE, 1).pack(bytes(16), data)) <= machines.MAX_DATAGRAM
    _, info, _ = machines.read_status(data)
    assert info["models"] and info["gpus"] and info["engines"]
    eight = pc(gpus=[{**CARD, "name": "NVIDIA GeForce RTX 3090"}] * 8, models=["org/Example-32B-Instruct"] * 3)
    assert len(machines.read_status(machines.pack_status(eight, "0" * 12, [1, 1]))[1]["gpus"]) == 8
    typical = Link(CODE, 1).pack(bytes(16), machines.pack_status(pc(), "0" * 12, [12, 34.5]))
    assert len(typical) < 400
    names = ["C:\\Users\\someone\\m-7b.gguf", "/home/someone/models/m-7b", "org/m-7b:q4", "hf.co/org/m-7b", "someone/m.gguf", "~/m", "file:/x/m"]
    assert [machines.public_name(n) for n in names] == ["m-7b.gguf", "m-7b", "org/m-7b:q4", "m-7b", "m.gguf", "m", "m"]


@pytest.mark.parametrize("raw", [
    b"", b"[]", b"3", b"{", b"\xff\xfe", b"[" * 1100, b'{"id":3}', b'{"id":"../../x"}', b'{"id":"0123456789ab\\n"}'])
def test_a_broken_status_is_refused(raw):
    assert machines.read_status(raw) is None


def test_a_hostile_status_is_cut_to_size():
    raw = {"id": "0123456789ab", "name": "<b>\u202e\x1b[31m\n" + "x" * 999, "cpu": {"a": 1}, "cpu_pct": float("inf"), "ram_total_gb": int("9" * 400), "ram_used_gb": "9", "installed": True,
           "gpus": [["a", 1, 2, 3, 4], ["b"], "c", [None, -1, None, 900, float("nan")]] + [["g", 1, 1, 1, 1]] * 50, "engines": ["x" * 999, 5, "\0"], "models": "abc", "tps": -5,
           "echo": ["x"], "self": True, "source": "admin", "url": "http://evil"}
    id_, m, echo = machines.read_status(json.dumps(raw).encode())
    assert m["name"] == ("<b> [31m " + "x" * 99)[:40] and (m["cpu"], m["cpu_pct"], m["ram_total_gb"], m["ram_used_gb"], m["installed"], m["tps"]) == ("", -1, 0, 0, 0, 0)
    assert m["gpus"][1] == {"name": "", "vram_used_gb": 0, "vram_total_gb": 0, "load": -1, "temp_c": -1} and len(m["gpus"]) <= 8
    assert m["engines"] == ["x" * 32] and m["models"] == [] and echo == [-1, -1] and not {"self", "source", "url"} & set(m)


def test_sessions_and_pcs_are_bounded(monkeypatch):
    monkeypatch.setattr(machines, "MAX_SESSIONS", 20)
    b, a = Link(CODE, 2), Link(CODE, 1)
    for i in range(40):
        a.me, a.id = bytes([i + 1]) * 16, f"{i:012x}"
        b.receive(a.pack(b.me, machines.pack_status(pc(), a.id, [0, 0])), A, 100 + i)
    assert len(b.sessions) == 20 and len(b.peers) <= machines.MAX_PEERS


# ------------------------------------------------------------ the code and the switch

def test_codes():
    codes = {new_code() for _ in range(500)}
    assert len(codes) == 500 and all(strong(c) and len(c) == 19 and not set("OILU") & set(c) for c in codes)
    assert machines.normal(" k7m2-px9t 4hwr/q3zd") == machines.normal(CODE) and machines.normal("oO0iIl1") == "0001111"
    assert strong("correct horse battery staple")
    assert not any(strong(c) for c in ("", "1234", "1234567890123456", "aaaaaaaaaaaaaaaaaaaa", "abababababababababab", "abcdefghijklmnopqrst", "K7M2-PX9T-4HWR", "漢" * 30))


@pytest.fixture
def quiet(monkeypatch, tmp_path):
    """Loopback only, no broadcast, no real settings, and faster than real life."""
    for name, value in (("HOST", "127.0.0.1"), ("HELLO_S", 0.4), ("STATUS_S", 0.2), ("OFFLINE_S", 1.5)):
        monkeypatch.setattr(machines, name, value)
    monkeypatch.setattr(machines, "NETWORK_FILE", tmp_path / "x" / "network.json")
    monkeypatch.setattr(machines, "broadcasts", set)
    monkeypatch.setattr(machines, "firewall_blocks", lambda _: False)
    monkeypatch.setattr(machines, "arp_neighbours", list)
    lines = []
    monkeypatch.setattr(machines, "custom_lines", lambda: lines)
    return lines


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(ok, seconds=8.0):
    end = time.monotonic() + seconds
    while not ok() and time.monotonic() < end:
        time.sleep(0.05)
    return ok()


def test_the_switch_over_real_sockets(quiet, capfd):
    a, b, c = (Network(free_port()) for _ in range(3))
    quiet += [f"127.0.0.1:{a.port}", f"pc://127.0.0.1:{b.port}", f"pc://127.0.0.1:{c.port}"]
    a.mine, b.mine, c.mine = pc("DESK"), pc("LAPTOP"), pc("OTHER")
    try:
        assert "16" in a.set(True, "hello") and not a.enabled and not machines.NETWORK_FILE.exists()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", a.port))  # nothing listens while it is off
        assert a.set(True) == "" and strong(a.code)
        assert b.set(True, a.code) == "" and c.set(True, new_code()) == ""
        assert until(lambda: a.machines() and b.machines())
        assert [m["name"] for m in a.machines()] == ["LAPTOP"] and [m["name"] for m in b.machines()] == ["DESK"]
        assert until(lambda: 0 <= a.machines()[0]["latency_ms"] < 100)
        assert not c.machines() and until(lambda: "different code" in c.info()["problem"])
        assert json.loads(machines.NETWORK_FILE.read_text())["enabled"] is True
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:  # a stranger gets no answer, and does no harm
            s.settimeout(0.3)
            for data in (b"", b"hello", b"x" * 1300, b"x" * 20000, Link(new_code()).pack()):
                s.sendto(data, ("127.0.0.1", a.port))
            with pytest.raises((TimeoutError, ConnectionResetError)):
                s.recvfrom(2000)
        b.set(False)
        assert b.info() == {"enabled": False, "code": a.code, "problem": ""} and not b.machines()
        assert until(lambda: not a.machines()[0]["online"])
        assert a.info()["problem"] in ("", "A PC on this network uses a different code.")
        b.set(True)  # the code is remembered
        assert until(lambda: a.machines()[0]["online"], 12) and len(a.machines()) == 1
        d = Network(a.port)
        d.set(True, a.code)
        assert until(lambda: f"UDP port {a.port} cannot be used" in d.info()["problem"])
        a.close()
        assert until(lambda: d.info()["problem"] == "", 12)
        d.close()
        saved = Network(d.port)
        saved.load()
        assert saved.enabled and saved.code == a.code
        saved.close()
    finally:
        for n in (a, b, c):
            n.close()
    assert a.code not in "".join(capfd.readouterr())


def test_a_damaged_choice_leaves_the_network_off(quiet):
    machines.NETWORK_FILE.parent.mkdir()
    for raw in ("", "[]", '{"enabled": true}', '{"enabled": true, "code": 5}', '{"enabled": true, "code": "1234"}', '{"enabled": "yes", "code": "%s"}' % CODE):
        machines.NETWORK_FILE.write_text(raw)
        n = Network(1)
        n.load()
        assert not n.enabled


def test_firewall_evidence():
    rule = "v2.33|Action=Block|Active=TRUE|Dir=In|Protocol=17|App=C:\\x\\Server.exe|Name=x|"
    assert machines.firewall_blocks("c:\\X\\server.exe", [rule])
    for change in (("Block", "Allow"), ("TRUE", "FALSE"), ("Dir=In", "Dir=Out"), ("17", "6"), ("Server", "Other")):
        assert not machines.firewall_blocks("c:\\X\\server.exe", [rule.replace(*change), "", "junk|=|"])


# ------------------------------------------------------------ where to look

def test_listed_addresses():
    lines = ["192.168.1.20", "192.168.1.21:9000", "pc://studio:8800", "http://10.0.0.5:11434 key=x", "D:\\Models", "models", "192.168.1.20:99999", "pc://", "192.168.1.20"]
    assert listed_pcs(lines) == [("192.168.1.20", machines.PORT), ("192.168.1.21", 9000), ("studio", 8800), ("10.0.0.5", machines.PORT)]


def test_neighbours_come_from_the_arp_table_of_private_networks():
    table = """
Interfaccia: 192.168.1.10 --- 0x6
  Indirizzo Internet    Indirizzo fisico      Tipo
  192.168.1.20          aa-bb-cc-00-11-22     dinamico
  192.168.1.10          aa-bb-cc-00-11-23     dinamico
  192.168.1.255         ff-ff-ff-ff-ff-ff     statico
  192.168.1.254         02-bb-cc-00-11-24     dinamico
  224.0.0.22            01-00-5e-00-00-16     statico
  8.8.8.8               aa-bb-cc-00-11-25     dinamico
  999.1.1.1             aa-bb-cc-00-11-26     dinamico
"""
    assert neighbours(table, [ipaddress.ip_interface("192.168.1.10/24")]) == ["192.168.1.20", "192.168.1.254"]
    assert neighbours("", []) == []


def test_neighbour_engines_are_looked_for_rarely_and_only_when_on(monkeypatch):
    asked = []

    async def fake(hosts, ports):
        asked.append((hosts, list(ports)))
        return {"http://192.168.1.20:1234"}
    real_sleep = asyncio.sleep
    monkeypatch.setattr(machines, "open_urls", fake)
    monkeypatch.setattr(machines, "arp_neighbours", lambda: ["192.168.1.20"])
    monkeypatch.setattr(machines.asyncio, "sleep", lambda _: real_sleep(0.001))
    net, reg = Network(1), type("R", (), {})()

    async def go():
        t = asyncio.create_task(machines.find_neighbours(net, reg))
        await real_sleep(0.1)
        assert reg.nearby == set() and not asked
        net.enabled = True
        await real_sleep(0.3)
        assert reg.nearby == {"http://192.168.1.20:1234"}
        net.enabled = False
        await real_sleep(0.1)
        assert reg.nearby == set()
        net.enabled = True
        await real_sleep(0.1)
        t.cancel()
    asyncio.run(go())
    assert asked == [(["192.168.1.20"], list(machines.DEFAULT_PORTS))]


def test_open_ports_are_found():
    async def go():
        s = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
        port = s.sockets[0].getsockname()[1]
        async with s:
            return port, await machines.open_urls(["127.0.0.1"], [port, free_port()])
    port, urls = asyncio.run(go())
    assert urls == {f"http://127.0.0.1:{port}"}


# ------------------------------------------------------------ engines and workers elsewhere

class FakeNames(Names):
    def get(self, host):
        return {"192.168.1.3": ("LAPTOP", "192.168.1.3"), "nas": ("nas", "192.168.1.7")}.get(host, (host, host if machines.is_private(host) else ""))


def engine(url, kind="ollama", name="Ollama", model="a-7b", loaded=True):
    e = model_entry(model, name)
    return Provider(url, kind, name, [e], [loaded_entry(e)] if loaded else [])


def test_every_pc_appears_once(monkeypatch):
    monkeypatch.setattr(machines, "own_addresses", lambda: {"127.0.0.1", "192.168.1.2"})
    peer = {**pc("Laptop"), "id": "0123456789ab", "address": "192.168.1.3"}
    ps = [engine("http://127.0.0.1:11434"), engine("http://192.168.1.3:8000", name="vLLM", model="/srv/x/b-7b"), engine("http://nas:1234", name="LM Studio"),
          engine("http://192.168.1.7:11434", model="c"), engine("http://192.168.1.8:1", loaded=False)]
    cluster = Cluster()
    cluster.rpc = {"127.0.0.1": True, "localhost": True, "192.168.1.8": True, "192.168.1.9": False}
    me = pc()
    out = overview({**me, "self": True}, [peer], ps, {"http://nas:1234": 30.04}, cluster, FakeNames())
    assert [(m["name"], m["source"], m["online"], m["engines"], m["models"], m["installed"], m["tps"]) for m in out] == [
        ("DESK", "app", True, ["Ollama"], ["a-7b"], 3, 12.5), ("Laptop", "app", True, ["Ollama", "vLLM"], ["a-7b", "b-7b"], 3, 12.5),
        ("nas", "engine", True, ["LM Studio", "Ollama"], ["a-7b", "c"], 2, 30.0), ("192.168.1.8", "engine", True, ["Ollama", "llama.cpp RPC"], [], 1, 0),
        ("192.168.1.9", "worker", False, ["llama.cpp RPC"], [], 0, 0)]
    unknown = out[2]
    assert (unknown["cpu"], unknown["cpu_pct"], unknown["ram_total_gb"], unknown["gpus"], unknown["latency_ms"]) == ("", -1, 0, [], -1)
    contract = {"id", "name", "address", "self", "online", "source", "cpu", "cpu_pct", "ram_used_gb", "ram_total_gb", "gpus", "engines", "models", "installed", "tps", "latency_ms"}
    assert all(set(m) == contract for m in out) and len({m["id"] for m in out}) == 5 and me["engines"] == ["Ollama"]


def test_llama_cpp_workers():
    base = ["C:\\x\\llama-server.exe", "-m", "a.gguf"]
    assert rpc_hosts([*base, "--rpc", "192.168.1.8:50052, gpu-box:50053"]) == [("192.168.1.8", 50052), ("gpu-box", 50053)]
    assert rpc_hosts([*base, "--rpc=10.0.0.1:1"]) == [("10.0.0.1", 1)]
    assert rpc_hosts([*base, "--rpc"]) == rpc_hosts([*base, "--rpc", "x;y,http://z:1"]) == rpc_hosts(["geth.exe", "--rpc", "10.0.0.1:1"]) == []


def test_worker_scan_uses_the_connections_of_the_engine(monkeypatch):
    me, other = "PC\\me", "PC\\other"

    class Proc:
        read = []

        def __init__(self, pid=0):
            self.pid = pid

        def username(self):
            return other if self.pid == 2 else me

        def cmdline(self):
            Proc.read.append(self.pid)
            if self.pid == 3:
                raise machines.psutil.AccessDenied(3)
            return ["llama-server", "--rpc", {1: "10.0.0.1:5,10.0.0.2:5", 2: "10.0.0.3:5"}.get(self.pid, "x")]

        def net_connections(self, kind):
            return [type("C", (), {"raddr": type("R", (), {"ip": "10.0.0.1", "port": 5}), "status": "ESTABLISHED"})]
    monkeypatch.setattr(machines.psutil, "Process", Proc)
    monkeypatch.setattr(machines.psutil, "pids", lambda: [1, 2, 3])
    w = Workers()
    assert w.scan() == w.scan() == {"10.0.0.1": True, "10.0.0.2": False}
    assert sorted(Proc.read) == [1, 2, 3]  # each command line is read once


def test_exo_cluster(monkeypatch):
    # field names from exo's State, NodeIdentity, MemoryUsage and NodeNetworkInfo (src/exo/shared/types)
    state = {"topology": {"nodes": ["n1", "n2", "n3", 4], "connections": {}},
             "nodeIdentities": {"n1": {"friendlyName": "Studio", "chipId": "Apple M3 Ultra", "modelId": "Mac Studio"}, "n2": {"friendlyName": "Unknown", "chipId": "Unknown"}},
             "nodeMemory": {"n1": {"ramTotal": {"inBytes": 512 * 1024 ** 3}, "ramAvailable": {"inBytes": 112 * 1024 ** 3}}, "n2": {"ramTotal": 3}},
             "nodeNetwork": {"n1": {"interfaces": [{"name": "lo", "ipAddress": "127.0.0.1"}, {"name": "en0", "ipAddress": "192.168.1.9"}]}, "n2": {"interfaces": [{"ipAddress": "192.168.1.8"}]}}}
    a, b, c = machines.exo_nodes(state)
    assert (a["name"], a["cpu"], a["ram_total_gb"], a["ram_used_gb"], a["address"], a["engines"], a["source"]) == ("Studio", "Apple M3 Ultra", 512, 400, "192.168.1.9", ["exo"], "worker")
    assert (b["name"], b["cpu"], b["ram_total_gb"]) == ("192.168.1.8", "", 0) and c["name"] == "exo node"
    for bad in (None, [], {}, {"topology": 3}, {"topology": {"nodes": "abc"}}, {"topology": {"nodes": ["a"]}, "nodeMemory": [], "nodeIdentities": {"a": 5}, "nodeNetwork": {"a": {"interfaces": [None]}}}):
        machines.exo_nodes(bad)
    monkeypatch.setattr(machines, "own_addresses", set)
    cluster = Cluster()
    cluster.exo = [a, b]
    out = overview(pc(), [], [engine("http://192.168.1.9:52415", "openai", "exo")], {}, cluster, FakeNames())
    assert [(m["name"], m["source"], m["ram_total_gb"], m["engines"]) for m in out[1:]] == [("Studio", "engine", 512, ["exo"]), ("192.168.1.8", "worker", 0, ["exo"])]


# ------------------------------------------------------------ this PC, HTTP

def test_sensors_are_checked():
    s = clean_sensors({"cpu": "X\n", "cpu_pct": 12.345, "gpus": [{"name": "G", "vram_used_gb": 1, "vram_total_gb": 2, "load": None, "temp_c": "hot"}, 5] * 20})
    assert (s["cpu"], s["cpu_pct"]) == ("X", 12.35) and len(s["gpus"]) == 8 and s["gpus"][0] == {"name": "G", "vram_used_gb": 1, "vram_total_gb": 2, "load": -1, "temp_c": -1}
    assert clean_sensors([1]) == clean_sensors({"gpus": {}}) == {"cpu": "", "cpu_pct": -1, "gpus": []}


def test_the_state_has_the_machines(web, quiet):  # noqa: F811
    web.state.hardware = {"cpu": "CPU Y", "gpus": ["Card X (driver 1)"]}
    server.rebuild_models()
    me = web.get("/api/monitor/status").json()["machines"][0]
    assert (me["id"], me["self"], me["cpu"], me["gpus"][0]["name"], me["gpus"][0]["load"], me["engines"], me["models"]) == ("self", True, "CPU Y", "Card X", -1, ["ollama", "vllm"], ["a:latest", "b"])
    assert web.post("/api/monitor/sensors", json={"gpus": [CARD], "cpu": "CPU Z", "cpu_pct": 9}).json() == {"ok": True}
    assert web.post("/api/monitor/sensors", content=b"{").status_code == 400
    g = web.state.start_gen("b", "/v1/chat/completions")
    g.first_tok_t = time.perf_counter() - 1.5
    g.ts.extend([time.perf_counter()] * 40)
    server.rebuild_models()
    web.state.end_gen(g, save=False)
    me = web.get("/api/monitor/status").json()["machines"][0]
    assert (me["cpu"], me["cpu_pct"], me["gpus"], me["tps"]) == ("CPU Z", 9, [CARD], 40)
    web.state.sensors = (time.monotonic() - 60, web.state.sensors[1])  # the window was closed
    server.rebuild_models()
    assert web.state.machines[0]["gpus"][0]["load"] == -1


def test_the_code_stays_in_the_window(web, quiet, monkeypatch, capfd):  # noqa: F811
    port = free_port()
    web.state.network = Network(port)
    for bad in ([], {}, {"enabled": 1}, {"enabled": True, "code": 5}, {"enabled": True, "code": "1234"}):
        assert web.post("/api/monitor/network", json=bad).status_code == 400
    assert web.post("/api/monitor/network", json={"enabled": True}, headers={"origin": "https://evil.example"}).status_code == 403
    assert not web.state.network.enabled
    r = web.post("/api/monitor/network", json={"enabled": True}).json()
    code = r["network"]["code"]
    state = web.get("/api/monitor/status").json()
    assert strong(code) and state["network"] == {"enabled": True, "code": code, "problem": ""}
    web.post("/api/monitor/ask", json={"question": "which pc is free?"})
    sent = b"".join(x.content for x in web.seen).decode()
    assert "SENSORS" in sent and code not in sent and code not in json.dumps({k: v for k, v in state.items() if k != "network"})
    assert web.post("/api/monitor/network", json={"enabled": False}).json()["network"]["enabled"] is False
    assert code not in "".join(capfd.readouterr())


# ------------------------------------------------------------ the assistant

ON = {"enabled": True, "code": CODE, "problem": ""}


def pcs(*more, **over):
    return snap(machines=[pc(self=True), *more], network=ON, **over)


def test_pcs_come_and_go_without_flapping():
    peer = {**pc("LAPTOP"), "id": "0123456789ab"}
    away = {**peer, "online": False, "models": []}
    r = Run(pcs())
    r.tick(pcs(peer), 3)
    assert r.titles == ["PC JOINED"] and r.a.events[0]["detail"] == "LAPTOP is on your network: Card X, 20.0 of 24 GB of VRAM free, GPU at 7%, in memory: a-7b, writing at 12 tok/s."
    for s, n in ((away, 6), (peer, 5), (away, 6), (peer, 5)):
        r.tick(pcs(s), n)
    assert len(r.titles) == 1
    r.tick(pcs(away), 12)
    assert r.titles == ["PC JOINED", "PC LEFT"] and "a-7b" in r.a.events[0]["detail"]
    r.tick(pcs(peer), 3)
    r.tick(snap(machines=[pc(self=True)], network={**ON, "enabled": False}), 20)
    assert r.titles[2:] == ["PC JOINED"]  # turning the network off is not an event
    assert CODE not in json.dumps(list(r.a.events))


def test_other_pcs_are_mentioned_when_that_helps():
    peer = {**pc("BIG"), "id": "0123456789ab"}
    where = "BIG has a-7b in memory."
    assert assistant.situation(pcs(peer))["detail"].endswith(where) and assistant.situation(pcs(peer, engines=[]))["detail"].endswith(where)
    assert "BIG" not in assistant.situation(pcs({**peer, "online": False}, engines=[]))["detail"]
    assert "BIG" not in assistant.situation(pcs(peer, loaded=[model("good", 9, 9)]))["detail"]
    assert "BIG has 20 GB of VRAM free" in assistant.situation(pcs(peer, loaded=[model("heavy-30b", 18, 4)]))["detail"]
    assert "BIG" not in assistant.situation(pcs(peer, loaded=[model("huge-70b", 40, 4)]))["detail"]


@pytest.mark.parametrize("question, lang", [("which pc is faster?", "en"), ("which PC is free?", "en"), ("what are my other computers doing?", "en"), ("quale pc è più veloce?", "it"),
                                            ("quale computer è libero?", "it"), ("cosa fanno gli altri pc?", "it")])
def test_questions_about_the_pcs(question, lang):
    assert (assistant.language(question), assistant.intent(question)) == (lang, "pcs")
    peer = {**pc("BIG", tps=50.0, gpus=[{**CARD, "vram_used_gb": 1.0}]), "id": "0123456789ab"}
    text = assistant.answer(question, pcs(peer), None, "")
    assert "BIG: Card X" in text and ("Fastest right now: BIG" in text if lang == "en" else "Il più veloce adesso: BIG" in text) and ("Most VRAM free: BIG" in text or "Più VRAM libera: BIG" in text)
    assert "MY NETWORK" in assistant.answer(question, snap(), None, "")
    assert CODE not in advisor.briefing(pcs(peer), "") and '"name": "BIG"' in advisor.briefing(pcs(peer), "")


def test_questions_that_only_sound_like_it():
    for q in ("why is my pc slow?", "what can this pc run?", "how does a neural network work?", "come funziona una rete neurale?", "how is my pc?"):
        assert assistant.intent(q) != "pcs"
