"""The other PCs: those that run this program (MY NETWORK), those seen through their engines, and those that lend hardware to an engine here.

MY NETWORK is off until the user turns it on; nothing listens on the network before. PCs that hold the same code find each other and exchange
a small read-only status, one UDP datagram per second to each. How it is protected:
- Every datagram carries an HMAC-SHA256 made with a key derived from the code (scrypt). One that does not verify is dropped without an answer.
- No clock is trusted. Each run has a random session number: a status counts only if it names the session of the PC that receives it, which
  only somebody who has just heard from that PC can know, and if its counter is higher than the last one. So a recorded datagram is worthless.
- A hello (the only message that names no session) gets one answer of the same size and carries no information, so it cannot be used to amplify.
- What arrives is only ever displayed. No message can make this PC do anything, and every field is checked and cut to size first.
- It is NOT encrypted: that needs a dependency. Whoever can read the traffic of the network sees host name, hardware, loads, engine and model
  names. Prompts, answers, paths, keys and user names are never sent."""
import asyncio
import hashlib
import hmac
import ipaddress
import json
import os
import platform
import re
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import httpx
import psutil

from providers import DATA_DIR, DEFAULT_PORTS, GB, Provider, custom_lines, get_json, own_addresses

Machine = Dict[str, Any]
Address = Tuple[str, int]
NETWORK_FILE = DATA_DIR / "network.json"
PORT = int(os.environ.get("NEURAL_NETWORK_PORT", "8792"))
HOST = "0.0.0.0"  # every network of this PC, but only private senders are listened to
PRIVATE = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10", "127.0.0.0/8")]
STATUS_S, HELLO_S, OFFLINE_S, FORGET_S = 1.0, 5.0, 5.0, 600.0
SENSORS_S = 5.0   # older figures from the window are not live any more
SWEEP_S = 300.0   # how often the neighbours are asked for engines
WORKERS_S = 10.0


# ------------------------------------------------------------ what a machine looks like

def text(v: Any, limit: int) -> str:
    """Text from outside, safe to show: one line, printable characters only."""
    return " ".join("".join(c if c.isprintable() else " " for c in v[:limit * 4]).split())[:limit] if isinstance(v, str) else ""


def number(v: Any, low: float, high: float, unknown: float) -> float:
    return round(float(v), 2) if isinstance(v, (int, float)) and not isinstance(v, bool) and low <= v <= high else unknown


def texts(v: Any, count: int, limit: int) -> List[str]:
    return [t for t in (text(x, limit) for x in v[:count]) if t] if isinstance(v, list) else []


def public_name(name: Any) -> str:
    """A model name without the folder it is in: some engines use the path of the file as its name."""
    name = str(name)
    if name.count("/") > 1 or re.match(r"[~./]|[A-Za-z]:|\w+:/", name) or "\\" in name or name.lower().endswith((".gguf", ".safetensors", ".bin")):
        name = re.split(r"[\\/]", name.rstrip("\\/"))[-1]
    return text(name, 60)


def gpu(name: Any, used: Any = 0, total: Any = 0, load: Any = -1, temp: Any = -1) -> Dict[str, Any]:
    return {"name": text(name, 48), "vram_used_gb": number(used, 0, 1e5, 0.0), "vram_total_gb": number(total, 0, 1e5, 0.0),
            "load": number(load, 0, 100, -1.0), "temp_c": number(temp, 0, 200, -1.0)}


def machine(id_: str, name: str, address: str, source: str, **known: Any) -> Machine:
    return {"id": id_, "name": name, "address": address, "self": False, "online": True, "source": source, "cpu": "", "cpu_pct": -1.0,
            "ram_used_gb": 0.0, "ram_total_gb": 0.0, "gpus": [], "engines": [], "models": [], "installed": 0, "tps": 0.0, "latency_ms": -1.0, **known}


def clean_sensors(raw: Any) -> Dict[str, Any]:
    """What the window reads from the drivers once per second."""
    raw = raw if isinstance(raw, dict) else {}
    rows = [g for g in raw["gpus"][:16] if isinstance(g, dict)] if isinstance(raw.get("gpus"), list) else []
    return {"cpu": text(raw.get("cpu"), 48), "cpu_pct": number(raw.get("cpu_pct"), 0, 100, -1.0),
            "gpus": [gpu(*(g.get(k) for k in ("name", "vram_used_gb", "vram_total_gb", "load", "temp_c"))) for g in rows]}


def this_pc(sensors: Optional[Dict[str, Any]], hardware: Dict[str, Any], system: Dict[str, Any], providers: List[Provider],
            installed: List[Dict[str, Any]], tps: float) -> Machine:
    cpu_pct = psutil.cpu_percent()
    s = sensors or {"cpu": "", "cpu_pct": -1.0, "gpus": [gpu(g.split(" (driver")[0]) for g in hardware.get("gpus") or []]}
    here = [p for p in providers if not p.remote]
    return machine("self", text(platform.node(), 40) or "THIS PC", lan_address(), "app", self=True, latency_ms=0.0,
                   cpu=s["cpu"] or text(hardware.get("cpu"), 48), cpu_pct=s["cpu_pct"] if s["cpu_pct"] >= 0 else cpu_pct,
                   ram_used_gb=system["ram_used_gb"], ram_total_gb=system["ram_total_gb"], gpus=s["gpus"],
                   engines=list(dict.fromkeys(text(p.name, 32) for p in here)), models=list(dict.fromkeys(public_name(m["name"]) for p in here for m in p.loaded)),
                   installed=sum(not m.get("remote") for m in installed), tps=round(tps, 1))


# ------------------------------------------------------------ addresses

def is_private(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return a.version == 4 and any(a in n for n in PRIVATE)


def private_networks() -> List[ipaddress.IPv4Interface]:
    """The private networks this PC is connected to, without loopback."""
    up = {n for n, s in psutil.net_if_stats().items() if s.isup}
    rows = [ipaddress.ip_interface(f"{a.address}/{a.netmask}") for n, addrs in psutil.net_if_addrs().items() if n in up
            for a in addrs if a.family == socket.AF_INET and a.netmask]
    return [i for i in rows if is_private(str(i.ip)) and not i.ip.is_loopback]


def broadcasts() -> Set[str]:
    return {str(i.network.broadcast_address) for i in private_networks() if i.network.prefixlen < 31}


def lan_address() -> str:
    """The address other PCs see. Connecting a UDP socket only looks up the route: nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
        except OSError:
            return ""
    return ip if is_private(ip) and not ip.startswith("127.") else ""


class Names:
    """Host names and addresses, looked up in the background: a slow DNS server must not hold anything up."""

    def __init__(self) -> None:
        self._known: Dict[str, Tuple[float, str, str]] = {}

    def get(self, host: str) -> Tuple[str, str]:
        """(short name, address); the host itself and "" until they are known."""
        numeric = is_private(host)
        at, name, address = self._known.get(host) or (float("-inf"), host, host if numeric else "")
        if time.monotonic() - at > FORGET_S and len(self._known) < 1000:
            self._known[host] = (time.monotonic(), name, address)
            threading.Thread(target=self._look, args=(host, numeric), daemon=True).start()
        return name, address

    def _look(self, host: str, numeric: bool) -> None:
        try:
            name, address = (socket.gethostbyaddr(host)[0].split(".")[0], host) if numeric else (host, socket.gethostbyname(host))
        except (OSError, UnicodeError):
            return
        self._known[host] = (time.monotonic(), text(name, 40) if not name.isdigit() else host, address)


def listed_pcs(lines: Iterable[str]) -> List[Tuple[str, int]]:
    """Addresses in custom.txt: "192.168.1.20", "pc://name:8792", and the hosts of the servers listed there. For networks without broadcast, such as a VPN."""
    out: List[Tuple[str, int]] = []
    for line in lines:
        m = re.fullmatch(r"(?:pc://([\w.-]+)|(\d+\.\d+\.\d+\.\d+))(?::(\d{1,5}))?/?", line, re.I)
        server = re.match(r"https?://([\w.-]+)", line, re.I)
        if m or server:
            port = int(m[3] or PORT) if m else PORT
            if 0 < port < 65536:
                out.append(((m[1] or m[2]) if m else server[1], port))
    return list(dict.fromkeys(out))[:64]


# ------------------------------------------------------------ the code

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # base32 without the letters people misread


def normal(code: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", code.upper()).translate(str.maketrans("OIL", "011"))


def strong(code: str) -> bool:
    """Generated codes have 80 random bits. One typed by hand must at least not be a short, repeated or counted one."""
    c, typed = normal(code), re.sub(r"[^0-9A-Z]", "", code.upper())
    return 16 <= len(c) <= 64 and len(set(c)) >= 8 and len({ord(b) - ord(a) for a, b in zip(typed, typed[1:])}) >= 6


def new_code() -> str:
    while True:
        c = "".join(secrets.choice(ALPHABET) for _ in range(16))
        if strong(c):
            return "-".join(c[i:i + 4] for i in range(0, 16, 4))


# ------------------------------------------------------------ the messages

HEAD = struct.Struct("!4s16s16sQ")  # magic, session of the sender, session of the receiver (zero: hello), counter
MAGIC, ANYONE = b"NTL1", bytes(16)
MAC_BYTES, MAX_DATAGRAM = 32, 1200  # never split into fragments
MAX_BODY = MAX_DATAGRAM - HEAD.size - MAC_BYTES
MAX_SESSIONS, MAX_PEERS = 4096, 32
PER_SECOND, PER_SOURCE_S, HELLO_REPLIES_S = 1000, 60, 5  # datagrams read in all, checked for one address, and hellos answered to it


def pack_status(m: Machine, id_: str, echo: List[float]) -> bytes:
    body = {"id": id_, **{k: m[k] for k in ("name", "cpu", "cpu_pct", "ram_used_gb", "ram_total_gb", "installed", "tps")}, "echo": echo,
            "gpus": [[g[k] for k in ("name", "vram_used_gb", "vram_total_gb", "load", "temp_c")] for g in m["gpus"][:8]],
            "engines": m["engines"][:8], "models": m["models"][:8]}
    while True:
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace")
        if len(data) <= MAX_BODY:
            return data
        max(body["gpus"], body["engines"], body["models"], key=lambda rows: len(str(rows))).pop()


def read_status(data: bytes) -> Optional[Tuple[str, Dict[str, Any], List[float]]]:
    """(id, fields of the machine, echo). The sender knows the code, but it can still be broken or hostile."""
    try:
        raw = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not re.fullmatch(r"[0-9a-f]{12}", raw["id"]):
        return None
    gpus, echo = raw.get("gpus"), raw.get("echo")
    return raw["id"], {
        "name": text(raw.get("name"), 40) or "PC", "cpu": text(raw.get("cpu"), 48), "cpu_pct": number(raw.get("cpu_pct"), 0, 100, -1.0),
        "ram_used_gb": number(raw.get("ram_used_gb"), 0, 1e5, 0.0), "ram_total_gb": number(raw.get("ram_total_gb"), 0, 1e5, 0.0),
        "gpus": [gpu(*g) for g in gpus[:8] if isinstance(g, list) and len(g) == 5] if isinstance(gpus, list) else [],
        "engines": texts(raw.get("engines"), 8, 32), "models": texts(raw.get("models"), 8, 60),
        "installed": int(number(raw.get("installed"), 0, 1e5, 0)), "tps": number(raw.get("tps"), 0, 1e5, 0.0),
    }, [number(x, 0, 2 ** 53, -1.0) for x in echo] if isinstance(echo, list) and len(echo) == 2 else [-1.0, -1.0]


@dataclass
class Session:
    """One run of the program on another PC."""
    address: Address
    counter: int = 0       # the highest seen: anything else is a repetition
    seen: float = 0.0
    address_seen: float = 0.0
    sent: Deque[Tuple[int, float]] = field(default_factory=lambda: deque(maxlen=8))
    trips: Deque[float] = field(default_factory=lambda: deque(maxlen=5))


class Link:
    """The protocol without the socket. Times are from one steady local clock."""

    def __init__(self, code: str, port: int = PORT) -> None:
        self._key = hashlib.scrypt(normal(code).encode(), salt=b"neural-telemetry network 1", n=2 ** 14, r=8, p=1)
        self.id = self._mac(f"{platform.node()}|{uuid.getnode()}|{port}".encode())[:6].hex()  # the same after a restart, and says nothing about the PC
        self.me = secrets.token_bytes(16)
        self.sessions: Dict[bytes, Session] = {}
        self.peers: Dict[str, Tuple[bytes, Dict[str, Any]]] = {}
        self.stranger = float("-inf")  # when a PC with another code was last heard
        self._counter = 0
        self._second, self._load = 0, Counter()
        self._lock = threading.Lock()

    def _mac(self, data: bytes) -> bytes:
        return hmac.new(self._key, data, hashlib.sha256).digest()

    def pack(self, to: bytes = ANYONE, body: bytes = b"") -> bytes:
        self._counter += 1
        data = HEAD.pack(MAGIC, self.me, to, self._counter) + body
        return data + self._mac(data)

    def receive(self, data: bytes, address: Address, now: float) -> Optional[bytes]:
        """Takes in one datagram; returns the answer, if it deserves one."""
        if int(now) != self._second:
            self._second, self._load = int(now), Counter()
        self._load[address[0]] += 1
        if self._load[address[0]] > PER_SOURCE_S or not HEAD.size + MAC_BYTES <= len(data) <= MAX_DATAGRAM or not is_private(address[0]):
            return None
        if not hmac.compare_digest(self._mac(data[:-MAC_BYTES]), data[-MAC_BYTES:]):
            if data.startswith(MAGIC):
                self.stranger = now
            return None
        magic, sender, to, counter = HEAD.unpack_from(data)
        if magic != MAGIC or sender == self.me:
            return None
        s = self.sessions.get(sender)
        if to == ANYONE:
            self._load[address] += 1
            live = s is not None and now - s.seen < OFFLINE_S
            return None if live or (s and counter <= s.counter) or self._load[address] > HELLO_REPLIES_S else self.pack(sender)
        if to != self.me or (s and counter <= s.counter) or (s is None and len(self.sessions) >= MAX_SESSIONS):
            return None
        with self._lock:
            s = self.sessions.setdefault(sender, Session(address))
            s.counter, s.seen = counter, now
            if s.address != address and now - s.address_seen > 3 * STATUS_S:  # a PC on two networks must not jump between them
                s.address = address
            if s.address == address:
                s.address_seen = now
            status = read_status(data[HEAD.size:-MAC_BYTES]) if len(data) > HEAD.size + MAC_BYTES else None
            if status and (status[0] in self.peers or len(self.peers) < MAX_PEERS) and status[0] != self.id:
                id_, info, (echoed, held) = status
                self.peers[id_] = (sender, info)
                sent = next((t for n, t in s.sent if n == echoed), None)
                if sent is not None and 0 <= held <= (now - sent) * 1000:
                    s.trips.append((now - sent) * 1000 - held)
        return None

    def statuses(self, mine: Optional[Machine], now: float) -> List[Tuple[Address, bytes]]:
        """What to send this second: one status for each PC that is there."""
        out = []
        for sender, s in list(self.sessions.items()):
            if now - s.seen < OFFLINE_S:
                body = pack_status(mine, self.id, [s.counter, round((now - s.seen) * 1000, 1)]) if mine else b""
                out.append((s.address, self.pack(sender, body)))
                s.sent.append((self._counter, now))
        return out

    def machines(self, now: float) -> List[Machine]:
        out = []
        with self._lock:
            for id_, (sender, info) in list(self.peers.items()):
                s = self.sessions[sender]
                if now - s.seen > FORGET_S:
                    del self.peers[id_]
                    continue
                m = machine(id_, info["name"], s.address[0], "app", **{k: v for k, v in info.items() if k != "name"}, latency_ms=round(min(s.trips), 1) if s.trips else -1.0)
                if now - s.seen >= OFFLINE_S:  # what it was doing then is not what it is doing now
                    m.update(online=False, cpu_pct=-1.0, ram_used_gb=0.0, engines=[], models=[], tps=0.0, latency_ms=-1.0,
                             gpus=[{**g, "vram_used_gb": 0.0, "load": -1.0, "temp_c": -1.0} for g in m["gpus"]])
                out.append(m)
        return sorted(out, key=lambda m: (m["name"].lower(), m["id"]))


# ------------------------------------------------------------ the socket and the switch

def firewall_blocks(program: str, rules: Optional[Iterable[str]] = None) -> bool:
    """Windows writes a block rule when the user refuses its question. Reading the rules needs no rights."""
    if rules is None:
        if sys.platform != "win32":
            return False
        import winreg
        rules = []
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Services\SharedAccess\Parameters\FirewallPolicy\FirewallRules") as k:
                rules = [str(winreg.EnumValue(k, i)[1]) for i in range(winreg.QueryInfoKey(k)[1])]
        except OSError:
            pass
    for rule in rules:
        f = {k.lower(): v.lower() for k, _, v in (part.partition("=") for part in rule.split("|"))}
        if (f.get("action"), f.get("active"), f.get("dir")) == ("block", "true", "in") and f.get("protocol", "17") == "17" \
                and os.path.expandvars(f.get("app", "")).lower() == program.lower():
            return True
    return False


class Network:
    """MY NETWORK. Its thread is separate from the rest, so a busy moment here does not make this PC look offline to the others."""

    def __init__(self, port: int = PORT) -> None:
        self.port, self.enabled, self.code = port, False, ""
        self.mine: Optional[Machine] = None  # what is shared, renewed once per second
        self.names = Names()
        self.link: Optional[Link] = None
        self._problem, self._blocked = "", False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._switch = threading.Lock()

    def load(self) -> None:
        """Restores the user's choice."""
        try:
            raw = json.loads(NETWORK_FILE.read_text(encoding="utf-8"))
            enabled, code = raw["enabled"] is True, raw["code"]
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return
        if isinstance(code, str) and strong(code):
            self.code = code
            if enabled:
                self._start()

    def set(self, enabled: bool, code: str = "") -> str:
        """Turns the network on or off; returns what is wrong with the request, if anything. Without a code the saved one is used, or a new one is made."""
        if code and not strong(code):
            return "Use the code shown on your other PC, or one with at least 16 mixed letters and digits"
        with self._switch:
            self.close()
            self.code = text(code, 100).upper() or self.code or (new_code() if enabled else "")
            if enabled:
                self._start()
            try:
                NETWORK_FILE.parent.mkdir(parents=True, exist_ok=True)
                part = NETWORK_FILE.with_suffix(".tmp")
                part.write_text(json.dumps({"enabled": enabled, "code": self.code}), encoding="utf-8")
                part.replace(NETWORK_FILE)
            except OSError as exc:
                print(f"network choice not saved: {exc}", file=sys.stderr)
        return ""

    def _start(self) -> None:
        self.enabled, self._stop, self._problem, self._blocked = True, threading.Event(), "", False
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.enabled = False
        self._stop.set()
        if self._thread:
            self._thread.join(3)
        self.link = self._thread = None

    def machines(self) -> List[Machine]:
        link = self.link
        return link.machines(time.perf_counter()) if link else []

    def info(self) -> Dict[str, Any]:
        """For the local window only: this is the one place that shows the code."""
        problem, link = self._problem, self.link
        if self.enabled and link and not problem and not any(m["online"] for m in self.machines()):
            if self._blocked:
                problem = "Windows Firewall has a rule that blocks this program. Allow it on private networks, or other PCs cannot reach it."
            elif time.perf_counter() - link.stranger < 30:
                problem = "A PC on this network uses a different code."
        return {"enabled": self.enabled, "code": self.code, "problem": problem if self.enabled else ""}

    def _run(self, stop: threading.Event) -> None:
        link = Link(self.code, self.port)
        self.link = link
        while not stop.is_set():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    if sys.platform == "win32":  # no other program can take over the port
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    sock.bind((HOST, self.port))
                    self._problem = ""
                    self._serve(sock, link, stop)
            except OSError as exc:
                self._problem = f"UDP port {self.port} cannot be used: {exc.strerror or exc}"
                stop.wait(HELLO_S)

    def _targets(self) -> Set[Address]:
        found = {(ip, self.port) for ip in broadcasts()}
        for host, port in listed_pcs(custom_lines()):
            address = self.names.get(host)[1]
            if is_private(address):
                found.add((address, port))
        return found

    def _serve(self, sock: socket.socket, link: Link, stop: threading.Event) -> None:
        def send(address: Address, data: bytes) -> None:
            try:
                sock.sendto(data, address)
            except OSError:
                pass  # a network that is down must not stop the others

        hello = status = check = 0.0
        read = 0
        while not stop.is_set():
            now = time.perf_counter()
            if now >= hello:
                hello = now + HELLO_S
                for address in self._targets():
                    send(address, link.pack())
            if now >= status:
                status, read = now + STATUS_S, 0
                for address, data in link.statuses(self.mine, now):
                    send(address, data)
            if now >= check:
                check = now + 60
                self._blocked = firewall_blocks(sys.executable)
            sock.settimeout(max(min(hello, status) - time.perf_counter(), 0.001))
            try:
                data, address = sock.recvfrom(65535)
            except (TimeoutError, ConnectionResetError):  # reset: a PC that has just closed the program
                continue
            read += 1
            if read > PER_SECOND:  # a flood: the system drops what nobody reads
                stop.wait(max(status - time.perf_counter(), 0))
            reply = link.receive(data, address, time.perf_counter())
            if reply:
                send(address, reply)


# ------------------------------------------------------------ engines on neighbour PCs

def neighbours(table: str, networks: List[ipaddress.IPv4Interface]) -> List[str]:
    """The PCs this one has recently talked to, from the output of "arp -a" (the words around the addresses depend on the language)."""
    own = {i.ip for i in networks}
    out = []
    for ip, mac in re.findall(r"^\s*(\d+\.\d+\.\d+\.\d+)\s+([0-9a-f]{2}(?:-[0-9a-f]{2}){5})\s", table, re.M | re.I):
        try:
            a = ipaddress.ip_address(ip)
        except ValueError:
            continue
        shared = int(mac[:2], 16) & 1  # broadcast and multicast
        if not shared and a not in own and any(a in i.network and a != i.network.broadcast_address for i in networks):
            out.append(ip)
    return list(dict.fromkeys(out))[:64]


def arp_neighbours() -> List[str]:
    if sys.platform != "win32":
        return []
    try:
        table = subprocess.run(["arp", "-a"], capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return neighbours(table.decode("ascii", "replace"), private_networks())


async def open_urls(hosts: List[str], ports: Iterable[int]) -> Set[str]:
    """The usual engine ports that are open there. Only a connection, a few at a time: who is behind one is asked later."""
    slots = asyncio.Semaphore(8)

    async def one(host: str, port: int) -> Optional[str]:
        async with slots:
            try:
                _, w = await asyncio.wait_for(asyncio.open_connection(host, port), 0.6)
            except (OSError, asyncio.TimeoutError):
                return None
            w.close()
            return f"http://{host}:{port}"
    return {u for u in await asyncio.gather(*(one(h, p) for h in hosts for p in ports)) if u}


async def find_neighbours(network: Network, registry: Any) -> None:
    """While MY NETWORK is on, gives the registry the engines of the neighbour PCs as candidates."""
    last = float("-inf")
    while True:
        try:
            if not network.enabled:
                registry.nearby = set()
            elif time.monotonic() - last >= SWEEP_S:
                last = time.monotonic()  # also when turned off and on again: never more often
                found = await open_urls(await asyncio.to_thread(arp_neighbours), DEFAULT_PORTS)
                registry.nearby = found if network.enabled else set()
        except Exception as exc:
            print(f"neighbour check failed: {exc!r}", file=sys.stderr)
        await asyncio.sleep(1.0)


# ------------------------------------------------------------ PCs that lend hardware to an engine here

def rpc_hosts(command: List[str]) -> List[Address]:
    """The workers in a llama.cpp command line: --rpc host:port,host:port"""
    if not re.search(r"llama|ggml|gguf", " ".join(command), re.I):
        return []
    values = [b for a, b in zip(command, command[1:]) if a == "--rpc"] + [a[6:] for a in command if a.startswith("--rpc=")]
    return [(m[1], int(m[2])) for v in values for m in (re.fullmatch(r"([\w.-]+):(\d{1,5})", x.strip()) for x in v.split(",")) if m][:32]


class Workers:
    """Workers of llama.cpp processes of this user. They are never contacted: connected means that the engine itself holds a connection."""

    def __init__(self) -> None:
        self._known: Dict[int, Tuple[Optional[psutil.Process], List[Address]]] = {}

    def scan(self) -> Dict[str, bool]:
        """{host: whether the engine is connected to it}"""
        # shortcut: a command line is read once per process number, check the start time too if one is ever missed after a number is reused
        pids = set(psutil.pids())
        self._known = {k: v for k, v in self._known.items() if k in pids}
        for pid in pids - self._known.keys():
            p = None
            try:
                p = psutil.Process(pid)
                hosts = rpc_hosts(p.cmdline())
                self._known[pid] = (p, hosts if hosts and p.username() == psutil.Process().username() else [])
            except psutil.NoSuchProcess:
                continue
            except (psutil.Error, OSError):  # a process of somebody else
                self._known[pid] = (p, [])
        out: Dict[str, bool] = {}
        for p, hosts in self._known.values():
            if not hosts:
                continue
            try:
                peers = {(c.raddr.ip, c.raddr.port) for c in p.net_connections("tcp") if c.raddr and c.status == psutil.CONN_ESTABLISHED}
            except (psutil.Error, OSError):
                continue
            for host, port in hosts:
                there = (host, port) in peers if is_private(host) else any(port == x[1] for x in peers)
                out[host] = out.get(host, False) or there
        return out


def exo_nodes(state: Any) -> List[Machine]:
    """The PCs of an exo cluster, from its /state. Its GPU load is left out: the source does not say its unit."""
    def at(key: str, node: str) -> Dict[str, Any]:
        row = state.get(key)
        row = row.get(node) if isinstance(row, dict) else None
        return row if isinstance(row, dict) else {}

    def gb(row: Dict[str, Any], key: str) -> float:
        return number(number((row.get(key) or {}).get("inBytes") if isinstance(row.get(key), dict) else 0, 0, 1e15, 0) / GB, 0, 1e5, 0.0)

    topology = state.get("topology") if isinstance(state, dict) else None
    nodes = topology.get("nodes") if isinstance(topology, dict) else None
    out = []
    for node in nodes[:MAX_PEERS] if isinstance(nodes, list) else []:
        if not isinstance(node, str):
            continue
        who, mem, net = at("nodeIdentities", node), at("nodeMemory", node), at("nodeNetwork", node).get("interfaces")
        ips = [i.get("ipAddress") for i in net if isinstance(i, dict)] if isinstance(net, list) else []
        ip = next((x for x in ips if isinstance(x, str) and is_private(x) and not x.startswith("127.")), "")
        name, chip = (v if v != "Unknown" else "" for v in (text(who.get("friendlyName"), 40), text(who.get("chipId"), 48)))
        total = gb(mem, "ramTotal")
        out.append(machine("worker:" + text(node, 64), name or ip or "exo node", ip, "worker", cpu=chip, engines=["exo"], ram_total_gb=total,
                           ram_used_gb=round(max(total - gb(mem, "ramAvailable"), 0), 2) if "ramAvailable" in mem else 0.0))
    return out


class Cluster:
    """Everything lent to the engines known here."""

    def __init__(self) -> None:
        self.rpc: Dict[str, bool] = {}
        self.exo: List[Machine] = []

    async def follow(self, client: httpx.AsyncClient, registry: Any) -> None:
        workers = Workers()
        while True:
            try:
                self.rpc = await asyncio.to_thread(workers.scan)
                found: List[Machine] = []
                for p in [p for p in registry.online.values() if p.name.lower() == "exo"]:
                    found += exo_nodes(await get_json(client, p.url + "/state", p.key))
                self.exo = found
            except httpx.HTTPError:
                pass  # busy: what it said last still holds
            except Exception as exc:
                print(f"cluster check failed: {exc!r}", file=sys.stderr)
            await asyncio.sleep(WORKERS_S)


# ------------------------------------------------------------ all together

def overview(me: Machine, peers: List[Machine], providers: List[Provider], rates: Dict[str, float], cluster: Cluster, names: Names) -> List[Machine]:
    """Every PC once, this one first. rates: {engine url: tok/s being written through the proxy}"""
    out, own = [dict(me), *peers], own_addresses()  # me is also what is shared: only what runs here belongs in it

    def place(name: str, address: str, make: Machine) -> Machine:
        """The entry of that PC, added if it is not there yet."""
        for m in out:
            if (address and address == m["address"]) or (name and not is_private(name) and name.lower() == m["name"].split(".")[0].lower()):
                return m
        out.append(make)
        return make

    for p in providers:
        if not p.remote:
            continue
        host = urlsplit(p.url).hostname or ""
        name, address = names.get(host)
        m = place(name, address, machine("engine:" + (address or host), name, address or host, "engine"))
        m["engines"] = list(dict.fromkeys([*m["engines"], text(p.name, 32)]))
        m["models"] = list(dict.fromkeys([*m["models"], *(public_name(x["name"]) for x in p.loaded)]))
        # a PC that runs this program has already counted them
        m["installed"] = max(m["installed"], len(p.installed)) if m["source"] == "app" else m["installed"] + len(p.installed)
        m["tps"] = max(m["tps"], round(rates.get(p.url, 0.0), 1)) if m["source"] == "app" else round(m["tps"] + rates.get(p.url, 0.0), 1)
        m["online"] = True
    for host, connected in cluster.rpc.items():
        name, address = names.get(host)
        if host in own or address in own or host == "localhost":
            continue
        m = place(name, address, machine("worker:" + (address or host), name, address or host, "worker", online=connected))
        m["engines"] = list(dict.fromkeys([*m["engines"], "llama.cpp RPC"]))
    for node in cluster.exo:
        if node["address"] in own:
            continue
        m = place("", node["address"], node)  # two of them can have the same friendly name
        if m is not node and m["source"] == "engine":  # now its hardware is known
            m.update({k: node[k] for k in ("name", "cpu", "ram_used_gb", "ram_total_gb")})
    return out
