"""Recognition of engines: real replies from tests/engines/*.json, then engines that nobody could have hard-coded."""
import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest

import providers
from providers import CUSTOM, NeedsKey, Provider, Registry, Script, guess_params, guess_quant, identify, loaded_entry, model_entry, refresh, script_name, tidy_name

LOCAL = "http://127.0.0.1:9000"
LAN = "http://192.168.1.21:9000"
FILES = {f.stem: f for f in sorted((Path(__file__).parent / "engines").glob("*.json"))}
# Not engines with a list of models that can be read: refused on purpose.
REFUSED = {
    "anythingllm": "front end", "open_webui": "front end", "comfyui": "image engine without a model list",
    "stable_diffusion_webui": "image engine without a model list", "triton": "lists its models only on POST",
}
# Nothing in their replies says what they are, so on another PC they are shown without a name.
NAMELESS = {"mlx_lm", "cortex"}


def server(routes):
    """(client, list of the paths it was asked) for a server that answers with these routes only."""
    asked = []

    def handler(req):
        path = req.url.raw_path.decode()
        asked.append(path)
        r = routes.get(path, routes.get(req.url.path))
        if r is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        if "json" in r:
            return httpx.Response(r.get("status", 200), json=r["json"], headers=r.get("headers"))
        return httpx.Response(r.get("status", 200), text=r.get("text", ""), headers=r.get("headers"))
    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), asked


def ask(routes, hint="", url=LOCAL):
    client, asked = server(routes)

    async def go():
        async with client:
            p = await identify(client, url, hint)
            if p:
                assert await refresh(client, p)
            return p
    return asyncio.run(go()), asked


def js(**routes):
    """js(v1_models=...) is short for {"/v1/models": {"json": ...}}."""
    return {"/" + k.replace("__", ".").replace("_", "/"): {"json": v} for k, v in routes.items()}


def process_hint(case):
    """What the process list would say; "" when the file gives no program name but a sentence."""
    exe = re.fullmatch(r"([\w. -]+)\.exe", case["process"])
    name = exe[1] if exe else case["process"]
    return providers.hint_for(name) or (tidy_name(name) if exe and not name.startswith("python") else "")


@pytest.mark.parametrize("where", ["here", "on another PC"])
@pytest.mark.parametrize("name", FILES)
def test_real_replies(name, where):
    case = json.loads(FILES[name].read_text(encoding="utf-8"))
    routes, want = case["routes"], case["expect"]
    hint, url = (process_hint(case), LOCAL) if where == "here" else ("", LAN)
    if routes.get("/v1/models", {}).get("status") == 401:
        with pytest.raises(NeedsKey):
            ask(routes, hint, url)
        return
    p, _ = ask(routes, hint, url)
    if name in REFUSED:
        assert p is None
        return
    if name == "foundry_local_legacy" and where == "here":
        p, _ = ask(routes, "Foundry Local")  # its file gives no process name
    assert p.name in ((want["name"], "") if name in NAMELESS else (want["name"],))
    assert [m["name"] for m in p.installed] == want["models"]
    # one listed model is taken to be the one in memory when nothing is known about the server
    assert [m["name"] for m in p.loaded] == want["loaded"] or not p.name and len(want["models"]) == 1
    quant = p.installed[0]["quant"] if p.installed else ""
    # the name of the model may say more than the server does
    assert want["quant"] in (quant, quant.split(" ")[0]) or not want["quant"] and quant == guess_quant(want["models"][0])
    assert [m["context_length"] for m in p.loaded][:1] == [want["context"]] or not p.loaded


@pytest.mark.parametrize("name, never", [
    ("litellm", ["/health", "/v1/health", "/metrics"]),  # /health sends a request to every model behind it
    ("tensorrt_llm", ["/metrics"]),  # reading it empties the queue of figures
    ("foundry_local", ["/models/load", "/models/unload"]),
])
@pytest.mark.parametrize("hint", ["", "Docker", CUSTOM])
def test_pages_with_side_effects_are_not_asked(name, never, hint):
    if name not in FILES:
        pytest.skip("no replies of this engine")
    _, asked = ask(json.loads(FILES[name].read_text(encoding="utf-8"))["routes"], hint)
    assert not set(asked) & set(never)
    assert not [a for a in asked if a.startswith(("/models/load/", "/models/unload/"))]


# ------------------------------------------------------------ engines that do not exist

OPENAI = {"object": "list"}


def rows(*models):
    return {**OPENAI, "data": [m if isinstance(m, dict) else {"id": m} for m in models]}


INVENTED = {
    # names itself in owned_by, says the state in each row, camelCase keys
    "states in rows": (js(v1_models=rows(
        {"id": "zeta-9b", "owned_by": "quarkrun", "state": "IN_MEMORY", "contextLength": 65536, "maxContextLength": 131072, "quantization": "ZQ5_X", "numParameters": 9.2e9},
        {"id": "eta-3b-q6_k", "owned_by": "quarkrun", "state": "on-disk"})), "",
        ("Quarkrun", ["zeta-9b"], "ZQ5_X", "9.2B", 65536)),
    # the title says it all, the loaded model is on another page as a file path
    "title and current model": ({**js(v1_models=rows("omega-12b-exl3-3.5bpw", "psi-4b"), status={"current_model": "D:\\m\\Omega-12B-exl3-3.5bpw", "n_ctx": 12288}),
                                 "/openapi.json": {"json": {"info": {"title": "✨ Nimbus Forge API", "version": "2.4.1"}, "paths": {"/status": {}, "/v1/models": {}}}}}, "",
                                ("Nimbus Forge", ["omega-12b-exl3-3.5bpw"], "EXL3 3.5BPW", "12B", 12288)),
    # a true/false field and an object of its own, as text with units
    "own object": (js(v1_models=rows({"id": "a", "vexel": {"loaded": True, "ctx_size": "8192", "quant": {"name": "int4"}, "size": "4.5 GiB", "params": "7.1 B"}}, {"id": "b", "vexel": {"loaded": False}}),
                      health={"service": "vexel-serve", "version": "0.3"}), "", ("Vexel-serve", ["a"], "INT4", "7.1B", 8192)),
    # Prometheus only
    "metrics prefix": ({**js(v1_models=rows({"id": "x-27b-FP8", "max_model_len": 4096})), "/metrics": {"text": "# HELP process_cpu x\nprocess_cpu 1\n# HELP blitzkern:queue x\nblitzkern:queue 0\n"}}, "",
                       ("Blitzkern", ["x-27b-FP8"], "FP8", "27B", 4096)),
    # the Server header is nobody's; only the process has a name; llama.cpp style props
    "process name": (js(v1_models=rows("default"), props={"model_path": "/srv/Tau-E4B-it-UD-Q4_K_XL.gguf", "default_generation_settings": {"n_ctx": 2048}}), "Hexaflow",
                     ("Hexaflow", ["default"], "Q4_K_XL", "E4B", 2048)),
    "server header": ({"/v1/models": {"json": rows("mu-1.5b-awq"), "headers": {"server": "ferrite/1.9"}}}, "Docker", ("Docker", ["mu-1.5b-awq"], "AWQ", "1.5B", 0)),
    # a plain list of names and a page with the running ones
    "list of names": (js(v1_models=["p-7b", "q-70b"], running=["q-70b"], health={"app": {"name": "lumen core", "version": "1.0"}}), "", ("Lumen core", ["q-70b"], "", "70B", 0)),
    # imitates KoboldCpp and Ollama, but has a name
    "imitator": (js(v1_models=rows({"id": "k-8b", "owned_by": "llamacpp"}), props={"build_info": "orbitrix 3.1.4"}, api_extra_version={"result": "KoboldCpp", "version": "1.9"},
                    api_tags={"models": [{"name": "k-8b:latest", "size": 5}]}, api_version={"version": "0.9"}, api_ps={"models": []}), "",
                 ("Orbitrix", ["k-8b"], "", "8B", 0)),
    # imitates Ollama and has no name anywhere but in owned_by
    "quiet imitator": (js(v1_models=rows({"id": "k-8b", "owned_by": "mirror-lm"}), api_tags={"models": [{"name": "k-8b:latest"}]}, api_version={"version": "0.9"}), "",
                       ("Mirror-lm", ["k-8b"], "", "8B", 0)),
    # everything under a prefix of its own
    "prefix": (js(llm_v1_models=rows("r-2b"), openapi__json={"info": {"title": "Prisma Hub"}, "paths": {"/llm/v1/models": {}, "/llm/v1/chat/completions": {}}}), "",
               ("Prisma Hub", ["r-2b"], "", "2B", 0)),
    # says that nothing is loaded
    "nothing loaded": (js(v1_models=rows("only-13b"), health={"engine": "sleepy", "loaded_model": None}), "", ("Sleepy", [], "", "13B", 0)),
    # says nothing at all: no invented state, no invented name
    "silent": (js(v1_models=rows({"id": "qwen-1", "owned_by": "Qwen"}, "u-2")), CUSTOM, (CUSTOM, [], "", "", 0)),
}


@pytest.mark.parametrize("name", INVENTED)
def test_engines_nobody_heard_of(name):
    routes, hint, (engine, loaded, quant, params, context) = INVENTED[name]
    p, asked = ask(routes, hint)
    m = (p.loaded or p.installed)[0]
    assert (p.name, [x["name"] for x in p.loaded], m["quant"], m["params"], m.get("context_length", 0)) == (engine, loaded, quant, params, context)
    assert p.kind == "openai" and len(asked) == len(set(asked)) + 1 + bool(p.about_url)  # each page once, then the refresh


def test_details_that_are_stated():
    p, _ = ask(js(v1_models=rows({"id": "v-7b", "type": "embeddings"}, {"id": "w-7b", "architecture": {"input_modalities": ["text", "image"]}, "format": "gguf", "n_ctx_train": 32768}),
                  health={"service": "gem", "version": "7.1"}))
    assert [(m["task"], m["format"], m["context_max"]) for m in p.installed] == [("embedding", "", 0), ("vision", "GGUF", 32768)]
    assert p.info()["version"] == "7.1"


@pytest.mark.parametrize("data", [
    {"data": [{"id": 5}, {"id": ""}, {"id": "ok", "size": "1e999", "meta": [1], "status": {"value": 3}, "quantization": ["x"], "owned_by": {}, "max_model_len": 1e300, "capabilities": 7}]},
    {"data": [{"id": "ok", "n_ctx": "NaN", "params": {"a": {"b": {"c": {"d": 1}}}}, "state": None, "loaded": "maybe", "loaded_instances": [None], "context_length": -5}]},
    {"models": ["ok", None, 3]},
])
def test_wrong_types_do_no_harm(data):
    odd = {"json": [[[{"model": "ok", "loaded": 3}], "ok"], 7]}
    p, _ = ask({"/v1/models": {"text": json.dumps(data)}, "/props": odd, "/health": odd, "/openapi.json": {"json": {"info": 3, "paths": [1]}}, "/metrics": {"json": {"engine": 1}}})
    assert [m["name"] for m in p.installed] == ["ok"] and all(m["context_length"] == 0 for m in p.loaded)


def test_deep_or_endless_pages_end(monkeypatch):
    assert ask({"/v1/models": {"text": "[" * 100_000}})[0] is None
    monkeypatch.setattr(providers, "MAX_REPLY", 1000)
    assert ask({"/v1/models": {"text": json.dumps(rows(*(f"m{i}" for i in range(1000))))}})[0] is None


def test_a_slow_side_page_does_not_hide_the_server():
    def handler(req):
        if req.url.path == "/v1/models":
            return httpx.Response(200, json=rows("a-7b"))
        raise httpx.ReadTimeout("slow")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await identify(c, LOCAL, "Someengine")
    assert asyncio.run(go()).name == "Someengine"


def test_a_script_in_front_of_ollama_is_not_a_second_ollama():
    routes = json.loads(FILES["ollama"].read_text(encoding="utf-8"))["routes"] if "ollama" in FILES else pytest.skip("no replies of Ollama")
    assert ask(routes, Script("Acme_relay"))[0] is None and ask(routes, CUSTOM)[0] is None
    assert ask(routes, "Renamed-app")[0].kind == "ollama"  # a program: some ship Ollama under their own name


# ------------------------------------------------------------ several servers

def online(monkeypatch, servers, hints=None, nearby=(), listed=None, started_by=None):
    """The registry after two rounds, with these {url: routes} running."""
    asked = []

    def handler(req):
        url = f"{req.url.scheme}://{req.url.host}:{req.url.port}"
        asked.append(url + req.url.path)
        if url not in servers:
            raise httpx.ConnectError("gone")
        r = servers[url].get(req.url.path, {"status": 404})
        return httpx.Response(r.get("status", 200), json=r.get("json"), headers=r.get("headers"))
    monkeypatch.setattr(providers, "listening_candidates", lambda _: dict(hints or {}))
    monkeypatch.setattr(providers, "configured", lambda: dict(listed or {}))
    monkeypatch.setattr(providers, "_started_by", started_by or {})
    reg = Registry(set())
    reg.nearby = set(nearby)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            for _ in range(2):
                await reg.discover(c)
                for p in reg.online.values():
                    p.next_refresh = 0
                await reg.refresh(c)
    asyncio.run(go())
    return reg, asked, go


A, B, C = "http://127.0.0.1:1111", "http://127.0.0.1:2222", "http://127.0.0.1:3333"


def test_a_gateway_does_not_list_models_twice(monkeypatch):
    engine = js(v1_models=rows({"id": "org/a-7b", "owned_by": "vllm"}))
    gateway = js(v1_models=rows("org/a-7b", "cloud-x"), health={"service": "acme-gate"})
    reg, _, _ = online(monkeypatch, {A: engine, B: gateway}, {A: CUSTOM, B: CUSTOM})
    assert {p.name: [m["name"] for m in p.installed] for p in reg.online.values()} == {"vLLM": ["org/a-7b"], "Acme-gate": ["cloud-x"]}
    assert reg.route("org/a-7b", "v1/chat/completions").name == "vLLM"
    # nothing of its own: only a proxy, shown if the user listed it
    proxy = js(v1_models=rows("org/a-7b"), health={"service": "acme-gate"})
    assert list(online(monkeypatch, {A: engine, B: proxy}, {A: CUSTOM, B: CUSTOM})[0].online) == [A]
    assert set(online(monkeypatch, {A: engine, B: proxy}, {A: CUSTOM}, listed={B: ""})[0].online) == {A, B}


def test_the_private_engine_of_a_server_is_not_shown(monkeypatch):
    child, parent = js(v1_models=rows("file.gguf")), js(v1_models=rows("nice-name"), health={"service": "shell"})
    reg, asked, _ = online(monkeypatch, {A: parent, B: child}, {A: "Shell", B: "llama.cpp"}, started_by={B: A})
    assert list(reg.online) == [A] and not [a for a in asked if a.startswith(B)]
    # its parent is no LLM server, only something that started it
    reg, _, _ = online(monkeypatch, {A: {}, B: child}, {A: "Shell", B: "llama.cpp"}, started_by={B: A})
    assert list(reg.online) == [B]


def test_servers_on_other_pcs(monkeypatch):
    lan, locked, own = "http://192.168.1.21:11434", "http://192.168.1.22:8000", "http://192.168.1.23:11435"
    servers = {lan: js(v1_models=rows({"id": "a-7b", "owned_by": "vllm"}), props={"model_path": "/secret/a.gguf"}), locked: {"/v1/models": {"status": 401}},
               own: {"/v1/models": {"json": rows("a-7b"), "headers": {"x-neural-telemetry": "1"}}}}
    reg, asked, again = online(monkeypatch, servers, nearby=[lan, locked, own])
    assert list(reg.online) == [lan] and reg.locked == [] and reg.online[lan].remote
    assert "secret" not in str(reg.online[lan]) and "file" not in reg.online[lan].installed[0]
    assert asked.count(locked + "/v1/models") == 1  # the second round is too early to ask again
    reg.nearby, servers = set(), servers.clear()
    asyncio.run(again())
    assert not reg.online and not reg._rejected


def test_a_server_that_wants_a_key_says_what_it_is(monkeypatch):
    routes = {"/v1/models": {"status": 401}, **js(openapi__json={"info": {"title": "Vault LM"}, "paths": {}})}
    reg, _, _ = online(monkeypatch, {A: routes}, {A: CUSTOM})
    assert reg.locked == [A] and reg.locked_names == {A: "Vault LM"}


def test_chats_never_go_to_a_model_that_cannot_chat():
    def one(kind, name, can, **more):
        e = model_entry(name, kind, task=can)
        return Provider(f"http://127.0.0.1:{len(name)}", kind, kind, [e], [loaded_entry(e)], **more)
    embed, chat = one("vllm", "bge", "embedding"), one("openai", "qwen", "")
    reg = Registry(set())
    reg.online = {"1": embed}
    assert reg.route("", "v1/chat/completions") is None and reg.route("", "v1/embeddings") is embed
    reg.online = {"1": embed, "2": chat, "3": one("openai", "flux", "image", task="image")}
    assert reg.route("", "v1/chat/completions") is reg.route("unknown", "v1/chat/completions") is chat
    assert reg.route("bge", "v1/embeddings") is embed


# ------------------------------------------------------------ processes and names

@pytest.mark.parametrize("args, cwd, name", [
    (["python", "-m", "vllm.entrypoints.openai.api_server", "--model", "x"], "", "vLLM"),
    (["python", "C:\\ai\\tabbyAPI\\main.py"], "", "TabbyAPI"),
    (["python", "-X", "utf8", "server.py", "--api"], "D:\\ai\\text-generation-webui-3.2", "Text Generation WebUI"),
    (["python", "-u", "C:\\Python311\\Scripts\\litellm.exe", "--config", "c.yaml"], "", "LiteLLM"),
    (["python", "-m", "uvicorn", "glowworm.server:app", "--port", "9"], "", "Glowworm"),
    (["python", "-m", "uvicorn", "main:app"], "/srv/quiet-engine/src", "Quiet-engine"),
    (["python", "-m", "serve.server"], "C:\\x\\embermill-v0.8.0-windows-x64", "Embermill"),
    (["node", "C:\\n\\node_modules\\@acme\\pixie-serve\\dist\\cli.js"], "", "Pixie-serve"),
    (["python", "C:\\Users\\somebody\\server.py"], "", ""),  # never a person's name
    (["python", "main.py"], "C:\\Users\\somebody\\Desktop", ""),
    (["python", "-c", "from multiprocessing.spawn import spawn_main"], "C:\\x\\y", ""),
    (["python"], "", ""), ([], "", ""), (["python", "-m"], "", ""),
])
def test_script_names(args, cwd, name):
    assert script_name(args, cwd) == name


def test_processes(monkeypatch):
    """A window whose engine is a child, a python worker behind its launcher, a service that cannot be read."""
    class Proc:
        table = {1: ("glow.exe", None, []), 2: ("worker.exe", 1, []), 3: ("python.exe", 4, ["python", "-c", "x"]), 4: ("python.exe", 5, ["python", "-m", "sglang.launch_server"]),
                 5: ("explorer.exe", None, []), 6: ("svc.exe", None, None), 7: ("notes.exe", None, []), 8: ("server.exe", None, [])}

        def __init__(self, pid):
            self.pid = pid
            self._name, self._up, self._args = self.table[pid]

        def name(self):
            return self._name

        def parent(self):
            return Proc(self._up) if self._up else None

        def children(self):
            return [Proc(i) for i, row in self.table.items() if row[1] == self.pid]

        def cmdline(self):
            return self._args

        def exe(self):
            return "C:\\Program Files\\Tidepool\\bin\\server.exe"

        def cwd(self):
            if self._args is None:
                raise providers.psutil.AccessDenied(self.pid)
            return ""

        def memory_maps(self):
            self.cwd()
            return [type("M", (), {"path": "C:\\x\\" + ("ggml-base.dll" if self.pid in (2, 8) else "user32.dll")})]

    def conn(port, pid):
        return type("C", (), {"status": "LISTEN", "pid": pid, "laddr": type("L", (), {"ip": "127.0.0.1", "port": port})})
    monkeypatch.setattr(providers.psutil, "Process", Proc)
    monkeypatch.setattr(providers.psutil, "net_connections", lambda _: [conn(9000 + i, i) for i in (1, 2, 3, 6, 7, 8)] + [conn(8000, 6)])
    providers._runtimes.clear()
    found = providers.listening_candidates(set())
    assert {int(u[-4:]): h for u, h in found.items()} == {9001: "Glow", 9002: "Worker", 9003: "SGLang", 9008: "Tidepool", 8000: "Svc"}
    assert providers._started_by == {"http://127.0.0.1:9002": "http://127.0.0.1:9001"}
    providers._runtimes.clear()
    providers._started_by.clear()


@pytest.mark.parametrize("name, quant, params", [
    ("Qwen3-30B-A3B-UD-Q4_K_XL.gguf", "Q4_K_XL", "30B"), ("Model-7B.IQ3_XXS", "IQ3_XXS", "7B"), ("x-UD-TQ1_0", "TQ1_0", ""), ("llama3.2:3b-gguf-q4-km", "Q4_K_M", "3B"),
    ("m-q8_0", "Q8_0", ""), ("a-Q4_0_4_8", "Q4_0_4_8", ""), ("Qwen3-32B-GPTQ-Int4", "GPTQ INT4", "32B"), ("Qwen3-8B-AWQ", "AWQ", "8B"), ("llama-3-8b-bnb-4bit", "BNB 4BIT", "8B"),
    ("L-70B-4.25bpw-h6-exl2", "EXL2 4.25BPW", "70B"), ("Q-8B-exl3-6.0bpw", "EXL3 6.0BPW", "8B"), ("m-exl2", "EXL2", ""), ("Nemotron-9B-NVFP4", "NVFP4", "9B"), ("gpt-oss-20b-MXFP4", "MXFP4", "20B"),
    ("L-3.3-70B-Instruct-FP8-dynamic", "FP8", "70B"), ("Qwen3-8B-int4-ov", "INT4", "8B"), ("gemma-3n-E4B-it-8bit", "8BIT", "E4B"), ("BitNet-b1.58-2B-4T", "1.58BIT", "2B"), ("falcon-1.58bit", "1.58BIT", ""),
    ("Mixtral-8x7B-v0.1", "", "8X7B"), ("Qwen4-35B-A3B", "", "35B"), ("gemma-3-270m-it", "", "270M"), ("internlm-7b-chat-1m", "", "7B"), ("x-1M-context", "", ""), ("x-10m", "", ""),
    # ordinary words
    ("qwq", "", ""), ("phi-4-mini", "", ""), ("bitter-lesson", "", ""), ("orbit", "", ""), ("quantum-f1", "", ""), ("iq-test", "", ""), ("b4321", "", ""), ("printer", "", ""), ("gpt-4o", "", ""),
])
def test_names_of_models(name, quant, params):
    assert (guess_quant(name), guess_params(name)) == (quant, params)


def test_names_of_engines():
    known = {"🦙 llama.cpp Python API": "llama-cpp-python", "Jan API Server Endpoints": "Jan", "MAX Serve": "MAX", "text-generation-router": "Text Generation Inference", "january": "January",
             "jan-hq": "Jan", "uvicorn": "", "BaseHTTP/0.6 Python/3.12": "", "Qwen": "", "   ": "", "x" * 5000: "X" + "x" * 31}
    assert {k: tidy_name(k) for k in known} == known
    assert providers.engine_for("jan-hq", exact=True) == ""  # the owner of a model, not the engine
