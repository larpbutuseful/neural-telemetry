"""Finds local LLM servers and normalises what they report about their models."""
import asyncio
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx
import psutil

DATA_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "NeuralTelemetry"
CUSTOM_FILE = DATA_DIR / "custom.txt"  # the user's own servers and model folders, one per line
# Usual ports of LLM servers. Most say who they are; the label names those that do not.
DEFAULT_PORTS = {
    11434: "", 1234: "", 8080: "", 8000: "", 5001: "", 30000: "",
    1337: "Jan", 4891: "GPT4All", 5000: "Text Generation WebUI",
}
# Servers moved to another port are found through their process name.
PROCESS_HINTS = {
    "ollama": "Ollama", "lm studio": "LM Studio", "llama-server": "llama.cpp", "llamafile": "llamafile",
    "koboldcpp": "KoboldCpp", "jan": "Jan", "gpt4all": "GPT4All", "local-ai": "LocalAI", "vllm": "vLLM",
}
# These run anything, so every port they open is asked once whether it speaks the OpenAI API.
CUSTOM = "Custom server"
GENERIC_PROCESSES = {"python": CUSTOM, "node": CUSTOM, "bun": CUSTOM, "llama-swap": CUSTOM, "com.docker": "Docker", "wslrelay": "WSL", "ssh": "SSH tunnel"}
OWNERS = {"llamacpp": ("llamacpp", "llama.cpp"), "vllm": ("vllm", "vLLM"), "sglang": ("sglang", "SGLang")}
# Any other program that has loaded one of these is worth asking too, whatever it is called.
AI_RUNTIMES = ("nvcuda", "ggml", "amdhip64", "openvino")
# Words that servers use as a name without saying which engine they are.
NOT_A_NAME = {"api", "app", "custom", "engine", "fastapi", "health", "llm", "model", "none", "ok", "openai", "python", "server", "service", "unknown"}
# These servers list exactly the model they hold in memory; the others list everything installed.
SINGLE_MODEL_KINDS = {"llamacpp", "vllm", "sglang", "koboldcpp"}
RETRY_S, MAX_RETRY_S = 15.0, 120.0
# Many servers log every request: ask rarely.
REFRESH_S = {"ollama": 2.0, "metrics": 1.0}
DEFAULT_REFRESH_S = 5.0
BUSY_LIMIT_S = 600.0
GB = 1024 ** 3


@dataclass
class Provider:
    url: str
    kind: str
    name: str
    installed: List[Dict[str, Any]] = field(default_factory=list)
    loaded: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)  # engines that publish their own (kind "metrics")
    key: str = field(default="", repr=False)
    listless: bool = False  # answers chats but does not list its models
    next_refresh: float = 0.0
    last_ok: float = 0.0

    @property
    def remote(self) -> bool:
        host = urlsplit(self.url).hostname or ""
        return host not in ("127.0.0.1", "localhost", "::1") and host not in own_addresses()

    def serves(self, model: str) -> bool:
        return any(same_model(model, m["name"]) for m in self.installed)

    def info(self) -> Dict[str, Any]:
        return {"id": self.kind, "name": self.name, "url": self.url, "models": len(self.installed)}


def same_model(a: str, b: str) -> bool:
    return a.removesuffix(":latest") == b.removesuffix(":latest")


def own_addresses() -> set:
    return {a.address for rows in psutil.net_if_addrs().values() for a in rows}


def custom_lines() -> List[str]:
    try:
        lines = CUSTOM_FILE.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return []
    return [x.strip() for x in lines if x.strip() and not x.lstrip().startswith("#")]


def clean_url(url: str) -> str:
    """People paste the address their client uses, which often ends with /v1."""
    url = url.strip().rstrip("/").removesuffix("/v1").rstrip("/")
    return re.sub(r"//(localhost|0\.0\.0\.0)(?=[:/]|$)", "//127.0.0.1", url)


def configured() -> Dict[str, str]:
    """{url: API key} from NEURAL_PROVIDERS, OLLAMA_HOST and custom.txt ("http://host:port key=...")."""
    raw = [x.strip() for x in os.environ.get("NEURAL_PROVIDERS", "").split(",")]
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if host:
        parts = urlsplit(host if "://" in host else f"http://{host}")
        name = "127.0.0.1" if parts.hostname in (None, "0.0.0.0", "::") else parts.hostname
        raw.append(f"{parts.scheme}://{name}:{parts.port or 11434}")
    out: Dict[str, str] = {}
    for line in raw + custom_lines():
        m = re.fullmatch(r"(https?://\S+)(?:\s+key=(\S+))?", line, re.I)
        if m:
            out[clean_url(m[1])] = m[2] or ""
    return out


def hint_for(process_name: str) -> Optional[str]:
    n = process_name.lower().removesuffix(".exe")
    return next((label for key, label in PROCESS_HINTS.items() if n == key or n.startswith((key + "-", key + " ", key + "_"))), None)


def tidy_name(name: Any) -> str:
    """A name an engine gave itself, ready to be shown; "" when it says nothing. "engine-x 0.8.0" becomes "Engine-x"."""
    m = re.match(r"[A-Za-z][\w.+-]*(?: [A-Za-z][\w.+-]*){0,3}", name.strip()) if isinstance(name, str) else None
    name = re.sub(r"[ -]v?\d[\w.+-]*$", "", m[0])[:32] if m else ""
    if len(name) < 2 or name.lower() in NOT_A_NAME or re.match(r"b\d+", name):  # "b1234-abc" is a build number
        return ""
    known = next((label for key, label in PROCESS_HINTS.items() if key == name.lower()), None)
    return known or (name[0].upper() + name[1:] if name.islower() else name)


_runtimes: Dict[Tuple[int, float], bool] = {}


def uses_ai_runtime(p: psutil.Process) -> bool:
    """Whether a program has loaded a library that runs models. Asked once per process."""
    key = (p.pid, p.create_time())
    if key not in _runtimes:
        if len(_runtimes) > 500:
            _runtimes.clear()
        files = (re.split(r"[\\/]", m.path)[-1].lower() for m in p.memory_maps())
        _runtimes[key] = any(f.startswith(AI_RUNTIMES) for f in files)
    return _runtimes[key]


def _process_hint(pid: int, usual_port: bool = False) -> Optional[str]:
    try:
        p = psutil.Process(pid)
        name = p.name().lower()
        hint = hint_for(name)
        # Ollama and others run a private llama-server on a random port: it is not a server of its own
        parent = p.parent() if hint == "llama.cpp" else None
        if parent and hint_for(parent.name()):
            return None
        hint = hint or next((label for key, label in GENERIC_PROCESSES.items() if name.startswith(key)), None)
        if hint or not (usual_port or uses_ai_runtime(p)):
            return hint
        return tidy_name(name.removesuffix(".exe")) or CUSTOM
    except psutil.Error:
        return None


def listening_candidates(own_ports: set) -> Dict[str, str]:
    """{url: name hint} for local ports that are really open, so closed ports cost nothing."""
    ports: Dict[int, Tuple[set, Optional[int]]] = {}
    for c in psutil.net_connections("tcp"):
        if c.status == psutil.CONN_LISTEN and c.laddr.port not in own_ports:
            ports.setdefault(c.laddr.port, (set(), c.pid))[0].add(c.laddr.ip)
    found: Dict[str, str] = {}
    for port, (ips, pid) in ports.items():
        label = DEFAULT_PORTS.get(port)
        hint = label or (_process_hint(pid, label is not None) if pid else None)
        if label is not None and hint in (None, CUSTOM):
            hint = ""  # on a usual port even a script may be the real thing
        if hint is not None:
            # one address per port, or a server on both IPv4 and IPv6 would appear twice
            ip = "127.0.0.1" if ips & {"127.0.0.1", "0.0.0.0", "::"} else "::1" if "::1" in ips else min(ips)
            found[f"http://[{ip}]:{port}" if ":" in ip else f"http://{ip}:{port}"] = hint
    return found


async def fetch(client: httpx.AsyncClient, url: str, key: str = "") -> Tuple[int, Any]:
    """(HTTP status, JSON or None); status 0 means unreachable. A server that accepts the connection
    but does not answer raises ReadTimeout: it is busy, not gone."""
    try:
        r = await client.get(url, timeout=2.0, headers={"authorization": f"Bearer {key}"} if key else None)
        if "x-neural-telemetry" in r.headers:
            return 0, None  # another copy of this program: routing to it could loop
        return r.status_code, r.json() if r.status_code == 200 else None
    except httpx.ReadTimeout:
        raise
    except httpx.HTTPError:
        return 0, None
    except ValueError:
        return 200, None


async def get_json(client: httpx.AsyncClient, url: str, key: str = "") -> Any:
    return (await fetch(client, url, key))[1]


def _model_list(data: Any) -> Optional[List[Dict[str, Any]]]:
    rows = data
    if isinstance(data, dict):
        rows = data.get("data")
        if rows is None and data.get("object") == "list":
            rows = []  # Ollama without models answers null
    if not isinstance(rows, list):
        return None
    good = [m for m in rows if isinstance(m, dict) and isinstance(m.get("id"), str)]
    return good if good or (isinstance(data, dict) and not rows) else None


class NeedsKey(Exception):
    pass


async def own_name(get: Any) -> str:
    """The name an engine gives itself in the places where servers usually put one."""
    props, health, spec = await get("/props"), await get("/health"), await get("/openapi.json")
    claims = [(props, "build_info"), (health, "service"), (health, "engine"), (spec.get("info") if isinstance(spec, dict) else None, "title")]
    return next((n for d, k in claims if isinstance(d, dict) and (n := tidy_name(d.get(k)))), "")


async def identify(client: httpx.AsyncClient, url: str, hint: str, key: str = "", trusted: bool = False) -> Optional[Provider]:
    """Recognises a server from its API. Returns None for anything that is not an LLM server.
    trusted: the user listed this address, so it is accepted even if it describes nothing about itself."""
    async def get(path: str) -> Any:
        return await get_json(client, url + path, key)

    status, data = await fetch(client, url + "/v1/models", key)
    if status == 0:
        return None
    if status == 401:
        raise NeedsKey
    models = _model_list(data)
    if models is None:
        # homemade FastAPI servers often have the chat endpoint only, but describe it here
        spec = await get("/openapi.json")
        paths = spec.get("paths") if isinstance(spec, dict) else None
        if trusted or (isinstance(paths, dict) and "/v1/chat/completions" in paths):
            return Provider(url, "openai", await own_name(get) or hint, key=key, listless=True)
        return None
    # Engines that publish live figures as JSON are measured without the proxy. Asked first: they may also imitate other servers.
    metrics = await get("/metrics")
    if isinstance(metrics, dict) and all(isinstance(metrics.get(k), t) for k, t in (("engine", dict), ("live", dict), ("requests", list))):
        return Provider(url, "metrics", await own_name(get) or tidy_name(metrics["engine"].get("name")) or hint, key=key)
    # KoboldCpp also emulates the Ollama API, so it must be checked first.
    kobold = await get("/api/extra/version")
    if isinstance(kobold, dict) and kobold.get("result") == "KoboldCpp":
        return Provider(url, "koboldcpp", "KoboldCpp", key=key)
    tags = await get("/api/tags")
    if isinstance(tags, dict) and isinstance(tags.get("models"), list) and await get("/api/version"):
        # Ollama is never a script: this is a proxy in front of it, and would list everything twice
        return Provider(url, "ollama", "Ollama", key=key) if hint != CUSTOM else None
    lms = _model_list(await get("/api/v0/models"))
    if lms is not None and all("state" in m for m in lms):
        return Provider(url, "lmstudio", "LM Studio", key=key)
    for m in models:
        if isinstance(m.get("owned_by"), str) and m["owned_by"] in OWNERS:
            return Provider(url, *OWNERS[m["owned_by"]], key=key)
    return Provider(url, "openai", await own_name(get) or hint, key=key)


def model_entry(name: str, provider: str, size: float = 0, quant: str = "", params: str = "", family: str = "",
                manage: bool = False) -> Dict[str, Any]:
    return {"name": name, "provider": provider, "size_gb": round(size / GB, 2), "quant": quant or guess_quant(name),
            "params": params or guess_params(name), "family": family, "can_manage": manage, "active": False}


def loaded_entry(base: Dict[str, Any], context: int = 0, vram: Optional[float] = None, expires: str = "") -> Dict[str, Any]:
    size = base["size_gb"]
    known = vram is not None and size > 0
    vram_gb = round(vram / GB, 2) if known else 0.0
    pct = round(vram_gb / size * 100, 1) if known else 0.0
    return {**base, "active": True, "context_length": int(context or 0), "expires_at": expires, "split_known": known,
            "vram_gb": vram_gb, "ram_gb": round(max(size - vram_gb, 0), 2) if known else 0.0,
            "gpu_pct": pct, "cpu_pct": round(100 - pct, 1) if known else 0.0}


def guess_quant(name: str) -> str:
    m = re.search(r"(?<![a-z0-9])(i?q\d(?:_[a-z0-9]+)*|bf16|f16|f32|fp8|[48]bit|int[48]|awq|gptq|nvfp4|mxfp4|exl[23]|bnb|hqq|aqlm)(?![a-z0-9])", name, re.I)
    return m.group(1).upper() if m else ""


def guess_params(name: str) -> str:
    m = re.search(r"(?<![a-z0-9.])((?:\d+x)?\d+(?:\.\d+)?[bm])(?![a-z0-9])", name, re.I)
    return m.group(1).upper() if m else ""


def model_file(props: Any) -> str:
    path = props.get("model_path") if isinstance(props, dict) else None
    return re.split(r"[\\/]", path)[-1] if isinstance(path, str) else ""


def format_params(n: Any) -> str:
    n = float(n or 0)
    return f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M" if n else ""


async def refresh(client: httpx.AsyncClient, p: Provider) -> bool:
    """Updates the provider's model lists. False means it stopped answering."""
    if p.kind == "ollama":
        tags, ps = await asyncio.gather(get_json(client, p.url + "/api/tags", p.key), get_json(client, p.url + "/api/ps", p.key))
        if not isinstance(tags, dict):
            return False

        def entry(m: Dict[str, Any]) -> Dict[str, Any]:
            d = m.get("details") or {}
            return model_entry(m.get("name") or m.get("model") or "?", p.name, m.get("size") or 0,
                               d.get("quantization_level") or "", d.get("parameter_size") or "", d.get("family") or "", True)
        p.installed = [entry(m) for m in tags.get("models") or []]
        p.loaded = [loaded_entry(entry(m), m.get("context_length") or 0, m.get("size_vram") or 0, m.get("expires_at") or "")
                    for m in (ps or {}).get("models") or []]
    elif p.kind == "lmstudio":
        rows = _model_list(await get_json(client, p.url + "/api/v0/models", p.key))
        if rows is None:
            return False
        pairs = [(m, model_entry(m["id"], p.name, 0, m.get("quantization") or "", "", m.get("arch") or "")) for m in rows]
        p.installed = [e for _, e in pairs]
        p.loaded = [loaded_entry(e, m.get("loaded_context_length") or m.get("max_context_length") or 0)
                    for m, e in pairs if m.get("state") == "loaded"]
    elif p.kind == "metrics":
        m, props = await asyncio.gather(get_json(client, p.url + "/metrics", p.key), get_json(client, p.url + "/props", p.key))
        if not isinstance(m, dict) or not isinstance(m.get("engine"), dict):
            return False
        p.metrics = m
        eng = m["engine"]
        file = model_file(props)
        e = model_entry(str(eng.get("model") or file or "model"), p.name, 0, str(eng.get("quant") or "") or guess_quant(file), guess_params(file))
        p.installed, p.loaded = [e], [loaded_entry(e, eng.get("max_context") or eng.get("context") or 0)]
    else:
        status, data = await fetch(client, p.url + "/v1/models", p.key)
        if p.listless:
            return status > 0
        rows = _model_list(data)
        if rows is None:
            return False
        props = await get_json(client, p.url + "/props", p.key) if p.kind == "llamacpp" else None
        n_ctx = ((props or {}).get("default_generation_settings") or {}).get("n_ctx")
        installed, loaded = [], []
        for r in rows:
            meta = r["meta"] if isinstance(r.get("meta"), dict) else {}
            file = model_file(props) if len(rows) == 1 else ""  # an alias such as "my-model" says nothing, its file name does
            e = model_entry(r["id"], p.name, meta.get("size") or 0, guess_quant(r["id"]) or guess_quant(file), format_params(meta.get("n_params")))
            installed.append(e)
            # llama.cpp in router mode lists every model and says which ones are loaded
            state = (r.get("status") or {}).get("value") if isinstance(r.get("status"), dict) else None
            # a custom server that lists one model is taken to be running it
            if (p.kind in SINGLE_MODEL_KINDS or len(rows) == 1) and state in (None, "loaded"):
                loaded.append(loaded_entry(e, n_ctx or r.get("max_model_len") or meta.get("n_ctx_train") or 0))
        p.installed, p.loaded = installed, loaded
    remote = p.remote
    for m in p.installed + p.loaded:
        m["url"], m["remote"] = p.url, remote
        if remote and "vram_gb" in m:  # its memory is not this PC's memory
            m.update(split_known=False, vram_gb=0.0, ram_gb=0.0, gpu_pct=0.0, cpu_pct=0.0)
    for m in p.installed:
        m["active"] = any(same_model(m["name"], x["name"]) for x in p.loaded)
    return True


class Registry:
    """The providers currently online."""

    def __init__(self, own_ports: set) -> None:
        self.own_ports = own_ports
        self.online: Dict[str, Provider] = {}
        self.locked: List[str] = []  # servers that want an API key
        self._rejected: Dict[str, Tuple[float, float]] = {}  # url: (when to ask again, current delay)

    def _is_self(self, url: str) -> bool:
        u = urlsplit(url)
        return u.hostname in ("127.0.0.1", "localhost", "::1") and u.port in self.own_ports

    async def discover(self, client: httpx.AsyncClient) -> None:
        found = await asyncio.to_thread(listening_candidates, self.own_ports)
        listed = {u: k for u, k in (await asyncio.to_thread(configured)).items() if not self._is_self(u)}  # OLLAMA_HOST often points at this proxy
        for u in listed:
            found.setdefault(u, CUSTOM)
        for u, p in list(self.online.items()):
            if p.key != listed.get(u, ""):
                del self.online[u]  # the user changed its key
        # a server that was restarted gets a fresh chance
        self._rejected = {u: v for u, v in self._rejected.items() if u in found}
        self.locked = [u for u in self.locked if u in found and u not in self.online]
        now = asyncio.get_running_loop().time()

        async def try_one(url: str, hint: str) -> None:
            try:
                p = await identify(client, url, "" if url in listed and hint == CUSTOM else hint, listed.get(url, ""), url in listed)
                if url in self.locked:
                    self.locked.remove(url)
                if p:
                    p.name = p.name or CUSTOM
                    if await refresh(client, p):
                        p.last_ok = now
                        self.online[url] = p
                        self._rejected.pop(url, None)
                        return
            except NeedsKey:
                if url not in self.locked:
                    self.locked.append(url)
            except httpx.ReadTimeout:
                pass
            except Exception as exc:  # one odd server must not hide the others
                print(f"{url} not understood: {exc!r}", file=sys.stderr)
            delay = RETRY_S if url in listed else min(self._rejected.get(url, (0, RETRY_S / 2))[1] * 2, MAX_RETRY_S)
            self._rejected[url] = (now + delay, delay)

        await asyncio.gather(*(try_one(u, h) for u, h in found.items() if u not in self.online and now >= self._rejected.get(u, (0, 0))[0]))

    async def refresh(self, client: httpx.AsyncClient) -> None:
        now = asyncio.get_running_loop().time()

        async def one(p: Provider) -> None:
            p.next_refresh = now + REFRESH_S.get(p.kind, DEFAULT_REFRESH_S)
            try:
                if await refresh(client, p):
                    p.last_ok = now
                    return
            except httpx.ReadTimeout:
                if now - p.last_ok < BUSY_LIMIT_S:
                    return  # simple servers answer nothing else while they generate
            except Exception as exc:
                print(f"{p.url} not understood: {exc!r}", file=sys.stderr)
            self.online.pop(p.url, None)

        await asyncio.gather(*(one(p) for p in list(self.online.values()) if now >= p.next_refresh))

    def route(self, model: str, path: str) -> Optional[Provider]:
        """Picks the server for a request: native API first, then whoever has the model, then any loaded one."""
        # custom servers last: a gateway such as LiteLLM repeats the models of the servers behind it
        ps = sorted(self.online.values(), key=lambda p: p.kind == "openai")
        if path.startswith(("api/v0/", "api/v1/")):
            ps = [p for p in ps if p.kind == "lmstudio"] or ps
        elif path.startswith("api/") or not path:
            ps = [p for p in ps if p.kind == "ollama"] or ps
        if model:
            owners = [p for p in ps if p.serves(model)]
            active = [p for p in owners if any(same_model(model, m["name"]) for m in p.loaded)]
            unlisted = [p for p in ps if p.listless]
            if active or owners or unlisted:
                return (active or owners or unlisted)[0]
        return next((p for p in ps if p.loaded), ps[0] if ps else None)
