"""Finds local LLM servers and normalises what they report about their models."""
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Set, Tuple
from urllib.parse import urlsplit

import httpx
import psutil

DATA_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "NeuralTelemetry"
CUSTOM_FILE = DATA_DIR / "custom.txt"  # the user's own servers and model folders, one per line
# Usual ports of LLM servers: asked whatever program owns them. An engine is never named after its port.
DEFAULT_PORTS = {1234, 1337, 2242, 4000, 4891, 5000, 5001, 7997, 8000, 8080, 9997, 10002, 11434, 12434, 13305, 18181, 23333, 30000, 39281, 52415, 52625}


class Engine(NamedTuple):
    names: str            # how its process, script, title, owned_by or metrics call it, separated by "|"
    kind: str = "openai"  # "openai" also means: do not count on it saying which model is in memory
    lists: str = ""       # its model list holds what is in "memory", "installed" or served "elsewhere"; "" = not known
    about: str = ""       # the page that tells what is loaded, or how
    task: str = ""        # only for engines that do not chat


# An engine that is not here is recognised by what it says about itself. This only adds what these do not say.
ENGINES = {
    "Ollama": Engine("ollama", "ollama", "installed"),
    "LM Studio": Engine("lm studio|lm-studio|lmstudio", "lmstudio", "installed"),
    "llama.cpp": Engine("llama.cpp|llamacpp|llama-server", "llamacpp", "memory", "/props"),
    "llamafile": Engine("llamafile", "llamacpp", "memory", "/props"),
    "llama-cpp-python": Engine("llama.cpp python|llama-cpp-python|llama_cpp"),
    "KoboldCpp": Engine("koboldcpp", "koboldcpp", "memory", "/props"),
    "vLLM": Engine("vllm", "vllm", "memory"),
    "SGLang": Engine("sglang", "sglang", "memory"),
    "Text Generation WebUI": Engine("text generation webui|text-generation-webui|textgen", lists="memory"),
    "Text Generation Inference": Engine("text generation inference|text-generation-router|text-generation-launcher|tgi", lists="memory", about="/info"),
    "TabbyAPI": Engine("tabbyapi", lists="installed", about="/v1/model"),
    "TensorRT-LLM": Engine("tensorrt_llm|tensorrt-llm|trtllm-serve", lists="memory"),
    "OpenVINO Model Server": Engine("ovms|openvino model server", lists="memory"),
    "NVIDIA NIM": Engine("nvidia nim", lists="memory"),
    "LMDeploy": Engine("lmdeploy", lists="memory"),
    "Aphrodite": Engine("aphrodite|pygmalionai", lists="memory"),
    "Sonar": Engine("sonar", lists="memory"),
    "DeepSpeed-MII": Engine("deepspeed-mii|mii", lists="memory"),
    "FastChat": Engine("fastchat", lists="memory"),
    "GPUStack": Engine("gpustack", lists="memory"),
    "Xinference": Engine("xinference", lists="memory"),
    "KTransformers": Engine("ktransformers"),
    "mistral.rs": Engine("mistral.rs|mistralrs"),
    "oMLX": Engine("omlx", lists="installed", about="/v1/models/status"),
    "MLX LM": Engine("mlx_lm|mlx-lm", lists="installed"),
    "Transformers": Engine("transformers", lists="installed"),
    "Jan": Engine("jan", lists="installed"),
    "GPT4All": Engine("gpt4all", lists="installed"),
    "Cortex": Engine("cortex", lists="installed"),
    "LocalAI": Engine("localai|local-ai", lists="installed", about="/api/ps"),
    "Lemonade": Engine("lemonade|lemonadeserver|lemond", lists="installed", about="/v1/health"),
    "llama-swap": Engine("llama-swap", lists="installed", about="/running"),
    "Docker Model Runner": Engine("docker model runner|model-runner", lists="installed", about="/engines/ps"),
    "FastFlowLM": Engine("fastflowlm|flm", lists="installed", about="/api/ps"),
    "Foundry Local": Engine("foundry|inference.service.agent", lists="installed", about="/models/loaded?details=true"),
    "GenieX": Engine("geniex", lists="installed", about="/status"),
    "Exo": Engine("exo", lists="installed", about="/ollama/api/ps"),
    "LiteLLM": Engine("litellm", lists="elsewhere"),
    "Infinity": Engine("infinity|infinity_emb", lists="memory", task="embedding"),
    "Text Embeddings Inference": Engine("text embeddings inference|text-embeddings-router", lists="memory", about="/info", task="embedding"),
    "stable-diffusion.cpp": Engine("sd-server|sd-cpp-local|stable-diffusion.cpp", lists="installed", task="image"),
}
# Values of owned_by that belong to one engine without being its name.
OWNERS = {"library": "Ollama", "organization_owner": "LM Studio", "organization-owner": "LM Studio", "humanity": "GPT4All", "docker": "Docker Model Runner"}
# Engines that never say their name but have a page, or a field in a page, that nobody else has.
PATH_SIGNS = {"/v1/internal/model/info": "Text Generation WebUI", "/load_model": "Transformers", "/health/liveliness": "LiteLLM"}
PAGE_SIGNS = [("/.well-known/localai.json", "endpoints", "LocalAI"), ("/status", "modelCachePath", "Foundry Local"), ("/status", "keepalive_seconds", "GenieX")]
# Engines without /v1/models: (page, a key only they have, name, page with their models, page with the loaded ones).
OTHER_APIS = [("/info", "model_type", "Text Embeddings Inference", "/info", ""),
              ("/openai/status", "ModelDirPath", "Foundry Local", "/openai/models", "/openai/loadedmodels")]
LITELLM_CREATED = 1677610602  # it gives every model this date
# Where servers usually say what is in memory; asked once, then only the one that answered.
ABOUT_PATHS = ("/props", "/health", "/running", "/api/ps", "/v1/model", "/status", "/info")
# These run anything, so every port they open is asked once whether it speaks the OpenAI API.
CUSTOM = "Custom server"
GENERIC_PROCESSES = {"python": CUSTOM, "pythonw": CUSTOM, "node": CUSTOM, "deno": CUSTOM, "bun": CUSTOM,
                     "com.docker": "Docker", "podman": "Podman", "gvproxy": "Podman", "wslrelay": "WSL", "ssh": "SSH tunnel"}
TUNNELS = {"Docker", "Podman", "WSL", "SSH tunnel"}  # the engine is behind them, so their name says nothing
# Any other program that has loaded one of these is worth asking too, whatever it is called.
AI_RUNTIMES = ("nvcuda", "ggml", "amdhip64", "openvino", "llama.", "torch_cpu", "onnxruntime", "ctranslate2")
# Words that servers use as a name without saying which engine they are.
NOT_A_NAME = {"api", "app", "custom", "engine", "fastapi", "health", "llm", "model", "none", "ok", "openai", "python", "server", "service", "unknown",
              "admin", "ai", "basehttp", "caddy", "default", "express", "gunicorn", "hypercorn", "inference", "kestrel", "local", "me", "microsoft-httpapi",
              "models", "nginx", "null", "organization", "owner", "remote", "self", "simplehttp", "swagger", "system", "test", "tornadoserver", "true",
              "user", "uvicorn", "waitress", "werkzeug",
              # makers of models: a server that repeats one says who made the model, not what runs it
              "alibaba", "anthropic", "cohere", "deepseek", "google", "huggingface", "meta", "microsoft", "mistral", "mistralai", "nvidia", "qwen", "xai"}
# Names of scripts, modules and folders that say nothing about the program inside.
PLAIN = NOT_A_NAME | {"backend", "bin", "build", "chat", "cli", "core", "cmd", "dist", "entrypoints", "env", "index", "launch", "launcher", "lib", "main", "master",
                      "my", "proxy", "release", "run", "script", "scripts", "serve", "src", "start", "tools", "ui", "venv", "web", "webui", "x"}
# Folders that hold many projects or belong to a person: the walk up a path ends here.
PLACES = {"appdata", "code", "desktop", "dev", "documents", "downloads", "git", "github", "home", "local", "onedrive", "opt", "program files",
          "program files (x86)", "programs", "projects", "repos", "roaming", "source", "temp", "tmp", "users", "work"}
RUNNERS = {"uvicorn", "gunicorn", "hypercorn", "flask", "fastapi", "waitress", "streamlit", "gradio", "torch", "accelerate"}  # they start the program named next
RETRY_S, MAX_RETRY_S = 15.0, 120.0
# Many servers log every request: ask rarely.
REFRESH_S = {"ollama": 2.0, "metrics": 1.0}
DEFAULT_REFRESH_S = 5.0
BUSY_LIMIT_S = 600.0
MAX_REPLY, MAX_REPLY_S = 8 * 1024 ** 2, 10.0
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
    version: str = ""
    lists: str = ""  # see Engine
    task: str = ""  # see Engine
    models_url: str = ""  # its model list
    about_url: str = ""  # says what is loaded, when the list does not
    listed: frozenset = frozenset()  # every model it named, also those shown under another server
    next_refresh: float = 0.0
    last_ok: float = 0.0

    @property
    def remote(self) -> bool:
        host = urlsplit(self.url).hostname or ""
        return host not in ("127.0.0.1", "localhost", "::1") and host not in own_addresses()

    def serves(self, model: str) -> bool:
        return any(same_model(model, m["name"]) for m in self.installed)

    @property
    def chats(self) -> bool:
        return not self.task and (not self.installed or any(is_chat(m) for m in self.installed))

    def info(self) -> Dict[str, Any]:
        return {"id": self.kind, "name": self.name, "url": self.url, "models": len(self.installed), "version": self.version}


def is_chat(m: Dict[str, Any]) -> bool:
    return m.get("task", "") in ("", "chat", "vision")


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


def engine_for(name: str, exact: bool = False) -> str:
    """The known engine that goes by this name, or by this name plus something: "ollama app", "llama-server-cuda"."""
    n = name.lower()
    hits = [(len(key), label) for label, e in ENGINES.items() for key in e.names.split("|")
            if n == key or not exact and n.startswith(key) and n[len(key)] in "-_ .:"]
    return max(hits)[1] if hits else ""


def hint_for(process_name: str) -> Optional[str]:
    return engine_for(process_name.lower().removesuffix(".exe")) or None


def tidy_name(name: Any) -> str:
    """A name an engine gave itself, ready to be shown; "" when it says nothing. "engine-x 0.8.0" becomes "Engine-x"."""
    if not isinstance(name, str):
        return ""
    name = re.sub(r"^[^\w<]+", "", name[:200])  # some titles start with an emoji
    if engine_for(name):
        return engine_for(name)
    m = re.match(r"[A-Za-z][\w.+-]*(?: [A-Za-z][\w.+-]*){0,3}", name)
    name = re.sub(r"[ _-]v?\d[\w.+-]*$", "", m[0]) if m else ""
    name = re.sub(r"(?: (?:api|server|serve))+$", "", name, flags=re.I)[:32]
    if len(name) < 2 or name.lower() in NOT_A_NAME or re.match(r"b\d+", name):  # "b1234-abc" is a build number
        return ""
    return name[0].upper() + name[1:] if name.islower() else name


def is_plain(name: str) -> bool:
    return all(w.rstrip("0123456789") in PLAIN | {""} for w in re.split(r"[\W_]+", name.lower()))


def path_name(path: str) -> str:
    """What a program is called when its file is just "main.py" or "server.exe": the folder around it. "" = it does not say."""
    parts = [x for x in re.split(r"[\\/]", path) if x]
    for lib in ("site-packages", "node_modules"):
        if lib in parts[:-1]:  # an installed package: its folder is its name
            rest = [x for x in parts[parts.index(lib) + 1:] if not x.startswith("@")]
            return tidy_name(rest[0]) if rest else ""
    for i in range(len(parts) - 1, 0, -1):
        part = re.sub(r"\.(py|pyw|exe|js|mjs|cjs|ts)$", "", parts[i], flags=re.I)
        # the folder below "users" is a person's name
        if part.lower() in PLACES or parts[i - 1].lower() in ("users", "home"):
            return ""
        if engine_for(part) or not is_plain(part):
            return tidy_name(part)
    return ""


def script_name(args: List[str], cwd: str = "") -> str:
    """The program a python or node process runs, from its command line."""
    rest = list(args[1:])
    while rest:
        a = rest.pop(0)
        if a in ("-c", "-e", "-"):
            return ""  # code typed on the command line
        if a in ("-X", "-W"):
            rest = rest[1:]
        if a.startswith("-") and a != "-m":
            continue
        module = a == "-m"
        target = (rest.pop(0) if rest else "") if module else a
        if re.split(r"[\\/]", target)[-1].lower().removesuffix(".exe") in RUNNERS:
            target = next((x for x in rest if ":" in x or x.endswith(".py")), "")
            module = ":" in target and not re.match(r"[A-Za-z]:[\\/]", target)
        if module:
            target = re.split(r"[:.]", target)[0]
            if target and not is_plain(target):
                return tidy_name(target)
            target = "main.py"
        absolute = re.match(r"[\\/]|[A-Za-z]:", target)
        return path_name(target if absolute else f"{cwd}/{target}") if absolute or cwd else ""
    return ""


class Script(str):
    """The name of a script. Kept apart from program names: a script that answers like Ollama is a relay in front of it."""


def _generic(process_name: str) -> Optional[str]:
    n = process_name.lower()
    return next((label for key, label in GENERIC_PROCESSES.items() if n.startswith(key) and not n[len(key):len(key) + 1].isalpha()), None)


def _script_hint(p: Optional[psutil.Process]) -> str:
    """Engines often work in a child process that says nothing, so the scripts that started it are read too."""
    for _ in range(3):
        if p is None:
            break
        name = p.name()
        if hint_for(name) or _generic(name) != CUSTOM:
            return hint_for(name) or ""  # a shell, an editor or the desktop is not the engine
        try:
            cwd = p.cwd()
        except psutil.Error:
            cwd = ""
        if found := script_name(p.cmdline(), cwd):
            return found
        p = p.parent()
    return ""


def uses_ai_runtime(p: psutil.Process) -> bool:
    """Whether a program has loaded a library that runs models."""
    return any(re.split(r"[\\/]", m.path)[-1].lower().startswith(AI_RUNTIMES) for m in p.memory_maps())


def _process_hint(pid: int, usual_port: bool = False) -> Optional[str]:
    try:
        p = psutil.Process(pid)
        name = p.name().lower()
        hint = hint_for(name)
        # Ollama and others run a private llama-server on a random port: it is not a server of its own
        parent = p.parent() if hint == "llama.cpp" else None
        if parent and hint_for(parent.name()):
            return None
        hint = hint or _generic(name)
        if hint or not (usual_port or uses_ai_runtime(p)):
            return hint
        return tidy_name(name.removesuffix(".exe")) or CUSTOM
    except psutil.Error:
        return None


class Look(NamedTuple):
    name: str
    hint: Optional[str]
    parents: List[int]
    until: float
    wait: float


_runtimes: Dict[Tuple[int, bool], Look] = {}  # reading a process is slow, so the answer is kept for a while
_started_by: Dict[str, str] = {}  # {url: url of the program that started it}


def _look(pid: int, usual_port: bool) -> Look:
    """What a listening process seems to be. One that is no AI server is looked at again: it may load a model later."""
    try:
        p = psutil.Process(pid)
        name = p.name()
    except psutil.Error:
        return Look("", None, [], 0, 0)
    now, old = time.monotonic(), _runtimes.get((pid, usual_port))
    if old and old.name != name:
        old = None
    if old and now < old.until:
        return old
    stem = name.lower().removesuffix(".exe")
    hint, parents = _process_hint(pid, usual_port), []
    try:
        if _generic(name) == CUSTOM:
            hint = Script(CUSTOM)
            hint = Script(_script_hint(p) or CUSTOM)
        elif hint is None and not hint_for(name):
            p.cwd()  # stops here for a service: its children cannot be read either, and there may be hundreds
            if any(uses_ai_runtime(c) for c in p.children()):
                hint = tidy_name(stem) or CUSTOM  # a window or launcher whose engine is a child
        elif hint and hint not in TUNNELS and not hint_for(name) and is_plain(stem):
            hint = path_name(p.exe()) or CUSTOM
        up = p
        while hint is not None and len(parents) < 3 and (up := up.parent()):
            parents.append(up.pid)
    except psutil.Error:
        pass
    wait = 600.0 if hint is not None else min(old.wait * 2, 60.0) if old else 10.0
    look = _runtimes[pid, usual_port] = Look(name, hint, parents, now + wait, wait)
    return look


def listening_candidates(own_ports: set) -> Dict[str, str]:
    """{url: name hint} for local ports that are really open, so closed ports cost nothing.
    The libraries of a service or of another user's program cannot be read: it is asked only if its name is known or its port usual."""
    ports: Dict[int, Tuple[set, Optional[int]]] = {}
    for c in psutil.net_connections("tcp"):
        if c.status == psutil.CONN_LISTEN and c.laddr.port not in own_ports:
            ports.setdefault(c.laddr.port, (set(), c.pid))[0].add(c.laddr.ip)
    pids = {pid for _, pid in ports.values()}
    for key in [k for k in _runtimes if k[0] not in pids]:
        del _runtimes[key]
    found: Dict[str, str] = {}
    owners: Dict[str, Tuple[int, List[int]]] = {}
    for port, (ips, pid) in ports.items():
        usual = port in DEFAULT_PORTS
        look = _look(pid, usual) if pid else None
        hint = look.hint if look else None
        if usual and hint in (None, CUSTOM):
            hint = ""  # on a usual port even a script may be the real thing
        if hint is not None:
            # one address per port, or a server on both IPv4 and IPv6 would appear twice
            ip = "127.0.0.1" if ips & {"127.0.0.1", "0.0.0.0", "::"} else "::1" if "::1" in ips else min(ips)
            url = f"http://[{ip}]:{port}" if ":" in ip else f"http://{ip}:{port}"
            found[url] = hint
            if look and pid:
                owners[url] = pid, look.parents
    _started_by.clear()
    for url, (pid, parents) in owners.items():
        parent = next((u for up in parents for u, (other, _) in owners.items() if other == up != pid), None)
        if parent and urlsplit(url).port not in DEFAULT_PORTS:
            _started_by[url] = parent
    return found


class Reply(NamedTuple):
    status: int  # 0 = unreachable
    data: Any = None
    text: str = ""
    server: str = ""


async def fetch(client: httpx.AsyncClient, url: str, key: str = "") -> Reply:
    """A server that accepts the connection but does not answer raises ReadTimeout: it is busy, not gone."""
    body = b""
    try:
        # the limits stop a page that never ends
        async with asyncio.timeout(MAX_REPLY_S), client.stream("GET", url, timeout=2.0, headers={"authorization": f"Bearer {key}"} if key else None) as r:
            if "x-neural-telemetry" in r.headers:
                return Reply(0)  # another copy of this program: routing to it could loop
            server = r.headers.get("server", "")
            if r.status_code != 200:
                return Reply(r.status_code, server=server)
            async for chunk in r.aiter_bytes():
                body += chunk
                if len(body) > MAX_REPLY:
                    return Reply(200, server=server)
    except httpx.ReadTimeout:
        raise
    except (httpx.HTTPError, TimeoutError):
        return Reply(0)
    try:
        return Reply(200, json.loads(body), server=server)
    except (ValueError, RecursionError):
        return Reply(200, None, body.decode(errors="replace"), server)


async def get_json(client: httpx.AsyncClient, url: str, key: str = "") -> Any:
    return (await fetch(client, url, key)).data


def _model_list(data: Any) -> Optional[List[Dict[str, Any]]]:
    """The models of a list, each with an "id"; None when it is not a list of models."""
    rows = data
    if isinstance(data, dict):
        rows = data.get("data", data.get("models"))
        if rows is None and data.get("object") == "list":
            rows = []  # Ollama without models answers null
    if not isinstance(rows, list):
        return None
    good: Dict[str, Dict[str, Any]] = {}
    for m in rows:
        row = {"id": m} if isinstance(m, str) else m if isinstance(m, dict) else {}
        name = next((row[k] for k in ("id", "key", "model_id", "model", "name", "model_name") if isinstance(row.get(k), str)), "")
        if 0 < len(name) <= 300:
            good.setdefault(name, {**row, "id": name})
    return list(good.values()) if good or (isinstance(data, dict) and not rows) else None


class NeedsKey(Exception):
    pass


Get = Callable[[str], Awaitable[Any]]


async def api_paths(get: Get) -> Dict[str, Any]:
    spec = await get("/openapi.json")
    paths = spec.get("paths") if isinstance(spec, dict) else None
    return paths if isinstance(paths, dict) else {}


async def own_name(get: Get, ids: List[str], health: bool = True) -> Tuple[str, str]:
    """(name, version) an engine gives itself in the places where servers usually put them.
    health: whether that page may be asked. It is not free everywhere: LiteLLM sends a request to every model behind it."""
    for path, keys in (("/props", ("build_info",)), ("/openapi.json", ("title",)), ("/api-doc/openapi.json", ("title",)),
                       ("/health", ("service", "engine", "server", "app", "application", "product", "name")), ("/.well-known/serviceinfo", ("software",))):
        if path == "/api-doc/openapi.json" and isinstance(await get("/openapi.json"), dict) or path == "/health" and not health:
            continue
        d = await get(path)
        if path.endswith("openapi.json") and isinstance(d, dict):
            d = d.get("info")
        for k in keys if isinstance(d, dict) else ():
            claim = d[k].get("name") if isinstance(d.get(k), dict) else d.get(k)
            name = tidy_name(claim)
            if name and claim not in ids:
                m = re.search(r"\d+\.\d+[\w.+-]*", claim)
                version = m[0] if m else d.get("version")
                # 0.1.0 is what FastAPI writes when nobody set a version
                return name, version[:32] if isinstance(version, str) and not ("openapi" in path and version == "0.1.0") else ""
        if path == "/openapi.json":
            paths = await api_paths(get)
            if sign := next((label for p, label in PATH_SIGNS.items() if p in paths), ""):
                return sign, ""
    return "", ""


def owner_of(rows: List[Dict[str, Any]]) -> str:
    """The owned_by that all models share."""
    owners = {r["owned_by"] if isinstance(r.get("owned_by"), str) else "" for r in rows}
    return owners.pop() if len(owners) == 1 else ""


def metrics_name(text: str) -> str:
    """Prometheus figures carry the engine's name in front: "vllm:requests 1", "tgi_queue_size 0"."""
    for prefix, sep in re.findall(r"^(?:# (?:HELP|TYPE) )?([A-Za-z][A-Za-z0-9]*)([:_])", text[:20000], re.M):
        name = tidy_name(prefix)
        if name and (sep == ":" or name in ENGINES):
            return name
    return ""


async def identify(client: httpx.AsyncClient, url: str, hint: str, key: str = "", trusted: bool = False) -> Optional[Provider]:
    """Recognises a server from its API. Returns None for anything that is not an LLM server.
    trusted: the user listed this address, so it is accepted even if it describes nothing about itself."""
    replies: Dict[str, Reply] = {}
    slow = False

    async def page(path: str) -> Reply:
        nonlocal slow
        if path not in replies:
            try:
                replies[path] = Reply(0) if slow else await fetch(client, url + path, key)
            except httpx.ReadTimeout:
                replies[path], slow = Reply(0), True  # the main page answered, so go on with what is known
        return replies[path]

    async def get(path: str) -> Any:
        return (await page(path)).data

    def provider(name: str, version: str = "", **more: Any) -> Provider:
        e = ENGINES.get(name, Engine(""))
        return Provider(**{"url": url, "name": name, "version": version, "key": key, "kind": e.kind, "lists": e.lists, "task": e.task, "models_url": models_url, **more})

    async def native(name: str) -> Optional[Provider]:
        """Ollama and LM Studio are used through their own API, so it must really be there."""
        if name == "LM Studio":
            for path, sign in (("/api/v1/models", "loaded_instances"), ("/api/v0/models", "state")):
                own = _model_list(await get(path))
                if own and all(sign in m for m in own):
                    return provider(name, models_url=url + path)
            return None
        tags, version = await get("/api/tags"), await get("/api/version")
        if isinstance(tags, dict) and isinstance(tags.get("models", 0), (list, type(None))) and isinstance(version, dict) and version.get("version"):
            return provider(name, str(version["version"])[:32])
        return None

    first = replies["/v1/models"] = await fetch(client, url + "/v1/models", key)
    if first.status == 0:
        return None
    if first.status == 401:
        raise NeedsKey
    rows, models_url, task = _model_list(first.data), url + "/v1/models", ""
    if rows is None:
        # homemade FastAPI servers often have the chat endpoint only, or put everything under a prefix, but describe it here
        paths = await api_paths(get)
        for end, only in (("/v1/chat/completions", ""), ("/embeddings", "embedding")):
            for base in [p[:-len(end)] + "/v1" * (not only) for p in paths if p.endswith(end) and "{" not in p]:
                if rows is None and base != "/v1" and base + "/models" in paths:
                    rows, models_url, task = _model_list(await get(base + "/models")), url + base + "/models", only
        if rows is None and (trusted or "/v1/chat/completions" in paths):
            name, version = await own_name(get, [])
            return provider(name or hint, version, kind="openai", listless=True)
        if rows is None:
            remote = urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1")
            for path, sign, label, models, loaded in OTHER_APIS:
                if hint == label or hint in TUNNELS or remote:
                    d = await get(path)
                    if isinstance(d, dict) and sign in d:
                        name, version = await own_name(get, [], False)
                        return provider(name or label, version, models_url=url + models, about_url=loaded and url + loaded)
            return None
        url = models_url.removesuffix("/models").removesuffix("/v1")  # clients add /v1/... to this address
    if hint in ("Ollama", "LM Studio") and (p := await native(hint)):
        return p

    ids = [r["id"] for r in rows]
    owner = owner_of(rows)
    known = OWNERS.get(owner) or engine_for(owner, True) or tidy_name(first.server) * (tidy_name(first.server) in ENGINES)
    if rows and all(r.get("created") == LITELLM_CREATED for r in rows):
        known = "LiteLLM"
    if ids == ["sd-cpp-local"]:
        known = engine_for(ids[0])
    if known and hint in ENGINES and ENGINES[hint].kind == ENGINES[known].kind:
        known = hint  # the process tells a llamafile from the llama.cpp inside it
    # what it says of itself comes first: engines imitate each other to please their clients
    name, version = await own_name(get, ids, not known and hint not in ENGINES)
    gateway = "LiteLLM" in (known, name) or "/openapi.json" in replies and "/health/liveliness" in await api_paths(get)
    name = name or known
    if name not in ENGINES:
        # Engines that publish live figures as JSON are measured without the proxy. Never asked of known engines: reading it empties TensorRT-LLM's queue.
        metrics = await page("/metrics")
        if isinstance(metrics.data, dict) and all(isinstance(metrics.data.get(k), t) for k, t in (("engine", dict), ("live", dict), ("requests", list))):
            eng = metrics.data["engine"]
            return provider(name or tidy_name(eng.get("name")) or hint, version or str(eng.get("version") or "")[:32], kind="metrics")
        name = name or metrics_name(metrics.text)
    relay = hint == CUSTOM or isinstance(hint, Script)  # Ollama is never a script: this is a proxy in front of it, and would list everything twice
    if name in ("Ollama", "LM Studio"):
        p = await native(name)
        return None if relay and name == "Ollama" else p or provider(name if name == "LM Studio" else hint, kind="openai", lists="installed")
    claim = "" if any(owner.lower() in i.lower() for i in ids) else tidy_name(owner)  # an owner that is part of the model's name is its maker
    if not name and not claim and hint not in ENGINES:
        # Only now the API that others imitate: this server had its chance to give its own name. Ollama's owners are parts of the names.
        if all(isinstance(r.get("owned_by"), str) and r["owned_by"] and (r["owned_by"] == "library" or r["owned_by"] in r["id"]) for r in rows):
            if p := await native("Ollama"):
                return None if relay else p
        for path, sign, label in PAGE_SIGNS:
            d = await get(path)
            if isinstance(d, dict) and sign in d:
                name = label
                break
    vague = not hint or hint == CUSTOM or hint in TUNNELS
    p = provider(name or (claim or hint if vague else hint), version)
    p.task = p.task or task
    if gateway:
        p.lists = "elsewhere"
    p.about_url = await find_about(get, p, rows, await api_paths(get), replies)
    return p


async def find_about(get: Get, p: Provider, rows: List[Dict[str, Any]], paths: Dict[str, Any], replies: Dict[str, Reply]) -> str:
    """The page that tells what the model list leaves out, or "" when nothing is missing or no page does."""
    flats = [flat(r) for r in rows]
    file = model_file(replies["/props"].data) if "/props" in replies else ""
    if len(rows) == 1 and file and _short(file) != _short(rows[0]["id"]):
        return p.url + "/props"  # the model has another name here than on the disk
    known_state = p.lists in ("memory", "elsewhere") or any(stated(f) is not None for f in flats)
    if not rows or known_state and (len(rows) > 1 or number(first_of(flats[0], CONTEXT_KEYS)) and quant_of(flats[0])):
        return ""
    if p.name in ENGINES or p.lists == "elsewhere":
        about = ENGINES[p.name].about if p.name in ENGINES else ""
        return p.url + about if about else ""
    for path in ABOUT_PATHS:
        if path not in replies and (path == "/health" or paths and path not in paths):
            continue  # it describes its API and this is not in it
        data = await get(path)
        if in_memory(data, rows, path) or tells_state(data) or len(rows) == 1 and number(first_of(flat(data), CONTEXT_KEYS)):
            return p.url + path
    return ""


# ---------------------------------------------------------------- reading what servers say

CONTEXT_KEYS = ("loaded_context_length", "n_ctx", "ctx_size", "context_size", "num_ctx", "ctx_len", "max_model_len", "context_length", "max_total_tokens",
                "max_seq_len", "max_context", "max_input_length")  # in use now, most certain first
CONTEXT_MAX_KEYS = ("n_ctx_train", "max_context_length", "max_position_embeddings", "max_context_window", "context_window", "model_max_length",
                    "max_model_len", "context_length", "max_input_tokens")
QUANT_KEYS = ("quantization", "quantization_level", "quant", "quant_type", "quantization_type", "quant_method", "ftype", "model_ftype", "precision")
DTYPE_KEYS = ("model_dtype", "dtype", "torch_dtype")
PARAM_KEYS = ("parameter_size", "params_string", "n_params", "num_parameters", "parameter_count", "param_count", "params", "parameters")
SIZE_KEYS = ("size", "size_bytes", "file_size", "model_size", "disk_size")
TASK_KEYS = ("type", "task", "tasks", "model_type", "pipeline_tag", "mode", "capabilities", "labels", "model_ability")
FILE_KEYS = ("checkpoint", "root", "path", "model_path", "file", "filename", "selected_variant", "hugging_face_id")
STATE_KEYS = ("state", "status", "load_state", "model_state")
LOADED_KEYS = ("loaded", "is_loaded", "in_memory", "in_vram", "resident", "running", "is_running")
LOADED_WORDS = {"active", "busy", "generating", "hot", "idle", "in memory", "in use", "loaded", "ready", "resident", "running", "serving", "warm"}
UNLOADED_WORDS = {"cold", "downloading", "evicted", "inactive", "incomplete", "loading", "not loaded", "not running", "offline", "on disk", "reloading",
                  "sleeping", "starting", "stopped", "unloaded"}
# Parts of a reply that speak of something else than the model itself.
ASIDE = re.compile(r"draft|cache|^kv|permission|pricing|download|update|sampling|args|defaults")


def number(v: Any, limit: float = 1e15) -> float:
    """Any value as a number; 0 when it is not a sensible one."""
    try:
        n = 0.0 if isinstance(v, bool) else float(v)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return n if 0 < n <= limit else 0.0


def flat(v: Any, depth: int = 2) -> Dict[str, Any]:
    """The fields of a reply and of the objects inside it, with keys in one style; the outer ones win."""
    out: Dict[str, Any] = {}
    inner = []
    for k, x in v.items() if isinstance(v, dict) else ():
        k = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|-", "_", str(k)).lower()
        if isinstance(x, dict):
            if k in STATE_KEYS + QUANT_KEYS:
                x = next((x[n] for n in ("value", "name", "state") if isinstance(x.get(n), str)), None)
            elif k in TASK_KEYS:
                x = [n for n, on in x.items() if on or isinstance(on, dict)]
            else:
                if depth and not ASIDE.search(k):
                    inner.append(x)
                continue
        if x not in (None, ""):
            out.setdefault(k, x)
    for x in inner:
        for k, y in flat(x, depth - 1).items():
            out.setdefault(k, y)
    return out


def first_of(f: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    return next((f[k] for k in keys if f.get(k) and not isinstance(f[k], (dict, list))), None)


def stated(f: Dict[str, Any]) -> Optional[bool]:
    """Whether a model is in memory, if its server says so."""
    if isinstance(f.get("loaded_instances"), list):
        return bool(f["loaded_instances"])
    for k in LOADED_KEYS:
        if isinstance(f.get(k), bool):
            return f[k]
    for k in STATE_KEYS:
        word = re.sub(r"[-_ ]+", " ", f[k].strip().lower()) if isinstance(f.get(k), str) else ""
        if word in LOADED_WORDS or word in UNLOADED_WORDS:
            return word in LOADED_WORDS
    return None


def tells_state(data: Any) -> bool:
    """Whether a page is one that names the model in memory, even if there is none now."""
    return isinstance(data, dict) and any(re.search(r"loaded|^running|current_?model|active_?model|resident", str(k), re.I) for k in data)


def _short(name: str) -> str:
    return re.split(r"[\\/]", name)[-1].lower().removesuffix(":latest").removesuffix(".gguf")


def in_memory(data: Any, rows: List[Dict[str, Any]], path: str) -> Dict[str, Dict[str, Any]]:
    """{model id: what is said about it} for the models that a status page names as being in memory."""
    ids = {r["id"].removesuffix(":latest"): r["id"] for r in rows}
    short: Dict[str, str] = {}
    for i in ids.values():
        short[_short(i)] = "" if _short(i) in short else i  # two models with one short name cannot be told apart
    whole = bool(re.search(r"/ps$|running|loaded", path.split("?")[0]))  # the page is only about models in memory
    found: Dict[str, Dict[str, Any]] = {}

    def add(name: str, about: Dict[str, Any]) -> None:
        if i := ids.get(name.removesuffix(":latest")) or short.get(_short(name)):
            found[i] = {**found.get(i, {}), **about}

    def walk(v: Any, sure: bool, depth: int) -> None:
        if isinstance(v, list) and depth < 6:
            for x in v:
                if isinstance(x, str) and sure:
                    add(x, {})
                elif isinstance(x, (dict, list)):
                    walk(x, sure, depth + 1)
        elif isinstance(v, dict) and depth < 6:
            about = flat(v)
            state = stated(about)
            for k, x in v.items():
                k = str(k).lower()
                now = bool(re.search(r"loaded|running|current|active|resident|in_memory", k))
                if isinstance(x, str) and state is not False:
                    if now or (sure or state) and k in ("model", "model_id", "model_name", "id", "name", "model_path", "model_alias", "served_model_name"):
                        add(x, about)
                elif isinstance(x, (dict, list)) and not ASIDE.search(k):
                    # a plain list called "models" may be everything there is
                    walk(x, now or sure and (whole or not re.search(r"models|data|available|installed", k)), depth + 1)
    walk(data, True, 0)
    return found


def quant_label(v: Any) -> str:
    """A quantisation as a server states it: "Q4_K - Medium" is Q4_K_M, "float16" is F16, "unknown" is nothing."""
    if not isinstance(v, str) or len(v) > 60:
        return ""
    v = re.sub(r" - (Small|Medium|Large)$", lambda m: "_" + m[1][0], v.strip())
    v = re.sub(r"\b(b?)float(?=\d)", r"\1f", v, flags=re.I)
    return guess_quant(v) or (v.upper() if re.fullmatch(r"[A-Za-z][\w.+-]{1,15}", v) and re.search(r"\d", v) else "")


def quant_of(f: Dict[str, Any]) -> str:
    names = [re.split(r"[\\/]", str(f[k]))[-1] for k in ("id", *FILE_KEYS) if k in f]
    return quant_label(first_of(f, QUANT_KEYS)) or next(filter(None, map(guess_quant, names)), "") or quant_label(first_of(f, DTYPE_KEYS))


def params_of(f: Dict[str, Any]) -> str:
    v = first_of(f, PARAM_KEYS)
    if number(v) >= 1e5:
        return format_params(v)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([BM])\w*\s*", v, re.I) if isinstance(v, str) else None
    if m:
        return (m[1] + m[2]).upper()
    billions = number(f.get("model_size_in_billions"), 1e5)
    names = [v if isinstance(v, str) else "", *(_short(str(f[k])) for k in ("id", *FILE_KEYS) if k in f)]
    return f"{billions:g}B" if billions else next(filter(None, map(guess_params, names)), "")


def size_of(f: Dict[str, Any]) -> float:
    """Bytes. A small number does not say its unit, so it is not used."""
    v = first_of(f, SIZE_KEYS)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT])(i?)B\s*", v, re.I) if isinstance(v, str) else None
    if m:
        return number(m[1]) * (1024 if m[3] else 1000) ** " KMGT".index(m[2].upper())
    return number(v) if number(v) >= 1e6 else number(f.get("size_gb"), 1e5) * GB


def task_of(f: Dict[str, Any]) -> str:
    def words(*keys: str) -> str:
        return " ".join(str(x) for k in keys if k in f for x in (f[k] if isinstance(f[k], list) else [f[k]])).lower()
    said, into, out = words(*TASK_KEYS), words("input_modalities"), words("output_modalities")
    talks = re.search(r"chat|completion|\bllm|text.?generation|conversational|\bvlm|image.text.to.text", said)
    if "rerank" in said:
        return "rerank"
    if re.search(r"embed|feature.extraction|sentence.similarity", said) and not talks:
        return "embedding"
    if re.search(r"text.to.image|image.gen|txt2img|diffusion", said) or "image" in out and not talks:
        return "image"
    if re.search(r"vision|\bvlm|multimodal|image.text.to.text", said) or "image" in into:
        return "vision"
    if talks:
        return "chat"
    return "audio" if re.search(r"speech|audio|transcri|\btts\b|\bstt\b|\basr\b", said) or "audio" in into + out and "text" not in into else ""


def format_of(f: Dict[str, Any]) -> str:
    said = " ".join(str(f[k]) for k in ("format", "compatibility_type", "model_format", "file_format", "id", *FILE_KEYS) if k in f)
    m = re.search(r"(?<![a-z0-9])(gguf|safetensors|onnx|openvino|exl2|exl3|mlx)(?![a-uw-z])", said, re.I)
    return m[1].upper() if m else ""


def model_entry(name: str, provider: str, size: float = 0, quant: str = "", params: str = "", family: str = "",
                manage: bool = False, fmt: str = "", task: str = "", context_max: int = 0) -> Dict[str, Any]:
    """fmt: file format such as "GGUF". task: "chat", "embedding", "rerank", "vision", "audio" or "image". "" and 0 mean not known."""
    return {"name": name, "provider": provider, "size_gb": round(size / GB, 2), "quant": quant or guess_quant(name),
            "params": params or guess_params(name), "family": family, "can_manage": manage, "active": False,
            "format": fmt, "task": task, "context_max": context_max}


def row_entry(f: Dict[str, Any], p: Provider, about: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The model of one row of a list. about: what a status page adds to it."""
    extra = {k: v for k, v in (about or {}).items() if k != "id"}
    family = first_of(f, ("arch", "architecture", "family", "model_family"))
    return model_entry(f["id"], p.name, size_of(f) or size_of(extra), quant_of(f) or quant_of(extra), params_of(f) or params_of(extra),
                       family if isinstance(family, str) else "", p.kind == "ollama", format_of(f), task_of(f) or p.task,
                       int(number(first_of(f, CONTEXT_MAX_KEYS), 1e9)))


def loaded_entry(base: Dict[str, Any], context: int = 0, vram: Optional[float] = None, expires: str = "") -> Dict[str, Any]:
    size = base["size_gb"]
    known = vram is not None and size > 0
    vram_gb = round(vram / GB, 2) if known else 0.0
    pct = round(vram_gb / size * 100, 1) if known else 0.0
    return {**base, "active": True, "context_length": int(context or 0), "expires_at": expires, "split_known": known,
            "vram_gb": vram_gb, "ram_gb": round(max(size - vram_gb, 0), 2) if known else 0.0,
            "gpu_pct": pct, "cpu_pct": round(100 - pct, 1) if known else 0.0}


_BITS = r"[1-8](?:\.\d+)?[-_ ]?bits?"
QUANT = re.compile(rf"""(?<![a-z0-9])(?:
    (?P<gguf>[it]?q[1-8](?:(?:[-_]k(?:[-_]?(?:xxs|xs|s|m|l|xl|p))?|_\d_\d_\d|[-_][01]|_(?:xxs|xs|s|m|l|nl))(?![a-z0-9])|f16)?)
  | (?P<exl>exl[23])(?:[-_ ]+(?:h\d[-_ ]+)?(?P<bpw>\d+(?:\.\d+)?)[-_ ]?bpw)?
  | (?P<bpw2>\d+(?:\.\d+)?)[-_ ]?bpw(?:[-_ ]+h\d)?(?:[-_ ]+(?P<exl2>exl[23]))?
  | (?P<method>awq|gptq|bnb|hqq|aqlm)(?:[-_ ]+(?P<how>u?int[2-8]|{_BITS}|nf4))?
  | (?P<ternary>b1\.58)
  | (?P<plain>bf16|f16|f32|fp(?:4|8|16|32)|nf4|nvfp4|mx(?:fp|int)[2-8]|u?int[2-8]|w[248]a(?:4|8|16)|{_BITS})
)(?![a-z0-9])""", re.I | re.X)


def guess_quant(name: str) -> str:
    """The quantisation in a model or file name: "Q4_K_M", "NVFP4", "GPTQ INT4", "EXL3 4.0BPW"."""
    m = QUANT.search(name)
    if not m:
        return ""
    if m["ternary"]:
        return "1.58BIT"
    if m["gguf"]:
        return re.sub(r"(?<=_K)(?=[A-Z])", "_", m["gguf"].upper().replace("-", "_"))
    if m["exl"] or m["bpw2"]:
        bpw = m["bpw"] or m["bpw2"]
        return " ".join(x for x in ((m["exl"] or m["exl2"] or "").upper(), f"{bpw}BPW" if bpw else "") if x)
    return re.sub(r"[-_ ]?BITS?$", "BIT", " ".join(x for x in (m["method"] or m["plain"], m["how"]) if x).upper())


def guess_params(name: str) -> str:
    """The size in a model name: "35B" of 35B-A3B, "8X7B", "E4B" (effective), "270M". 1M or 10M is a context length."""
    m = re.search(r"(?<![a-z0-9.])((?:\d+x|e)?\d+(?:\.\d+)?b)(?![a-z0-9])", name, re.I) or re.search(r"(?<![a-z0-9.])((?!10m)\d{2,3}m)(?![a-z0-9])", name, re.I)
    return m[1].upper() if m else ""


def model_file(props: Any) -> str:
    path = props.get("model_path") if isinstance(props, dict) else None
    return re.split(r"[\\/]", path)[-1] if isinstance(path, str) else ""


def format_params(n: Any) -> str:
    n = number(n)
    return f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M" if n else ""


def read_models(p: Provider, rows: List[Dict[str, Any]], about: Any) -> None:
    flats = [flat(r) for r in rows]
    states = [stated(f) for f in flats]
    told = in_memory(about, rows, p.about_url)
    p.installed, p.loaded = [], []
    for f, state in zip(flats, states):
        extra = told.get(f["id"]) or (flat(about) if len(rows) == 1 else {})
        instances = f.get("loaded_instances")
        if isinstance(instances, list) and instances:
            extra = flat(instances[0])
        e = row_entry(f, p, extra)
        if model_file(extra):
            e["file"] = model_file(extra)
        p.installed.append(e)
        if any(s is not None for s in states):
            active = state is True
        elif told or p.lists:
            active = p.lists == "memory" or f["id"] in told
        else:  # a server that lists one model is taken to be running it, unless it says there is none
            active = len(rows) == 1 and (stated(extra) or stated(extra) is None and not tells_state(about))
        if active:
            context = next((n for k in CONTEXT_KEYS for d in (extra, f) if (n := number(d.get(k), 1e9))), 0)
            p.loaded.append(loaded_entry(e, context))


async def refresh(client: httpx.AsyncClient, p: Provider) -> bool:
    """Updates the provider's model lists. False means it stopped answering."""
    if p.kind == "ollama":
        tags, ps = await asyncio.gather(get_json(client, p.url + "/api/tags", p.key), get_json(client, p.url + "/api/ps", p.key))
        if not isinstance(tags, dict):
            return False
        installed = [flat(m) for m in _model_list({"data": tags.get("models") or []}) or []]
        p.installed = [row_entry(f, p) for f in installed]
        p.loaded = []
        for f in (flat(m) for m in _model_list({"data": ps.get("models") or []} if isinstance(ps, dict) else None) or []):
            known = next((x for x in installed if same_model(x["id"], f["id"])), {})  # what the first list says is not repeated in the second
            p.loaded.append(loaded_entry(row_entry({**known, **f}, p), number(f.get("context_length"), 1e9), number(f.get("size_vram")), str(f.get("expires_at") or "")))
    elif p.kind == "metrics":
        m, props = await asyncio.gather(get_json(client, p.url + "/metrics", p.key), get_json(client, p.url + "/props", p.key))
        if not isinstance(m, dict) or not isinstance(m.get("engine"), dict):
            return False
        p.metrics = m
        eng = m["engine"]
        file = model_file(props)
        e = model_entry(str(eng.get("model") or file or "model"), p.name, 0, quant_label(eng.get("quant")) or guess_quant(file), guess_params(file))
        if file:
            e["file"] = file
        p.installed, p.loaded = [e], [loaded_entry(e, number(eng.get("max_context"), 1e9) or number(eng.get("context"), 1e9))]
    else:
        r = await fetch(client, p.models_url or p.url + "/v1/models", p.key)
        if p.listless:
            return r.status > 0
        rows = _model_list(r.data)
        if rows is None and isinstance(r.data, dict) and isinstance(r.data.get("model_id"), str):
            rows = [{**r.data, "id": r.data["model_id"]}]  # an engine with one model describes it instead of listing it
        if rows is None:
            return False
        try:
            about = await get_json(client, p.about_url, p.key) if p.about_url else None
        except httpx.ReadTimeout:
            about = None
        read_models(p, [m for m in rows if _short(m["id"]) not in ("inactive", "none")], about)
    p.listed = frozenset(m["name"].removesuffix(":latest") for m in p.installed)
    remote = p.remote
    for m in p.installed + p.loaded:
        m["url"], m["remote"] = p.url, remote
        if remote and "vram_gb" in m:  # its memory is not this PC's memory
            m.update(split_known=False, vram_gb=0.0, ram_gb=0.0, gpu_pct=0.0, cpu_pct=0.0)
        if remote:
            m.pop("file", None)  # nor are its files on this disk
    for m in p.installed:
        m["active"] = any(same_model(m["name"], x["name"]) for x in p.loaded)
    return True


class Registry:
    """The providers currently online."""

    def __init__(self, own_ports: set) -> None:
        self.own_ports = own_ports
        self.online: Dict[str, Provider] = {}
        self.locked: List[str] = []  # servers that want an API key
        self.locked_names: Dict[str, str] = {}  # and what they are, if they say so without one
        self._listed: Set[str] = set()  # servers the user wrote in the list
        self.nearby: Set[str] = set()  # servers found on other PCs of the network
        self._rejected: Dict[str, Tuple[float, float]] = {}  # url: (when to ask again, current delay)

    def _is_self(self, url: str) -> bool:
        u = urlsplit(url)
        return u.hostname in ("127.0.0.1", "localhost", "::1") and u.port in self.own_ports

    async def discover(self, client: httpx.AsyncClient) -> None:
        found = await asyncio.to_thread(listening_candidates, self.own_ports)
        listed = {u: k for u, k in (await asyncio.to_thread(configured)).items() if not self._is_self(u)}  # OLLAMA_HOST often points at this proxy
        self._listed = set(listed)
        for u in listed:
            found.setdefault(u, CUSTOM)
        for u in self.nearby:
            if not self._is_self(u):
                found.setdefault(u, "")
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
                if url not in self.locked and (url in listed or url not in self.nearby):  # on another PC it may be somebody else's
                    self.locked.append(url)
                    try:
                        self.locked_names[url] = (await own_name(lambda path: get_json(client, url + path), [], False))[0]
                    except httpx.ReadTimeout:
                        pass
            except httpx.ReadTimeout:
                pass
            except Exception as exc:  # one odd server must not hide the others
                print(f"{url} not understood: {exc!r}", file=sys.stderr)
            delay = RETRY_S if url in listed else min(self._rejected.get(url, (0, RETRY_S / 2))[1] * 2, MAX_RETRY_S * (15 if url in self.nearby else 1))  # a neighbour's printer is left in peace
            self._rejected[url] = (now + delay, delay)

        def private(url: str) -> bool:
            """The engine of a server that is already shown: it would list the same models again."""
            return url not in listed and _started_by.get(url) in self.online

        due = {u: h for u, h in found.items() if u not in self.online and now >= self._rejected.get(u, (0, 0))[0]}
        await asyncio.gather(*(try_one(u, h) for u, h in due.items() if u not in _started_by))
        await asyncio.gather(*(try_one(u, h) for u, h in due.items() if u in _started_by and not private(u)))
        for u in [u for u in self.online if private(u)]:
            del self.online[u]

    async def refresh(self, client: httpx.AsyncClient) -> None:
        now = asyncio.get_running_loop().time()

        async def one(url: str, p: Provider) -> None:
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
            self.online.pop(url, None)

        await asyncio.gather(*(one(u, p) for u, p in list(self.online.items()) if now >= p.next_refresh))
        self._drop_repeats()

    def _drop_repeats(self) -> None:
        """A gateway repeats the models of the servers behind it: they are shown and used where they really are."""
        def relays(p: Provider) -> bool:
            return p.lists == "elsewhere" or p.kind == "openai" and p.name not in ENGINES

        for url, p in list(self.online.items()):
            if relays(p):
                had = bool(p.installed or p.loaded)
                others = {n for q in self.online.values() if q is not p and (not relays(q) or len(q.listed) < len(p.listed)) for n in q.listed}
                p.installed = [m for m in p.installed if m["name"].removesuffix(":latest") not in others]
                p.loaded = [m for m in p.loaded if m["name"].removesuffix(":latest") not in others]
                if had and not (p.installed or p.loaded) and p.name not in ENGINES and not p.remote and url not in self._listed:
                    del self.online[url]  # only somebody's proxy in front of the servers already shown
                    self._rejected[url] = (asyncio.get_running_loop().time() + MAX_RETRY_S, MAX_RETRY_S)

    def route(self, model: str, path: str) -> Optional[Provider]:
        """Picks the server for a request: native API first, then whoever has the model, then any loaded one."""
        # custom servers last: a gateway such as LiteLLM repeats the models of the servers behind it
        ps = sorted(self.online.values(), key=lambda p: (not p.chats, p.kind == "openai"))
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
        if re.search(r"embed|rerank|audio|images", path):
            return next((p for p in ps if p.loaded), ps[0] if ps else None)
        ps = [p for p in ps if p.chats]  # never an engine that has no model to chat with
        return next((p for p in ps if any(is_chat(m) for m in p.loaded)), ps[0] if ps else None)
