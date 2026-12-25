"""Finds model files on disk and estimates how well a model fits this PC."""
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple

import psutil

import modelfile
from providers import CUSTOM, GB, custom_lines, format_params, guess_quant, hint_for, model_entry, tidy_name

OVERHEAD_GB = 1.5      # KV cache + runtime context
SYSTEM_RAM_GB = 4.0    # left to the OS
# Limits for a folder: how deep, and how many folders in all.
DEPTH, MAX_FOLDERS = 8, 20_000
LEARNED_DEPTH, LEARNED_FOLDERS, MAX_LEARNED = 3, 500, 32  # folders seen on command lines may be anything
SKIP_DIRS = {"blobs", "refs", "node_modules", "__pycache__", "site-packages", "venv", "backends", "bundles"}
MODEL_ARG = re.compile(r"(?:-m|--?(?:[a-z]+[-_]?)?(?:models?|ckpt|checkpoints?)(?:[-_]?(?:dir|path|directory|folder|file|name[-_]or[-_]path))?)(?:=(.+))?", re.I)
# These list everything in their own folder, so a file they leave out is not usable.
LIST_ALL = {"Ollama", "LM Studio", "Jan", "GPT4All"}

Model = Dict[str, Any]


# ------------------------------------------------------------ places

def shown_name(name: Any) -> str:
    """A model name for the screen. Engines started with a file can use its path as the name, which would show the user's folders."""
    name = str(name)
    return re.split(r"[\\/]", name.rstrip("\\/"))[-1] if re.match(r"[~./]|[A-Za-z]:[\\/]|file:|.*\\", name) else name


def _setting(path: Path, *keys: str) -> List[str]:
    """Folders named by these keys in a program's own JSON settings."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return []
    found = [data.get(k) for k in keys] if isinstance(data, dict) else []
    return [x for v in found for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and os.path.isabs(x)]


def _ollama_root() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def model_dirs() -> List[Tuple[str, Path]]:
    """(program, folder) where programs keep models, plus the user's own folders."""
    env, home = os.environ.get, Path.home()
    roaming, local = (Path(env(k) or home) for k in ("APPDATA", "LOCALAPPDATA"))
    cache = Path(env("XDG_CACHE_HOME") or home / ".cache")
    try:
        lms = Path((home / ".lmstudio-home-pointer").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        lms = home / ".lmstudio"
    try:
        gpt4all = re.findall(r"(?m)^modelPath=(.+)$", (roaming / "nomic.ai" / "GPT4All.ini").read_text(encoding="utf-8", errors="replace"))
    except OSError:
        gpt4all = []
    scope = Path(env("MODELSCOPE_CACHE") or cache / "modelscope")
    pinokio = [Path(p) for p in [*_setting(home / ".pinokio" / "config.json", "home"), *_setting(roaming / "Pinokio" / "config.json", "home")]] + [home / "pinokio"]
    places: Dict[str, List[Any]] = {
        "Ollama": [_ollama_root()],
        "LM Studio": [*_setting(lms / "settings.json", "downloadsFolder"), lms / "models", home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"],
        "Hugging Face": [env("HF_HUB_CACHE") or env("HUGGINGFACE_HUB_CACHE") or Path(env("HF_HOME") or cache / "huggingface") / "hub"],
        "llama.cpp": [env("LLAMA_CACHE") or local / "llama.cpp"],
        "Jan": [Path(d) / sub for d in [*_setting(roaming / "Jan" / "settings.json", "data_folder"), roaming / "Jan" / "data"]
                for sub in (Path("llamacpp", "models"), Path("mlx", "models"), "models")],
        "GPT4All": [*gpt4all, local / "nomic.ai" / "GPT4All", home / ".cache" / "gpt4all"],
        "LocalAI": [env("LOCALAI_MODELS_PATH")],
        "Lemonade": [d for c in (".config", ".cache") for d in _setting(home / c / "lemonade" / "config.json", "models_dir", "extra_models_dir")],
        "Foundry Local": [home / ".foundry" / "cache" / "models"],
        "Nexa": [Path(env("GENIEX_DATADIR") or home / ".cache" / "geniex") / "models", home / ".cache" / "nexa.ai" / "nexa_sdk" / "models"],
        "Docker Model Runner": [home / ".docker" / "models"],
        "Msty": [roaming / "Msty" / "models"],
        "AnythingLLM": [roaming / "anythingllm-desktop" / "storage" / "models"],
        "ComfyUI": [*_setting(roaming / "Comfy Desktop" / "settings.json", "modelsDirs"), local / "Comfy-Desktop" / "ComfyUI-Shared" / "models", home / "ComfyUI-Shared" / "models",
                    *(Path(d) / "models" for d in _setting(roaming / "ComfyUI" / "config.json", "basePath"))],
        "ModelScope": [scope / "models", scope / "hub"],
        "Pinokio": [p / sub for p in pinokio for sub in (Path("cache", "HF_HOME", "hub"), Path("drive", "drives", "peers"))],
    }
    extra = env("NEURAL_MODEL_DIRS", "").split(os.pathsep) + [x for x in custom_lines() if "://" not in x]
    own = [Path(x.strip().strip('"')) for x in extra if x.strip().strip('"')]
    return [(source, Path(d)) for source, dirs in places.items() for d in dirs if d] + [(p.name or str(p), p) for p in own]


def _too_broad(path: str) -> bool:
    """A drive, the home folder or one above it is never searched."""
    p, home = Path(path), Path(os.path.realpath(Path.home()))
    return p == p.parent or p == home or p in home.parents


_learned: Dict[str, Tuple[str, set]] = {}  # {folder: (program, extensions of the models it was given)}


def _learn(p: psutil.Process) -> None:
    """Remembers the model folders on the command line of one program."""
    args, base = p.info["cmdline"] or [], None
    name = p.info["name"] or ""
    python = name.lower().startswith("python")
    for i, arg in enumerate(args[1:], 1):
        m = MODEL_ARG.fullmatch(arg)
        value = (m[1] or (args[i + 1] if i + 1 < len(args) else "")) if m else arg
        weights = value.lower().endswith((".gguf", ".safetensors"))
        script = python and value.lower().endswith(".py")
        if not (m or weights or script) or value.startswith(("\\\\", "//", "-")) or "://" in value or (m and arg == "-m" and not re.search(r"[\\/.]", value)):
            continue  # "python -m module"; network folders may hang
        if not os.path.isabs(value):
            base = base or p.cwd()
            value = os.path.join(base, value)
        ext = ""
        if script:  # ComfyUI, text-generation-webui and others keep a models folder beside their script
            folder = next((d for sub in ("models", os.path.join("user_data", "models")) if os.path.isdir(d := os.path.join(os.path.dirname(value), sub))), "")
        elif os.path.isfile(value):
            folder, ext = os.path.dirname(value), os.path.splitext(value)[1][1:].lower()
        else:
            folder = value if os.path.isdir(value) else ""
        if not folder or _too_broad(folder := os.path.realpath(folder)):
            continue
        label = (hint_for(name) or ("" if python else tidy_name(name.lower().removesuffix(".exe"))))
        if folder not in _learned and len(_learned) >= MAX_LEARNED:
            del _learned[next(iter(_learned))]
        _learned.setdefault(folder, (label if label and label != CUSTOM else os.path.basename(folder), set()))[1].add(ext)


def process_model_dirs() -> List[Path]:
    """Folders of the models that this user's programs were started with. They stay known after the program ends, while they exist."""
    try:
        me = psutil.Process().username()
    except psutil.Error:
        return []
    for p in psutil.process_iter(["name", "cmdline", "username"]):
        if p.info["username"] == me:
            try:
                _learn(p)
            except (psutil.Error, OSError, ValueError):
                continue
    for folder in [d for d in _learned if not os.path.isdir(d)]:
        del _learned[folder]
    return [Path(d) for d in _learned]


# ------------------------------------------------------------ search

def _listing(folder: str) -> Tuple[modelfile.Files, List[str]]:
    files: modelfile.Files = {}
    dirs: List[str] = []
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                try:
                    if e.is_dir():
                        dirs.append(e.path)
                    else:
                        files[e.name] = e.stat()
                except OSError:
                    continue  # dangling link or file being moved
    except OSError:
        pass
    return files, sorted(dirs)


def _entry(name: str, source: str, facts: modelfile.Facts) -> Model:
    params = facts.get("params") or 0
    m = model_entry(name, source, facts["size"], facts.get("quant") or "", format_params(params) if params >= 1e6 else "", facts.get("family") or "", False,
                    facts.get("fmt") or "", facts.get("task") or "", facts.get("context_max") or 0)
    return {**m, "experts": facts["experts"]} if facts.get("experts") else m


def _folder_name(root: Path, rel: Tuple[str, ...]) -> str:
    """The name a server gives to a model that is a folder: "org/repo", or the folder's own name."""
    def telling(parts: Tuple[str, ...]) -> List[str]:
        return [p for p in parts if not re.fullmatch(r"snapshots|main|onnx|v?\d+|[0-9a-f]{40}", p)]
    parts = telling(rel) or telling(root.parts[1:])[-1:] or [root.name]
    cached = next((p for p in reversed((*root.parts, *rel)) if p.startswith("models--")), "")  # Hugging Face: models--org--repo/snapshots/...
    if cached:
        return cached[8:].replace("--", "/")
    return "/".join(parts[-2:]).replace("--", "/").replace("___", ".")  # ModelScope writes a dot as three underscores


def _walk(source: str, root: Path, seen: set, depth: int = DEPTH, limit: int = MAX_FOLDERS, unknown: Optional[set] = None) -> Iterator[Model]:
    """Models below a folder. seen: folders already read, so links cannot loop and nothing is listed twice."""
    todo: List[Tuple[str, Tuple[str, ...]]] = [(str(root), ())]
    while todo and limit > 0:
        folder, rel = todo.pop()
        real = os.path.normcase(os.path.realpath(folder))
        if real in seen or _too_broad(real):
            continue
        seen.add(real)
        limit -= 1
        files, dirs = _listing(folder)
        subs = {os.path.basename(d).lower() for d in dirs}
        if "blobs" in subs and "models.json" in files:
            yield from _docker_models(Path(folder), source)
            continue
        if "blobs" in subs and subs & {"manifests", "manifests-v2"}:
            yield from _ollama_manifests(Path(folder), source)
            continue
        try:
            whole = modelfile.folder_model(folder, files, dirs, _listing)
            places = {root.name.lower(), *(p.lower() for p in rel)}
            found = [whole] if whole else modelfile.loose_models(folder, files, places, unknown)
        except Exception as exc:  # one odd folder must not hide the others
            print(f"model folder not understood: {exc!r}", file=sys.stderr)
            whole, found = {}, []
        for facts in found:
            if facts.get("part") or whole and places & modelfile.PART_DIRS:
                continue
            name = facts.get("file") or ""
            if not name or re.fullmatch(r"(ggml-)?(model|weights)([-_.].*)?", name, re.I):  # says nothing: its folder does
                name = _folder_name(root, rel)
            elif facts.get("fmt") != "GGUF" and "snapshots" in (*root.parts, *rel):  # one of the files of a repository, with a name such as "decoder"
                name = f"{_folder_name(root, rel)}/{name}"
            yield _entry(name, source, facts)
        if not whole and len(rel) < depth:
            todo += [(d, (*rel, n)) for d in reversed(dirs) if (n := os.path.basename(d)).lower() not in SKIP_DIRS and not n.startswith((".", "datasets--", "spaces--"))]


def _layered_model(name: str, source: str, manifest: Dict[str, Any], blobs: Path, sep: str) -> Optional[Model]:
    """A model that Ollama or Docker keeps as blobs, listed in a manifest."""
    def blob(layer: Any) -> Tuple[str, Optional[os.stat_result]]:
        digest = layer.get("digest") if isinstance(layer, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r"sha256[:-][0-9a-f]{64}", digest):
            return "", None
        path = str(blobs / f"sha256{sep}{digest[7:]}")
        try:
            return path, os.stat(path)
        except OSError:
            return path, None

    if isinstance(manifest.get("manifests"), list):  # one model for several engines: the one that is here
        for child in manifest["manifests"]:
            path, st = blob(child)
            one = modelfile.read(modelfile.json_file, path, st) if st else {}
            found = _layered_model(name, source, one, blobs, sep) if "manifests" not in one else None  # no lists inside lists
            if found:
                return found
        return None
    rows = manifest.get("layers")
    layers = [(str(x.get("mediaType")), x) for x in rows if isinstance(x, dict)] if isinstance(rows, list) else []
    weights = [(kind, x) for kind, x in layers if re.search(r"image\.(model|tensor)$|\.gguf|\.safetensors$", kind)]
    size = sum(modelfile.number(x.get("size"), 1e15) for _, x in weights)
    if not size:  # cloud models have no local weights
        return None
    path, st = blob(weights[0][1])
    if path and not st:
        return None  # listed, but its weights are gone or not here yet
    facts = modelfile.read(modelfile.gguf, path, st) if st and re.search(r"model$|\.gguf", weights[0][0]) else {}
    if facts.get("part"):
        return None
    path, st = blob(manifest.get("config"))
    cfg = modelfile.read(modelfile.json_file, path, st) if st else {}
    inner, text = modelfile.child(cfg, "config"), modelfile.text
    caps = cfg.get("capabilities") if isinstance(cfg.get("capabilities"), list) else []
    vision = any(re.search(r"projector$|mmproj$", kind) for kind, _ in layers) or "vision" in caps
    chat = "completion" in caps or any(kind.endswith("image.template") for kind, _ in layers)
    task = facts.get("task") or ("embedding" if "embedding" in caps else "image" if "image" in caps else "chat" if chat else "")
    quant = text(cfg.get("file_type") or inner.get("quantization")).upper()
    m = _entry(name, source, {
        "size": size, **facts, "task": "vision" if vision and task in ("chat", "") else task,
        "fmt": facts.get("fmt") or text(cfg.get("model_format") or inner.get("format")).upper(), "quant": facts.get("quant") or (quant if quant != "UNKNOWN" else ""),
        "family": facts.get("family") or text(cfg.get("model_family") or inner.get("architecture")),
        "context_max": facts.get("context_max") or modelfile.number(cfg.get("context_length") or inner.get("context_size"))})
    m["params"] = m["params"] or text(cfg.get("model_type") or inner.get("parameters")).replace(" ", "")
    return m


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return modelfile.read(modelfile.json_file, str(path), path.stat())
    except OSError:
        return {}


def _ollama_manifests(root: Optional[Path] = None, source: str = "Ollama") -> Iterator[Model]:
    """Models in an Ollama store. Newer versions write manifests-v2 and still read manifests."""
    root = root or _ollama_root()
    done = set()
    for version in ("manifests-v2", "manifests"):
        for f in sorted((root / version).glob("*/*/*/*")):
            host, space, model, tag = f.relative_to(root / version).parts
            home = host in ("registry.ollama.ai", "ollama.com")
            name = "/".join(([] if home else [re.sub("%3a", ":", host, flags=re.I)]) + ([] if home and space == "library" else [space]) + [model]) + ":" + tag
            m = _layered_model(name, source, _read_json(f), root / "blobs", "-") if name not in done else None
            if m:
                done.add(name)
                yield m


def _docker_models(root: Path, source: str) -> Iterator[Model]:
    rows = _read_json(root / "models.json").get("models")
    for row in rows if isinstance(rows, list) else []:
        digest, tags = (row.get("id"), row.get("tags")) if isinstance(row, dict) else (None, None)
        if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and isinstance(tags, list) and tags:
            m = _layered_model(str(tags[0]).removeprefix("docker.io/"), source, _read_json(root / "manifests" / "sha256" / digest[7:]), root / "blobs", os.sep)
            if m:
                yield m


def scan_disk() -> List[Model]:
    modelfile.new_scan()
    seen: set = set()
    out: Dict[Tuple[str, str, float], Model] = {}

    def add(models: Iterator[Model]) -> None:
        for m in models:
            # a folder model can be there in several revisions: the largest is the complete one
            key = (m["name"].lower(), m["provider"], 0) if "/" in m["name"] else (m["name"].lower(), "", m["size_gb"])
            if key not in out or m["size_gb"] > out[key]["size_gb"]:
                out[key] = m
    for source, root in model_dirs():
        add(_walk(source, root, seen))
    for root in process_model_dirs():
        label, known = _learned[str(root)]
        add(_walk(label, root, seen, LEARNED_DEPTH, LEARNED_FOLDERS, known))
    return list(out.values())


# ------------------------------------------------------------ served models and their files

Key = Tuple[str, str, FrozenSet[str]]


@lru_cache(maxsize=8192)
def _key(name: str) -> Key:
    """(organisation, model, quantisations) of a name, without what programs add or leave out: folder, .gguf, shard number, quantisation, case."""
    name = modelfile.SHARD.sub("", name.lower().removesuffix(":latest").removesuffix(".gguf"))
    org, _, last = re.sub(r"[:@]", "-", name).replace("\\", "/").rpartition("/")
    base, quants = last, set()
    while q := guess_quant(base):
        quants.add(q)
        base = re.sub(rf"(?<![a-z0-9]){re.escape(q.lower())}(?![a-z0-9])", "", base, count=1)
    base = re.sub(r"[^a-z0-9.]+", "-", base).strip("-.")
    base = re.sub(r"(-(gguf|mlx|ud|i1|imatrix|\d(\.\d+)?bpw))+$", "", base)
    return org.rpartition("/")[2], base or last, frozenset(quants)


def _same_quant(a: str, b: str) -> bool:
    """Q4_K is what the tensors say of a Q4_K_M; "AWQ" is also "AWQ 4BIT"."""
    return a == b or a.startswith((b + "_", b + " ")) or b.startswith((a + "_", a + " ")) or a.endswith(" " + b) or b.endswith(" " + a)


def _is_file_of(m: Model, d: Model, mk: Key, dk: Key) -> bool:
    """Whether a served model and a file with the same base name can be the same thing."""
    if (m["provider"] == "Ollama") != (d["provider"] == "Ollama") or (mk[0] and dk[0] and mk[0] != dk[0]):
        return False  # Ollama keeps copies of its own
    if m["size_gb"] and abs(m["size_gb"] - d["size_gb"]) > 0.1 * d["size_gb"]:
        return False
    ours, theirs = mk[2] or {m["quant"].upper()} - {""}, dk[2] | {d["quant"].upper()} - {""}
    return not ours or not theirs or any(_same_quant(a, b) for a in ours for b in theirs)


def merge(served: List[Model], disk: List[Model], online: set) -> List[Model]:
    """Served models first, then files no running server lists. What a server does not say about its model is taken from the file.
    A served model may have "file", the name of the file it was loaded from, for servers that show an alias."""
    exact: Dict[str, List[int]] = {}
    alike: Dict[str, List[int]] = {}
    for i, d in enumerate(disk):
        base = _key(d["name"])[1]
        exact.setdefault(d["name"].removesuffix(":latest"), []).append(i)
        alike.setdefault(base, []).append(i)
        short = re.sub(r"(-(it|instruct|chat))+$", "", base)  # LM Studio may leave it out
        if short != base:
            alike.setdefault(short, []).append(i)
    result, used = [dict(m) for m in served], set()
    for m in result:
        if m.get("remote"):
            continue
        if m["quant"].lower() == "unknown":  # what Ollama says of newer types
            m["quant"] = ""
        name = m.get("file") or m["name"]
        if m.get("file") and modelfile.extension(name):
            name = name[:-len(modelfile.extension(name)) - 1]
        mk = _key(name)
        hits = exact.get(name.removesuffix(":latest").removesuffix(".gguf"), [])
        if not hits:
            hits = [i for i in alike.get(mk[1], []) if _is_file_of(m, disk[i], mk, _key(disk[i]["name"]))]
            full = [i for i in hits if _key(disk[i]["name"])[1] == mk[1]]
            hits = full or [i for i in hits if disk[i]["provider"] == m["provider"]]
        hits = [i for i in hits if disk[i]["provider"] == m["provider"]] or hits
        if len({disk[i]["size_gb"] for i in hits}) != 1:
            continue  # none, or several that differ: do not guess
        d = disk[hits[0]]
        used.update(hits)
        for k in ("size_gb", "quant", "params", "family", "format", "task", "context_max", "experts"):
            if d.get(k) and not m.get(k):
                m[k] = d[k]
    for i, d in enumerate(disk):
        if i in used or (d["provider"] in online and d["provider"] in LIST_ALL and d.get("format", "") in ("", "GGUF", "MLX")):
            continue
        result.append({**d, "provider": d["provider"] + " (offline)" if d["provider"] == "Ollama" else d["provider"] + " (file)"})
    return result


def fit(size_gb: float, vram_gb: float, ram_gb: float) -> str:
    if size_gb <= 0:
        return ""
    if vram_gb > 0 and size_gb + OVERHEAD_GB <= vram_gb:
        return "100% VRAM"
    if size_gb + OVERHEAD_GB <= vram_gb + ram_gb - SYSTEM_RAM_GB:
        return "HYBRID RAM" if vram_gb >= 2 else "CPU RAM"  # small shared-memory GPUs hold almost no layers
    return "TOO LARGE"


def total_vram_gb() -> float:
    """VRAM a model can use: servers split layers across the GPUs of one vendor, so equal vendors add up.
    nvidia-smi first, then the driver's registry entries (any vendor)."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True,
                                      timeout=5, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        nvidia = sum(float(x) for x in out.split()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        nvidia = 0.0
    if sys.platform != "win32":
        return nvidia
    import winreg
    vendors: Dict[str, float] = {}
    root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    for i in range(32):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{root}\{i:04d}") as k:
                vendor = str(winreg.QueryValueEx(k, "ProviderName")[0])
                size = int(winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0]) / GB
        except (OSError, TypeError, ValueError):
            continue
        if "nvidia" not in vendor.lower():
            vendors[vendor] = vendors.get(vendor, 0) + (size if size >= 2 else 0)  # integrated GPUs hold no model
    return max([nvidia, *vendors.values()])
