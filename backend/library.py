"""Finds model files on disk and estimates how well a model fits this PC."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from providers import GB, custom_lines, model_entry, same_model

SHARD = re.compile(r"-(\d{5})-of-\d{5}$")
OVERHEAD_GB = 1.5      # KV cache + runtime context
SYSTEM_RAM_GB = 4.0    # left to the OS


def model_dirs() -> List[Tuple[str, Path]]:
    home = Path.home()
    appdata, local = (Path(os.environ.get(k) or home) for k in ("APPDATA", "LOCALAPPDATA"))
    hf = os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or home / ".cache" / "huggingface") / "hub"
    dirs = [
        ("LM Studio", home / ".lmstudio" / "models"), ("LM Studio", home / ".cache" / "lm-studio" / "models"),
        ("Hugging Face", Path(hf)), ("llama.cpp", local / "llama.cpp"),
        ("Jan", appdata / "Jan" / "data"), ("GPT4All", local / "nomic.ai" / "GPT4All"),
    ]
    extra = os.environ.get("NEURAL_MODEL_DIRS", "").split(os.pathsep)
    extra += [x for x in custom_lines() if "://" not in x]
    return dirs + [(Path(d).name or d, Path(d)) for d in (x.strip().strip('"') for x in extra) if d]


def _hf_models(root: Path) -> Iterator[Dict[str, Any]]:
    """Safetensors models in the Hugging Face cache, named as vLLM and SGLang serve them."""
    for repo in root.glob("models--*"):
        sizes = [0]
        for snap in (repo / "snapshots").glob("*"):
            if (snap / "config.json").is_file():  # image pipelines have none at the top level
                sizes.append(sum(f.stat().st_size for f in snap.glob("*.safetensors") if f.exists()))
        if max(sizes):
            yield model_entry(repo.name[8:].replace("--", "/"), "Hugging Face", max(sizes))


def _gguf_files(source: str, root: Path) -> Iterator[Dict[str, Any]]:
    sizes: Dict[str, int] = {}
    for folder, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(".gguf") or "mmproj" in f.lower():
                continue
            key = os.path.join(folder, SHARD.sub("", f[:-5]))
            try:
                sizes[key] = sizes.get(key, 0) + os.stat(os.path.join(folder, f)).st_size
            except OSError:
                continue  # dangling link or file being moved
    for key, size in sizes.items():
        yield model_entry(os.path.basename(key), source, size)


def _ollama_manifests() -> Iterator[Dict[str, Any]]:
    root = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models") / "manifests"
    for f in root.rglob("*"):
        try:
            if not f.is_file():
                continue
            layers = json.loads(f.read_text(encoding="utf-8")).get("layers") or []
        except (OSError, ValueError, AttributeError):
            continue
        parts = f.relative_to(root).parts
        if len(parts) < 3:
            continue
        repo = parts[2:-1] if parts[:2] == ("registry.ollama.ai", "library") else parts[1:-1] if parts[0] == "registry.ollama.ai" else parts[:-1]
        size = sum(x.get("size") or 0 for x in layers if str(x.get("mediaType", "")).endswith("image.model"))
        if size:  # cloud models have no local weights
            yield model_entry("/".join(repo) + ":" + parts[-1], "Ollama", size)


def scan_disk() -> List[Dict[str, Any]]:
    out: Dict[Tuple[str, float], Dict[str, Any]] = {}
    for source, root in model_dirs():
        for m in _gguf_files(source, root):
            out.setdefault((m["name"].lower(), m["size_gb"]), m)
        if source == "Hugging Face":
            out.update({(m["name"].lower(), m["size_gb"]): m for m in _hf_models(root)})
    return list(out.values()) + list(_ollama_manifests())


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def merge(served: List[Dict[str, Any]], disk: List[Dict[str, Any]], online: set) -> List[Dict[str, Any]]:
    """Served models first, then files no running server lists. Fills in sizes LM Studio does not report."""
    result = [dict(m) for m in served]
    for m in result:
        if not m["size_gb"]:
            hits = [d for d in disk if _norm(m["name"].split("/")[-1].removesuffix(".gguf")) in _norm(d["name"])]
            if len(hits) == 1:
                m["size_gb"] = hits[0]["size_gb"]
                m["quant"] = m["quant"] or hits[0]["quant"]
                m["params"] = m["params"] or hits[0]["params"]
    for d in disk:
        # an online server is the authority on its own folder
        if d["provider"] in online or any(same_model(d["name"], m["name"].removesuffix(".gguf")) for m in result):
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
