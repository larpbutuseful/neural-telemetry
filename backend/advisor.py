"""Hardware inventory and the advice derived from it. Every note states a measured or detected fact."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import library

Note = Dict[str, str]
GB = 1024 ** 3
MEMORY_TYPES = {20: "DDR", 21: "DDR2", 24: "DDR3", 26: "DDR4", 34: "DDR5", 30: "LPDDR4", 35: "LPDDR5"}
NOT_CHAT = re.compile(r"embed|rerank|bge-|minilm|whisper", re.I)
Q4_GB_PER_B = 0.6  # typical size of a Q4_K_M model per billion parameters
OVERHEAD_GB = 1.5
SLOW = 0.6          # share of the usual speed below which a request counts as slow
RAM_FULL_PCT = 88

INVENTORY = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
@{
  cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed)
  memory = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity, Speed, ConfiguredClockSpeed, SMBIOSMemoryType)
  board = @(Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer, Product)
  gpu = @(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion)
  npu = @(Get-PnpDevice -Class ComputeAccelerator -Status OK | Select-Object FriendlyName)
  disk = @(Get-PhysicalDisk | Select-Object FriendlyName, MediaType, Size)
  os = @(Get-CimInstance Win32_OperatingSystem | Select-Object Caption, BuildNumber)
} | ConvertTo-Json -Compress -Depth 4
"""


def inventory() -> Dict[str, Any]:
    """What is inside this PC. Takes about two seconds, so it is read once. No serial numbers are collected."""
    if sys.platform != "win32":
        return {}
    try:
        out = subprocess.run([os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", INVENTORY], capture_output=True, timeout=30,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
        return summarise(json.loads(out.decode("utf-8")))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"hardware inventory failed: {exc!r}", file=sys.stderr)
        return {}


def summarise(raw: Dict[str, Any]) -> Dict[str, Any]:
    def rows(key: str) -> List[Dict[str, Any]]:
        return [r for r in raw.get(key) or [] if isinstance(r, dict)]

    cpu, mem, board, os_ = rows("cpu"), rows("memory"), rows("board"), rows("os")
    return {
        "cpu": " + ".join(str(c.get("Name") or "").strip() for c in cpu),
        "cores": sum(c.get("NumberOfCores") or 0 for c in cpu), "threads": sum(c.get("NumberOfLogicalProcessors") or 0 for c in cpu),
        "cpu_mhz": max((c.get("MaxClockSpeed") or 0 for c in cpu), default=0),
        "ram_modules": len(mem), "ram_type": next((MEMORY_TYPES[m["SMBIOSMemoryType"]] for m in mem if m.get("SMBIOSMemoryType") in MEMORY_TYPES), ""),
        "ram_mts": min((m.get("ConfiguredClockSpeed") or 0 for m in mem), default=0),
        "ram_rated_mts": min((m.get("Speed") or 0 for m in mem), default=0),
        "board": " ".join(str(board[0].get(k) or "") for k in ("Manufacturer", "Product")).strip() if board else "",
        "gpus": [f"{g.get('Name')} (driver {g.get('DriverVersion')})" for g in rows("gpu")],
        "npu": ", ".join(str(n.get("FriendlyName")) for n in rows("npu")),
        "disks": [f"{str(d.get('FriendlyName')).strip()} {d.get('MediaType') if d.get('MediaType') in ('SSD', 'HDD') else ''} {(d.get('Size') or 0) / 1e12:.1f} TB"
                  .replace("  ", " ") for d in rows("disk")],
        "os": f"{os_[0].get('Caption')} (build {os_[0].get('BuildNumber')})" if os_ else "",
    }


def params_b(m: Dict[str, Any]) -> float:
    """Billions of parameters, from '30.5B', '137M', '8x7B' or 'E4B'."""
    match = re.fullmatch(r"(?:(\d+)X|E)?([\d.]+)([BM])", str(m.get("params") or "").upper())
    if not match:
        return 0.0
    return int(match[1] or 1) * float(match[2]) / (1 if match[3] == "B" else 1000)


def can_chat(m: Dict[str, Any]) -> bool:
    """What the engine or the file says about the model comes first, its name only when they say nothing."""
    return m["task"] in ("chat", "vision") if m.get("task") else not NOT_CHAT.search(m["name"])


def best_model(installed: List[Dict[str, Any]], fit: str = "100% VRAM", below_gb: float = 1e9) -> Optional[Dict[str, Any]]:
    """The largest chat model with the given fit: with equal size on disk, more parameters win."""
    rows = [m for m in installed if m.get("fit") == fit and m["size_gb"] < below_gb and can_chat(m)]
    return max(rows, key=lambda m: (params_b(m), m["size_gb"]), default=None)


def advise(providers: List[Any], loaded: List[Dict[str, Any]], installed: List[Dict[str, Any]], stats: List[Dict[str, Any]],
           last: Optional[Dict[str, Any]], hardware: Dict[str, Any], vram_gb: float, ram_gb: float, ram_pct: float, disk_free_gb: float,
           locked: Sequence[str] = ()) -> List[Note]:
    notes: List[Note] = []

    def note(level: str, title: str, detail: str) -> None:
        notes.append({"level": level, "title": title, "detail": detail})

    best = best_model(installed)
    if not providers:
        note("crit", "NO LLM SERVER FOUND", "Start any local LLM server: it is detected automatically.")
    elif not loaded and all(p.kind == "openai" for p in providers):
        note("info", "SERVER READY", "Custom servers do not say which model is in memory. Send a request through the proxy to measure it.")
    elif not loaded:
        note("info", "NO MODEL IN MEMORY", f"{', '.join(p.name for p in providers)} idle: load a model or send a prompt.")

    for url in locked:
        note("warn", "SERVER NEEDS AN API KEY", f"{url} refused the connection. Add its key in SETTINGS, MY SERVERS AND FOLDERS.")
    unknown: List[Dict[str, Any]] = []
    for m in loaded:
        if m.get("remote"):
            note("info", "RUNS ON ANOTHER PC", f"{library.shown_name(m['name'])} is on {m['url'].split('//')[-1]}: its memory is not visible from here.")
        elif not m["split_known"]:
            unknown.append(m)
        elif m["cpu_pct"] > 5:
            heavy = m["cpu_pct"] > 50
            alt = best_model(installed, below_gb=m["size_gb"])
            note("warn" if heavy else "info", f"{'RAM OFFLOAD' if heavy else 'HYBRID SPLIT'} ({m['cpu_pct']:.0f}% CPU / {m['gpu_pct']:.0f}% GPU)",
                 f"{library.shown_name(m['name'])} ({m['size_gb']:.1f} GB) is partly in system RAM, which limits its speed."
                 + (f" {library.shown_name(alt['name'])} should fit entirely in VRAM." if alt else ""))
        else:
            note("ok", "100% GPU RESIDENT", f"{library.shown_name(m['name'])} runs entirely in VRAM.")

    if unknown:
        what = library.shown_name(unknown[0]["name"]) if len(unknown) == 1 else f"{len(unknown)} models"
        note("info", "MEMORY SPLIT NOT REPORTED", f"{', '.join(sorted({m['provider'] for m in unknown}))} does not report the VRAM and RAM used by {what}.")

    usual = next((s for s in stats if last and s["model"] == last["model"] and s["runs"] >= 5), None)
    if usual and 0 < last["tok_per_s"] < usual["avg_tps"] * SLOW:
        note("warn", "SLOWER THAN USUAL", f"{last['model']} wrote {last['tok_per_s']:.0f} tok/s against an average of {usual['avg_tps']:.0f}. "
             "Check for other programs using the GPU or a longer context.")
    if ram_pct > RAM_FULL_PCT:
        note("crit", f"SYSTEM RAM AT {ram_pct:.0f}%", "Risk of disk swapping and heavy slowdown for offloaded models.")
    if 0 < disk_free_gb < 20:
        note("warn", f"ONLY {disk_free_gb:.0f} GB FREE ON DISK", "Downloading a new model may fail.")

    if best and not any(m["name"] == best["name"] for m in loaded):
        note("info", "BEST FIT FOR THIS PC", f"{library.shown_name(best['name'])} is the largest installed model estimated to run entirely in VRAM ({best['size_gb']:.1f} of {vram_gb:.0f} GB).")
    fast = max((s for s in stats if s["runs"] >= 3), key=lambda s: s["avg_tps"], default=None)
    if fast and len(stats) > 1:
        note("info", "FASTEST MEASURED", f"{fast['model']}: {fast['avg_tps']:.0f} tok/s on average over {fast['runs']} runs.")
    if vram_gb >= 4:
        note("info", "WHAT THIS PC CAN RUN", f"At Q4, models up to about {(vram_gb - OVERHEAD_GB) / Q4_GB_PER_B:.0f}B fit in {vram_gb:.0f} GB of VRAM. "
             f"With RAM offload, up to about {max(vram_gb + ram_gb - 4 - OVERHEAD_GB, 0) / Q4_GB_PER_B:.0f}B, much slower.")
    elif ram_gb:
        note("info", "WHAT THIS PC CAN RUN", f"Without a large GPU, models run on the CPU. Up to about {max(ram_gb - 4 - OVERHEAD_GB, 0) / Q4_GB_PER_B:.0f}B fits "
             "in RAM at Q4; 4B or smaller stays responsive.")

    if hardware.get("ram_modules") == 1:
        note("info", "SINGLE MEMORY MODULE", "A second matching module can double the memory bandwidth, which decides the speed of models in RAM.")
    if 0 < hardware.get("ram_mts", 0) < hardware.get("ram_rated_mts", 0) * 0.95:
        note("info", "RAM BELOW ITS RATED SPEED", f"Running at {hardware['ram_mts']} of {hardware['ram_rated_mts']} MT/s: enable XMP or EXPO in the BIOS.")
    return notes


def disk_free_gb() -> float:
    path = Path(os.environ.get("OLLAMA_MODELS") or Path.home())
    try:
        return shutil.disk_usage(path).free / GB
    except OSError:
        return 0.0


SYSTEM_PROMPT = """You are the assistant built into Neural Telemetry, a monitor for local AI models. You run on the user's own PC.
Answer in the language of the question, in a few short plain-text sentences, without Markdown.
Use only the live data below for facts about this PC. If something is not in it, say you cannot see it. You cannot change anything on the PC.
The "facts" are already calculated: trust them and do not redo the arithmetic.
LIVE DATA:
"""


def briefing(snapshot: Dict[str, Any], live: str, facts: Sequence[str] = (), small: bool = False) -> str:
    """small: keep it short for a model with little context."""
    def pick(m: Dict[str, Any], *keys: str) -> Dict[str, Any]:
        return {k: m[k] for k in keys if m.get(k) not in (None, "", 0)}

    def row(m: Dict[str, Any]) -> str:
        ctx = f"context up to {m['context_max']}" if m.get("context_max") else ""
        return " | ".join(str(x) for x in (m["name"], m["params"], m["quant"], m.get("format"), m.get("task"), ctx, f"{m['size_gb']} GB", m.get("fit")) if x)

    data = {
        "hardware": snapshot["hardware"], "memory": snapshot["system"],
        "engines": [{**pick(p, "name", "version", "url", "models"), "kind": p["id"]} for p in snapshot["providers"]],
        "loaded": [{**pick(m, "name", "provider", "quant", "format", "task", "size_gb", "vram_gb", "ram_gb", "context_length", "context_max"), "split_known": m["split_known"]}
                   for m in snapshot["loaded_models"]],
        "installed": [row(m) for m in snapshot["installed_models"][:8 if small else 40]],
        "measured_speed": [pick(s, "model", "runs", "avg_tps", "best_tps", "avg_ttft_ms") for s in snapshot["model_stats"][:3 if small else 10]],
        "last_requests": [pick(r, "model", "tok_per_s", "ttft_ms", "completion_tokens") for r in snapshot["recent"][:2 if small else 5]],
        "machines": [{**pick(m, "name", "source", "cpu", "ram_total_gb", "engines", "models", "tps"), "this_pc": m["self"], "online": m["online"],
                      "gpus": [f"{g['name']}, {g['vram_used_gb']} of {g['vram_total_gb']} GB VRAM used" + (f", load {g['load']:.0f}%" if g["load"] >= 0 else "") for g in m["gpus"]]}
                     for m in (snapshot.get("machines") or [])[:3 if small else 10]] if len(snapshot.get("machines") or []) > 1 else [],
        "advice": [f"{d['title']}: {d['detail']}" for d in snapshot["diagnostics"] if not small or d["level"] in ("warn", "crit")],
        "recent_events": [f"{max(time.time() - e['ts'], 0) / 60:.0f} min ago: {e['title']}: {e['detail']}" for e in snapshot["events"][:3 if small else 8]],
    }
    # last, where small models pay most attention
    return SYSTEM_PROMPT + json.dumps(data, ensure_ascii=False) + "\nSENSORS RIGHT NOW:\n" + live[:800 if small else 2000] + "\nfacts:\n" + "\n".join(facts)
