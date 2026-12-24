"""Neural Telemetry backend: telemetry WebSocket on :8790 and a measuring proxy for local LLM servers on :11435."""
import asyncio
import json
import os
import sqlite3
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import httpx
import psutil
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse

import advisor
import assistant
import library
import machines
from providers import DATA_DIR, Provider, Registry

DB_PATH = Path(os.environ.get("NEURAL_DB") or DATA_DIR / "telemetry.db")
PROXY_PORT = int(os.environ.get("NEURAL_PROXY_PORT", "11435"))
MONITOR_PORT = int(os.environ.get("NEURAL_MONITOR_PORT", "8790"))
DISCOVER_S, DISK_SCAN_S = 5.0, 60.0
DISK_CHANGE_S = 15.0  # look again sooner while model files are changing
# Above this, the prompt came from the server's cache: it was not really read.
MAX_PREFILL_TPS = 50_000.0


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                model TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                ttft_ms REAL DEFAULT 0,
                duration_s REAL DEFAULT 0,
                tok_per_s REAL DEFAULT 0,
                peak_tok_per_s REAL DEFAULT 0
            )
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(generations)")}
        if "prefill_tok_per_s" not in cols:
            conn.execute("ALTER TABLE generations ADD COLUMN prefill_tok_per_s REAL DEFAULT 0")
        conn.commit()


GEN_COLS = (
    "id, ts, model, endpoint, prompt_tokens, completion_tokens, ttft_ms, "
    "duration_s, tok_per_s, peak_tok_per_s, COALESCE(prefill_tok_per_s, 0) AS prefill_tok_per_s"
)


def record_generation(rec: Dict[str, Any]) -> int:
    """Insert a GenRecord (without id); returns the new row id."""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO generations (
                ts, model, endpoint, prompt_tokens, completion_tokens,
                ttft_ms, duration_s, tok_per_s, peak_tok_per_s, prefill_tok_per_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["ts"], rec["model"], rec["endpoint"], rec["prompt_tokens"],
                rec["completion_tokens"], rec["ttft_ms"], rec["duration_s"],
                rec["tok_per_s"], rec["peak_tok_per_s"], rec["prefill_tok_per_s"],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def load_db_caches(limit: int = 30) -> tuple:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        recent = [
            dict(r)
            for r in conn.execute(
                f"SELECT {GEN_COLS} FROM generations ORDER BY id DESC LIMIT ?", (limit,)
            )
        ]
        stats = [
            {k: (round(v, 2) if isinstance(v, float) else v) for k, v in dict(r).items()}
            for r in conn.execute(
                """
                SELECT model, COUNT(*) AS runs,
                       AVG(tok_per_s) AS avg_tps, MAX(tok_per_s) AS best_tps,
                       AVG(ttft_ms) AS avg_ttft_ms,
                       COALESCE(AVG(NULLIF(prefill_tok_per_s, 0)), 0.0) AS avg_prefill_tps,
                       SUM(completion_tokens) AS total_tokens
                FROM generations WHERE completion_tokens > 0 AND tok_per_s > 0
                GROUP BY model ORDER BY runs DESC
                """
            )
        ]
    return recent, stats


TOK_INTERVAL = 0.033  # ~30 Hz "tok" stream
WS_QUEUE_MAX = 256  # ~8 s of backlog at 30 Hz before a stuck client is dropped
WS_SEND_TIMEOUT = 2.0


def num(x: Any) -> float:
    """Token counts come from other people's servers: anything that is not a number is ignored."""
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def dig(obj: Any, *keys: str) -> Any:
    for k in keys:
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj


class Gen:
    """One in-flight generation (proxied request or benchmark)."""

    def __init__(self, model: str, endpoint: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.model = model
        self.endpoint = endpoint
        self.t0 = time.perf_counter()
        self.first_tok_t: Optional[float] = None
        self.ts: deque = deque(maxlen=4096)
        self.tokens = 0  # content chunks seen (≈ tokens)
        self.prompt_tokens = 0
        self.completion_tokens = 0  # as reported by upstream (usage / eval_count)
        self.eval_ns = 0
        self.prompt_eval_ns = 0
        self.cached_tokens = 0
        self.peak = 0.0

    def feed(self, obj: Any, now: float) -> None:
        """Account one parsed JSON object (stream chunk or full response)."""
        if not isinstance(obj, dict):
            return
        choices, event = obj.get("choices"), str(obj.get("type") or "")
        if isinstance(choices, list):  # OpenAI-compatible
            d = dig(choices[0], "delta") if choices else None
            d = d if isinstance(d, dict) else {}
            has_tok = bool(
                d.get("content") or d.get("reasoning") or d.get("reasoning_content") or d.get("tool_calls")
            )
        elif event:  # Anthropic Messages and OpenAI Responses events
            has_tok = event == "content_block_delta" or (event.startswith("response.") and event.endswith(".delta"))
        else:  # Ollama native
            msg = obj.get("message")
            msg = msg if isinstance(msg, dict) else {}
            has_tok = bool(
                obj.get("response") or obj.get("thinking")
                or msg.get("content") or msg.get("thinking") or msg.get("tool_calls")
            )
        if has_tok:
            if self.first_tok_t is None:
                self.first_tok_t = now
            self.tokens += 1
            self.ts.append(now)
        for u in (obj.get("usage"), dig(obj, "message", "usage"), dig(obj, "response", "usage")):
            if isinstance(u, dict):
                self.prompt_tokens = num(u.get("prompt_tokens")) or num(u.get("input_tokens")) or self.prompt_tokens
                self.completion_tokens = num(u.get("completion_tokens")) or num(u.get("output_tokens")) or self.completion_tokens
                self.cached_tokens = (num(dig(u, "prompt_tokens_details", "cached_tokens")) or num(dig(u, "input_tokens_details", "cached_tokens"))
                                      or self.cached_tokens)
        t = obj.get("timings")
        if isinstance(t, dict):  # llama.cpp: exact timings; prompt_n excludes cached tokens
            self.cached_tokens = num(t.get("cache_n"))
            self.prompt_tokens = num(t.get("prompt_n")) + self.cached_tokens
            self.completion_tokens = num(t.get("predicted_n")) or self.completion_tokens
            self.prompt_eval_ns = num(t.get("prompt_ms")) * 1e6
            self.eval_ns = num(t.get("predicted_ms")) * 1e6
        if obj.get("done"):
            self.prompt_tokens = num(obj.get("prompt_eval_count")) or self.prompt_tokens
            self.completion_tokens = num(obj.get("eval_count")) or self.completion_tokens
            self.eval_ns = num(obj.get("eval_duration")) or self.eval_ns
            self.prompt_eval_ns = num(obj.get("prompt_eval_duration")) or self.prompt_eval_ns

    def _early_rate(self, now: float) -> float:
        # (n-1)/elapsed: n tokens span n-1 intervals; avoids a 1-token/1-ms spike
        el = now - self.first_tok_t if self.first_tok_t else 0.0
        return (self.tokens - 1) / el if self.tokens > 1 and el > 0 else 0.0

    def live_tps(self, now: float) -> float:
        if self.first_tok_t is None:
            return 0.0
        if now - self.first_tok_t < 1.0:
            return self._early_rate(now)
        while self.ts and now - self.ts[0] > 1.0:
            self.ts.popleft()
        rate = float(len(self.ts))
        self.peak = max(self.peak, rate)
        return rate

    def ttft_ms(self) -> float:
        return (self.first_tok_t - self.t0) * 1000.0 if self.first_tok_t else 0.0

    def record(self, end: float) -> Dict[str, Any]:
        n = self.completion_tokens or self.tokens
        # non-streaming: no first token, the whole request counts as ttft/duration
        ttft_s = (self.first_tok_t or end) - self.t0
        if self.eval_ns > 0:
            gen_s = self.eval_ns / 1e9
        elif self.first_tok_t is not None and self.tokens > 1 and self.tokens * 2 >= n:
            # only when really streamed: buffered tool-call replies arrive in one burst
            gen_s = end - self.first_tok_t
        else:
            gen_s = end - self.t0
        gen_s = max(gen_s, 0.001)
        tps = n / gen_s
        read_s = self.prompt_eval_ns / 1e9 or (ttft_s if self.first_tok_t is not None else 0.0)
        prefill = max(self.prompt_tokens - self.cached_tokens, 0) / read_s if read_s > 0 else 0.0
        if prefill > MAX_PREFILL_TPS:
            prefill = 0.0
        return {
            "id": None,
            "ts": time.time(),
            "model": self.model,
            "endpoint": self.endpoint,
            "prompt_tokens": int(self.prompt_tokens or 0),
            "completion_tokens": int(n),
            "ttft_ms": round(ttft_s * 1000.0, 1),
            "duration_s": round(gen_s, 3),
            "tok_per_s": round(tps, 2),
            "peak_tok_per_s": round(max(self.peak, tps), 2),
            "prefill_tok_per_s": round(prefill, 1),
        }


def memory(vram_gb: float) -> Dict[str, Any]:
    ram = psutil.virtual_memory()
    return {"ram_used_gb": round(ram.used / library.GB, 2), "ram_total_gb": round(ram.total / library.GB, 2),
            "ram_pct": ram.percent, "vram_total_gb": round(vram_gb, 2)}


class TelemetryState:
    def __init__(self) -> None:
        self.started_at: float = time.time()
        self.active: Dict[str, Gen] = {}
        self.current_model: str = "-"
        self.session_tokens: int = 0
        self.session_requests: int = 0
        self.session_gen_s: float = 0.0
        self.session_peak: float = 0.0
        self.system: Dict[str, Any] = memory(0.0)
        self.vram_gb: float = 0.0
        self.registry = Registry({PROXY_PORT, MONITOR_PORT})
        self.loaded: List[Dict[str, Any]] = []
        self.installed: List[Dict[str, Any]] = []
        self.hardware: Dict[str, Any] = {}
        self.disk_free_gb: float = 0.0
        self.disk: List[Dict[str, Any]] = []
        self.scanned: bool = False
        self.assistant = assistant.Assistant()
        self.network = machines.Network()
        self.cluster = machines.Cluster()
        self.sensors: Tuple[float, Optional[Dict[str, Any]]] = (float("-inf"), None)  # (when, figures), sent by the window
        self.machines: List[Dict[str, Any]] = []
        self.engine_live: Optional[Dict[str, Any]] = None
        self._seen_engine_reqs: Set[str] = set()
        self.diagnostics: List[Dict[str, str]] = []
        self.recent: List[Dict[str, Any]] = []
        self.model_stats: List[Dict[str, Any]] = []
        self.clients: Dict[WebSocket, asyncio.Queue] = {}
        self._tasks: Set[asyncio.Task] = set()

    def snapshot(self) -> Dict[str, Any]:
        is_generating = bool(self.active or self.engine_live)
        return {
            "type": "state",
            "ts": time.time(),
            "status": "GENERATING" if is_generating else "IDLE",
            "active_requests": len(self.active) + (1 if self.engine_live else 0),
            "llm_online": bool(self.registry.online),
            "providers": [p.info() for p in self.registry.online.values()],
            "current_model": self.current_model,
            "loaded_models": self.loaded,
            "installed_models": self.installed,
            "diagnostics": self.diagnostics,
            "recent": self.recent,
            "model_stats": self.model_stats,
            "session": {
                "total_tokens": self.session_tokens,
                "total_requests": self.session_requests,
                "avg_tps": round(self.session_tokens / self.session_gen_s, 2) if self.session_gen_s else 0.0,
                "peak_tps": round(self.session_peak, 2),
                "started_at": self.started_at,
            },
            "last": self.recent[0] if self.recent else None,
            "system": self.system,
            "hardware": self.hardware,
            "events": list(self.assistant.events),
            "assistant": self.assistant.headline,
            "machines": self.machines,
            "network": self.network.info(),
        }

    def broadcast(self, msg: Dict[str, Any]) -> None:
        """Non-blocking fan-out: each client has its own queue + writer task."""
        if not self.clients:
            return
        payload = json.dumps(msg)
        for ws, q in list(self.clients.items()):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:  # client stuck: drop it, wake its writer to exit
                self.clients.pop(ws, None)
                _close_queue(q)

    def start_gen(self, model: str, endpoint: str) -> Gen:
        g = Gen(model, endpoint)
        self.active[g.id] = g
        self.current_model = model
        self.broadcast(self.snapshot())
        return g

    def end_gen(self, g: Gen, save: bool = True) -> Dict[str, Any]:
        """Sync bookkeeping only; DB write runs in a background thread."""
        self.active.pop(g.id, None)
        rec = g.record(time.perf_counter())
        if not self.active:
            self.broadcast({
                "type": "tok", "t": time.time(), "req": g.id, "model": g.model,
                "tokens": rec["completion_tokens"], "prompt_tokens": rec["prompt_tokens"],
                "live_tps": 0.0, "avg_tps": rec["tok_per_s"], "ttft_ms": rec["ttft_ms"], "active": 0,
            })
        self.broadcast(self.snapshot())
        if save and rec["completion_tokens"] > 0:
            self.record(rec)
        return rec

    def record(self, rec: Dict[str, Any]) -> None:
        self.session_tokens += rec["completion_tokens"]
        self.session_requests += 1
        self.session_gen_s += rec["duration_s"]
        self.session_peak = max(self.session_peak, rec["peak_tok_per_s"])
        self.assistant.request(rec)
        t = asyncio.create_task(self._persist(rec))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _persist(self, rec: Dict[str, Any]) -> None:
        try:
            rec["id"] = await asyncio.to_thread(record_generation, rec)
            self.recent, self.model_stats = await asyncio.to_thread(load_db_caches)
        except sqlite3.Error as exc:
            print(f"history not saved: {exc}", file=sys.stderr)
        self.broadcast({"type": "gen_end", **rec})
        self.broadcast(self.snapshot())


def _close_queue(q: asyncio.Queue) -> None:
    while not q.empty():
        q.get_nowait()
    q.put_nowait(None)


def tok_message() -> Optional[Dict[str, Any]]:
    gens = list(state.active.values())
    if not gens:
        if state.engine_live:
            return dict(state.engine_live)
        return None
    now = time.perf_counter()
    live = sum(g.live_tps(now) for g in gens)
    g = gens[-1]  # most recently started request
    avg = (g.tokens / (now - g.first_tok_t)) if g.first_tok_t and now - g.first_tok_t >= 1.0 else g._early_rate(now)
    return {
        "type": "tok",
        "t": time.time(),
        "req": g.id,
        "model": g.model,
        "tokens": g.tokens,
        "prompt_tokens": g.prompt_tokens or 0,
        "live_tps": round(live, 1),
        "avg_tps": round(avg, 1),
        "ttft_ms": round(g.ttft_ms(), 1),
        "active": len(gens),
    }


async def tok_broadcaster() -> None:
    nxt = time.perf_counter()
    while True:
        nxt += TOK_INTERVAL
        delay = nxt - time.perf_counter()
        if delay < -0.1:  # fell far behind: resync instead of bursting
            nxt = time.perf_counter()
        await asyncio.sleep(max(delay, 0.0))
        try:
            msg = tok_message()
            if msg:
                state.broadcast(msg)
        except Exception:
            pass


state = TelemetryState()


# ---------------------------------------------------------------- polling

def engine_tick(p: Provider) -> Optional[Dict[str, Any]]:
    live = p.metrics.get("live") or {}
    if (live.get("state") or "idle") == "idle":
        return None
    tps = round(float(live.get("tok_s") or 0), 1)
    return {"type": "tok", "t": time.time(), "req": "engine-live", "model": p.loaded[0]["name"], "tokens": int(live.get("generated") or 0),
            "prompt_tokens": int(live.get("prompt_tokens") or 0), "live_tps": tps, "avg_tps": tps, "ttft_ms": 0.0, "active": 1}


def engine_records(p: Provider) -> List[Dict[str, Any]]:
    """Requests the engine completed on its own, oldest first, each returned once."""
    # requests from before this backend started are only skipped if they are already in the history
    known = {round(float(r["ts"]), 1) for r in state.recent}
    out = []
    for r in reversed(p.metrics.get("requests") or []):
        rid, tokens = str(r.get("id") or ""), int(r.get("output_tokens") or 0)
        if not rid or rid in state._seen_engine_reqs:
            continue
        state._seen_engine_reqs.add(rid)
        ts = float(r.get("time") or time.time())
        if tokens <= 0 or round(ts, 1) in known:
            continue
        prompt, ms = int(r.get("prompt_tokens") or 0), float(r.get("prompt_ms") or 0)
        read, tps = (prompt / ms * 1000 if ms > 0 else 0.0), round(float(r.get("decode_tok_s") or 0), 2)
        out.append({"id": None, "ts": ts, "model": p.loaded[0]["name"], "endpoint": str(r.get("path") or "/v1/chat/completions"),
                    "prompt_tokens": prompt, "completion_tokens": tokens, "ttft_ms": round(float(r.get("ttft_s") or 0) * 1000, 1),
                    "duration_s": round(float(r.get("duration_s") or 0), 3), "tok_per_s": tps, "peak_tok_per_s": tps,
                    "prefill_tok_per_s": round(read, 1) if read <= MAX_PREFILL_TPS else 0.0})
    return out


async def engine_poller(client: httpx.AsyncClient) -> None:
    """Some engines publish live figures themselves, so their traffic is measured without the proxy."""
    while True:
        # shortcut: only the first such engine is followed live, poll them all if people start running two at once
        p = next((x for x in state.registry.online.values() if x.kind == "metrics"), None)
        if p:
            try:
                r = await client.get(p.url + "/metrics", timeout=1.0)
                p.metrics = r.json()
                was, state.engine_live = state.engine_live, engine_tick(p)
                if was and not state.engine_live:
                    state.broadcast({**was, "t": time.time(), "live_tps": 0.0, "active": 0})
                for rec in engine_records(p):
                    state.record(rec)
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                state.engine_live = None
        else:
            state.engine_live = None
        await asyncio.sleep(0.15 if p else 1.0)


def writing_now() -> Dict[str, float]:
    """{engine url: tok/s}"""
    now, out = time.perf_counter(), {}
    for g in state.active.values():
        p = state.registry.route(g.model, g.endpoint.lstrip("/"))
        if p:
            out[p.url] = out.get(p.url, 0.0) + g.live_tps(now)
    live = next((p for p in state.registry.online.values() if p.kind == "metrics"), None)
    if live and state.engine_live:
        out[live.url] = state.engine_live["live_tps"]
    return out


def rebuild_machines() -> None:
    providers, rates = list(state.registry.online.values()), writing_now()
    at, sensors = state.sensors
    me = machines.this_pc(sensors if time.monotonic() - at < machines.SENSORS_S else None, state.hardware, state.system, providers, state.installed,
                          sum(rates.get(p.url, 0.0) for p in providers if not p.remote))
    state.network.mine = me
    state.machines = machines.overview(me, state.network.machines(), providers, rates, state.cluster, state.network.names)


def rebuild_models() -> None:
    providers = list(state.registry.online.values())
    state.system = memory(state.vram_gb)
    ram_gb = state.system["ram_total_gb"]
    last = state.recent[0]["model"] if state.recent else ""
    state.loaded = sorted((m for p in providers for m in p.loaded), key=lambda m: m["name"] != last)  # the one in use first
    installed = library.merge([m for p in providers for m in p.installed], state.disk, {p.name for p in providers})
    for m in installed:
        m["fit"] = "" if m.get("remote") else library.fit(m["size_gb"], state.vram_gb, ram_gb)
    state.installed = installed
    if not state.active:
        state.current_model = state.loaded[0]["name"] if state.loaded else "-"
    state.diagnostics = advisor.advise(
        providers, state.loaded, installed, state.model_stats, state.recent[0] if state.recent else None, state.hardware,
        state.vram_gb, ram_gb, state.system["ram_pct"], state.disk_free_gb, state.registry.locked)
    rebuild_machines()
    state.assistant.observe(state.snapshot(), tok_message(), state.registry.locked, state.scanned and bool(state.hardware), time.monotonic())


async def hardware_reader() -> None:
    state.hardware = await asyncio.to_thread(advisor.inventory)


async def disk_scanner() -> None:
    """On its own: a slow disk or a network folder must not hold up the live figures."""
    while True:
        changing = False
        try:
            state.disk = await asyncio.to_thread(library.scan_disk)
            changing = state.assistant.files(state.disk)
            state.disk_free_gb = await asyncio.to_thread(advisor.disk_free_gb)
        except Exception as exc:
            print(f"disk scan failed: {exc!r}", file=sys.stderr)
        state.scanned = True
        await asyncio.sleep(DISK_CHANGE_S if changing else DISK_SCAN_S)


async def exit_with_app() -> None:
    """If the window crashes or is killed, do not stay behind holding the ports."""
    pid = int(os.environ.get("NEURAL_PARENT_PID") or 0)
    while pid:
        if not psutil.pid_exists(pid):
            os._exit(0)
        await asyncio.sleep(3)


async def telemetry_poller(client: httpx.AsyncClient) -> None:
    state.network.load()
    state.vram_gb = await asyncio.to_thread(library.total_vram_gb)
    next_discover = 0.0
    while True:
        try:
            now = time.monotonic()
            if now >= next_discover:
                await state.registry.discover(client)
                next_discover = now + DISCOVER_S
            await state.registry.refresh(client)
            rebuild_models()
            state.broadcast(state.snapshot())
        except Exception as exc:  # one odd answer from a server must not stop the telemetry
            print(f"poll failed: {exc!r}", file=sys.stderr)
        await asyncio.sleep(1.0)


# ---------------------------------------------------------------- app

# Desktop apps and editors send these origins; a web page cannot forge them.
APP_SCHEMES = {"app", "file", "tauri", "vscode-webview", "vscode-file"}


def is_local_host(host: Optional[str]) -> bool:
    extra = {h.strip().lower() for h in os.environ.get("NEURAL_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return host in {"127.0.0.1", "localhost", "::1"} | extra


def is_allowed(host: str, origin: str) -> bool:
    try:
        if not is_local_host(urlsplit("//" + host).hostname):
            return False  # DNS rebinding: a public name that resolves to this PC
        if not origin:
            return True
        o = urlsplit(origin)
        return o.scheme in APP_SCHEMES or is_local_host(o.hostname)
    except ValueError:
        return False


class LocalOnly:
    """Binding to 127.0.0.1 is not enough: any web page open in a browser can reach it too."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            h = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
            if not is_allowed(h.get("host", ""), h.get("origin", "")):
                if scope["type"] == "websocket":
                    await receive()
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await JSONResponse({"error": "Only local clients are allowed"}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_db()
    state.recent, state.model_stats = load_db_caches()
    state.assistant.prime(state.model_stats)
    # no read timeout: a large offloaded model can take long to answer, and the client decides when to give up
    # trust_env=False: a system proxy must never see local traffic
    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0), limits=httpx.Limits(), trust_env=False) as client:
        app.state.client = client
        tasks = [asyncio.create_task(c) for c in (telemetry_poller(client), engine_poller(client), hardware_reader(), disk_scanner(),
                                                      exit_with_app(), tok_broadcaster(), state.cluster.follow(client, state.registry),
                                                      machines.find_neighbours(state.network, state.registry))]
        yield
        for t in tasks:
            t.cancel()
        await asyncio.to_thread(state.network.close)


app = FastAPI(title="Neural Telemetry", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(LocalOnly)


@app.get("/api/monitor/status")
async def monitor_status() -> JSONResponse:
    return JSONResponse(state.snapshot())


def auth_header(p: Provider) -> Dict[str, str]:
    return {"authorization": f"Bearer {p.key}"} if p.key else {}


async def set_model(req: Request, keep_alive: Any) -> JSONResponse:
    """Ollama loads or unloads a model through an empty prompt with a keep_alive."""
    try:
        data = await req.json()
        model, url = data.get("model"), data.get("url")
    except (ValueError, AttributeError):
        model = url = None
    if not model:
        return JSONResponse({"error": "No model specified"}, status_code=400)
    # the same model can be on two Ollama servers: act on the one the user clicked
    p = next((p for p in state.registry.online.values() if p.kind == "ollama" and p.serves(model) and url in (None, "", p.url)), None)
    if p is None:
        return JSONResponse({"error": "Load and unload are only supported for models served by Ollama"}, status_code=400)
    payload = {"model": model, "keep_alive": keep_alive}
    auth = auth_header(p)
    try:
        r = await app.state.client.post(p.url + "/api/generate", json=payload, headers=auth, timeout=300.0)
        if r.status_code == 400 and "does not support generate" in r.text:  # embedding models
            r = await app.state.client.post(p.url + "/api/embed", json={**payload, "input": ""}, headers=auth, timeout=300.0)
    except httpx.HTTPError as exc:
        return JSONResponse({"error": f"{p.name} did not answer: {exc or type(exc).__name__}"}, status_code=502)
    if r.status_code != 200:
        return JSONResponse({"error": f"{p.name}: {r.text[:300]}"}, status_code=502)
    p.next_refresh = 0.0  # show the change now
    return JSONResponse({"ok": True, "model": model})


@app.post("/api/monitor/load")
async def monitor_load(req: Request) -> JSONResponse:
    return await set_model(req, "30m")


@app.post("/api/monitor/unload")
async def monitor_unload(req: Request) -> JSONResponse:
    return await set_model(req, 0)


def chat_model() -> Optional[Tuple[Provider, Dict[str, Any]]]:
    """The model in memory, or the last one used on a server that does not say what is in memory."""
    ps = list(state.registry.online.values())
    last = state.recent[0]["model"] if state.recent else ""
    ready = sorted(((p, m) for p in ps for m in p.loaded), key=lambda x: x[1]["name"] != last)
    recent = [(p, m) for r in state.recent for p in ps if p.kind == "openai" for m in p.installed if m["name"] == r["model"]]
    return next((x for x in ready + recent if advisor.can_chat(x[1])), None)


async def chat(target: Optional[Tuple[Provider, Dict[str, Any]]], messages: List[Dict[str, str]], max_tokens: int, endpoint: str) -> Dict[str, Any]:
    """Runs a measured generation. Returns {"error"} or {"rec", "text"}."""
    if target is None:
        return {"error": "No chat model in memory: load one first", "status": 400}
    p, model = target[0], target[1]["name"]
    body: Dict[str, Any] = {"model": model, "stream": True, "messages": messages}
    if p.kind == "ollama":  # the native API reports exact timings
        url = p.url + "/api/chat"
        body["options"] = {"num_predict": max_tokens}
        if target[1].get("context_length"):  # any other value would make Ollama reload the model
            body["options"]["num_ctx"] = target[1]["context_length"]
        body["think"] = False
    else:
        url = p.url + "/v1/chat/completions"
        body["max_tokens"] = max_tokens
        if p.kind != "openai":  # an unknown server may refuse fields it does not know
            body["stream_options"] = {"include_usage": True}
    g = state.start_gen(model, endpoint)
    error, text = "", ""
    try:
        async with app.state.client.stream("POST", url, json=body, headers=auth_header(p), timeout=httpx.Timeout(300.0, connect=5.0)) as r:
            if r.status_code != 200:
                error = f"{p.name}: {(await r.aread()).decode(errors='replace')[:300]}"
            else:
                async for line in r.aiter_lines():
                    obj = feed_line(g, line.encode())
                    choices = obj.get("choices")
                    piece = dig(obj, "message", "content") or (dig(choices[0], "delta", "content") if isinstance(choices, list) and choices else None)
                    text += piece if isinstance(piece, str) else ""
    except httpx.HTTPError as exc:
        error = f"{p.name} did not answer: {exc or type(exc).__name__}"
    finally:
        rec = state.end_gen(g, save=p.kind != "metrics")  # it reports its own requests
    if error or not rec["completion_tokens"]:
        return {"error": error or "The model returned no tokens", "status": 502}
    return {"rec": rec, "text": text}


@app.post("/api/monitor/benchmark")
async def monitor_benchmark() -> JSONResponse:
    if state.active or state.engine_live:
        return JSONResponse({"error": "A generation is already running: it is being measured live"}, status_code=409)
    out = await chat(chat_model(), [{"role": "user", "content": "Explain Mixture-of-Experts in 3 concise sentences."}], 256, "benchmark")
    if "error" in out:
        return JSONResponse({"error": out["error"]}, status_code=out["status"])
    rec = out["rec"]
    return JSONResponse({**{k: rec[k] for k in ("model", "ttft_ms", "duration_s", "tok_per_s", "prefill_tok_per_s")},
                         "tokens": rec["completion_tokens"]})


@app.post("/api/monitor/ask")
async def monitor_ask(req: Request) -> JSONResponse:
    """Answers a question about this PC with the model in memory, or from the facts alone. Nothing leaves the machine."""
    try:
        body = await req.json()
        question, live, past = str(body["question"]).strip()[:2000], str(body.get("live") or "")[:4000], body.get("history")
    except (ValueError, KeyError, TypeError):
        question = ""
    if not question:
        return JSONResponse({"error": "Write a question first"}, status_code=400)
    target, snap, tok = chat_model(), state.snapshot(), tok_message()
    if target:
        ctx = target[1].get("context_length") or 8192
        max_tokens = min(1500, ctx // 4)
        system = advisor.briefing(snap, live, assistant.facts(question, snap, live, assistant.language(question)), ctx < 8192)
        room = (ctx - max_tokens) * 3 - len(system) - len(question)  # about 3 characters per token
        out = await chat(target, [{"role": "system", "content": system}, *assistant.history(past, room), {"role": "user", "content": question}], max_tokens, "ask")
        # some servers send the reasoning inline; an empty answer means it used all its tokens for reasoning
        text = out.get("text", "").split("</think>")[-1].strip()
        if text:
            return JSONResponse({"answer": text, "model": out["rec"]["model"]})
    return JSONResponse({"answer": assistant.answer(question, snap, tok, live, failed=bool(target)), "model": "built-in"})


@app.post("/api/monitor/network")
async def monitor_network(req: Request) -> JSONResponse:
    """Turns MY NETWORK on or off."""
    try:
        body = await req.json()
        enabled, code = body["enabled"], body.get("code") or ""
    except (ValueError, KeyError, TypeError, AttributeError):
        enabled = code = None
    if not isinstance(enabled, bool) or not isinstance(code, str):
        return JSONResponse({"error": "Send {\"enabled\": true or false} and, if you have one, the \"code\" of your other PC"}, status_code=400)
    error = await asyncio.to_thread(state.network.set, enabled, code.strip()[:100])
    if error:
        return JSONResponse({"error": error}, status_code=400)
    rebuild_machines()
    state.broadcast(state.snapshot())
    return JSONResponse({"ok": True, "network": state.network.info()})


@app.post("/api/monitor/sensors")
async def monitor_sensors(req: Request) -> JSONResponse:
    """The window reads the GPU drivers and sends the figures about once per second."""
    try:
        state.sensors = (time.monotonic(), machines.clean_sensors(await req.json()))
    except (ValueError, RecursionError):
        return JSONResponse({"error": "Not valid JSON"}, status_code=400)
    return JSONResponse({"ok": True})


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=WS_QUEUE_MAX)
    q.put_nowait(json.dumps(state.snapshot()))
    state.clients[ws] = q

    async def reader() -> None:
        try:
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
        except Exception:
            pass
        _close_queue(q)

    rt = asyncio.create_task(reader())
    try:
        while True:
            msg = await q.get()
            if msg is None:
                break
            await asyncio.wait_for(ws.send_text(msg), WS_SEND_TIMEOUT)
    except Exception:
        pass
    finally:
        state.clients.pop(ws, None)
        rt.cancel()
        try:
            await ws.close()
        except Exception:
            pass


# ---------------------------------------------------------------- measuring proxy

GEN_PATHS = {"v1/chat/completions", "v1/completions", "v1/responses", "v1/messages", "api/chat", "api/generate"}
USAGE_PATHS = {"v1/chat/completions", "v1/completions"}
SKIP_REQUEST = {"host", "content-length", "connection"}
SKIP_RESPONSE = {"content-encoding", "transfer-encoding", "content-length", "connection"}


def feed_line(g: Gen, line: bytes) -> Dict[str, Any]:
    """Measures one SSE or NDJSON line and returns its object ({} if there is none)."""
    line = line.strip()
    if line.startswith(b"data:"):
        line = line[5:].strip()
    try:
        obj = json.loads(line) if line.startswith(b"{") else {}
    except ValueError:
        return {}
    try:
        g.feed(obj, time.perf_counter())
    except Exception as exc:  # measuring must never break the client's stream
        print(f"chunk not measured: {exc!r}", file=sys.stderr)
    return obj


def is_usage_only(line: bytes) -> bool:
    """The extra chunk we asked for: clients that did not ask often crash on its empty "choices"."""
    if not line.startswith(b"data:") or b'"usage"' not in line:
        return False
    try:
        obj = json.loads(line[5:])
    except ValueError:
        return False
    return isinstance(obj, dict) and obj.get("choices") == [] and bool(obj.get("usage"))


@app.get("/v1/models")
async def all_models(request: Request) -> JSONResponse:
    """One list for every server, so a client only needs the proxy address."""
    seen: Dict[str, Dict[str, Any]] = {}
    for p in state.registry.online.values():
        for m in p.installed:
            seen.setdefault(m["name"], {"id": m["name"], "object": "model", "created": 0, "owned_by": p.name})
    headers = {"x-neural-telemetry": "1"}
    if "origin" in request.headers:  # already checked by LocalOnly
        headers["access-control-allow-origin"] = request.headers["origin"]
    return JSONResponse({"object": "list", "data": list(seen.values())}, headers=headers)


class ClientGone(Exception):
    pass


async def send(request: Request, upstream: httpx.Request) -> httpx.Response:
    """Waits for the first bytes, but stops the server's work if the client gives up while the prompt is read."""
    task = asyncio.create_task(app.state.client.send(upstream, stream=True))
    try:
        while not (await asyncio.wait({task}, timeout=1.0))[0]:
            if await request.is_disconnected():
                raise ClientGone
        return task.result()
    finally:
        task.cancel()


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
async def proxy(path: str, request: Request) -> Response:
    body = await request.body()
    try:
        data = json.loads(body) if body else None
    except ValueError:
        data = None
    data = data if isinstance(data, dict) else {}
    model = str(data.get("model") or data.get("name") or "")
    p = state.registry.route(model, path)
    if p is None:
        return JSONResponse({"error": "No local LLM server found"}, status_code=503)
    # these engines report their own requests: measuring them here too would count them twice
    measured = request.method == "POST" and path in GEN_PATHS and p.kind != "metrics"
    plain, ask_usage = body, measured and path in USAGE_PATHS and bool(data.get("stream")) and "stream_options" not in data
    if ask_usage:
        body = json.dumps({**data, "stream_options": {"include_usage": True}}, ensure_ascii=False).encode()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in SKIP_REQUEST} | auth_header(p)
    # the raw path keeps escapes such as %2F in model names
    url = p.url + request.scope["raw_path"].decode("latin-1") + (f"?{request.url.query}" if request.url.query else "")

    def build(content: bytes) -> httpx.Request:
        return app.state.client.build_request(request.method, url, content=content, headers=headers)

    g = state.start_gen(model or "-", "/" + path) if measured else None
    try:
        resp = await send(request, build(body))
        if ask_usage and resp.status_code in (400, 422):  # a strict server refused the field we added
            await resp.aclose()
            ask_usage = False
            resp = await send(request, build(plain))
    except ClientGone:
        if g:
            state.end_gen(g)
        return Response(status_code=499)
    except httpx.HTTPError as exc:
        if g:
            state.end_gen(g)
        return JSONResponse({"error": f"{p.name} did not answer: {exc or type(exc).__name__}"}, status_code=502)
    except BaseException:
        if g:
            state.end_gen(g)
        raise

    kind = resp.headers.get("content-type", "")
    lines = "event-stream" in kind or "ndjson" in kind

    async def forward() -> AsyncIterator[bytes]:
        buf = b""
        try:
            async for chunk in resp.aiter_bytes():
                if not (ask_usage and lines):
                    yield chunk  # forward first, parse after: never delay the client
                if g is None:
                    continue
                buf += chunk
                while lines and b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if ask_usage and not is_usage_only(line):
                        yield line + b"\n"
                    feed_line(g, line)
            if g is not None:
                if ask_usage and lines and buf:
                    yield buf
                feed_line(g, buf)
        finally:
            if g:
                state.end_gen(g)
            await resp.aclose()

    return StreamingResponse(forward(), status_code=resp.status_code, headers={k: v for k, v in resp.headers.items() if k.lower() not in SKIP_RESPONSE})


async def main() -> None:
    # The proxy socket shares the app but not the lifespan: startup must run once.
    servers = [uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan=ls))
               for port, ls in ((MONITOR_PORT, "on"), (PROXY_PORT, "off"))]
    await asyncio.gather(*(s.serve() for s in servers))


if __name__ == "__main__":
    # a windowed executable has no console: uvicorn's logging needs real streams
    if sys.stdout is None or sys.stderr is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        log = open(DATA_DIR / "server.log", "w", buffering=1, encoding="utf-8")
        sys.stdout, sys.stderr = sys.stdout or log, sys.stderr or log
    asyncio.run(main())
