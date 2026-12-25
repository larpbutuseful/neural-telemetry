import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import advisor
import library
import providers
import server
from providers import Provider, Registry, identify, loaded_entry, model_entry, refresh

URL = "http://127.0.0.1:9000"
GB = 1024 ** 3


def openai_list(owner, **extra):
    return {"object": "list", "data": [{"id": "m-7b-q4_k_m", "owned_by": owner, **extra}]}


FAKES = {
    "ollama": {
        "/v1/models": openai_list("library"), "/api/version": {"version": "0.9"},
        "/api/tags": {"models": [{"name": "m:7b", "size": 10 * GB, "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"}}]},
        "/api/ps": {"models": [{"name": "m:7b", "size": 10 * GB, "size_vram": 4 * GB, "context_length": 8192}]}},
    "lmstudio": {
        "/v1/models": openai_list("organization_owner"),
        "/api/v0/models": {"data": [{"id": "a", "state": "loaded", "max_context_length": 4096}, {"id": "b", "state": "not-loaded"}]}},
    "llamacpp": {
        "/v1/models": openai_list("llamacpp", meta={"size": 4 * GB, "n_params": 7.2e9, "n_ctx_train": 32768}),
        "/props": {"default_generation_settings": {"n_ctx": 16384}}},
    "vllm": {"/v1/models": openai_list("vllm", max_model_len=2048)},
    # KoboldCpp also answers on the Ollama endpoints
    "koboldcpp": {"/v1/models": openai_list("koboldcpp"), "/api/extra/version": {"result": "KoboldCpp"},
                  "/api/tags": {"models": []}, "/api/version": {"version": "0.7"}},
    "openai": {"/v1/models": openai_list("someone")},
}


def client_for(routes):
    def handler(req):
        body = routes.get(req.url.path)
        return httpx.Response(200, json=body) if body is not None else httpx.Response(404, json={"error": "nope"})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def detect(routes):
    async def go():
        async with client_for(routes) as c:
            p = await identify(c, URL, "")
            if p:
                assert await refresh(c, p)
            return p
    return asyncio.run(go())


@pytest.mark.parametrize("kind", FAKES)
def test_each_server_is_recognised(kind):
    p = detect(FAKES[kind])
    assert p.kind == kind and p.installed
    assert p.loaded


def test_an_unknown_engine_names_itself():
    """No engine has to be known in advance: name, quantisation and size come from what is running."""
    live = {"engine": {"model": "my-model", "quant": "NVFP4", "max_context": 4096}, "live": {"state": "idle"}, "requests": []}
    props = {"build_info": "fastengine 0.8.0", "model_path": "C:\\models\\My-35B-A3B-NVFP4.bin"}
    # it also imitates KoboldCpp, as some engines do
    p = detect({"/v1/models": openai_list("fastengine"), "/metrics": live, "/props": props, "/api/extra/version": {"result": "KoboldCpp"}})
    m = p.loaded[0]
    assert (p.kind, p.name, m["quant"], m["params"], m["context_length"]) == ("metrics", "Fastengine", "NVFP4", "35B", 4096)
    assert detect({**FAKES["openai"], "/health": {"service": "other-engine"}}).name == "Other-engine"
    assert detect({**FAKES["openai"], "/metrics": {"engine": {}}}).kind == "openai"  # no live figures: measured by the proxy
    assert [providers.tidy_name(x) for x in ("FastAPI", "ok", "b4321-ab12", "ollama", "Tiny LLM v2.1", None, "<b>")] == ["", "", "", "Ollama", "Tiny LLM", "", ""]


def test_a_program_with_an_ai_runtime_is_asked(monkeypatch):
    class Proc:
        def __init__(self, pid):
            self.pid = pid

        def name(self):
            return {1: "newengine.exe", 2: "notes.exe"}[self.pid]

        def create_time(self):
            return 1.0

        def memory_maps(self):
            return [type("M", (), {"path": {1: "C:\\x\\nvcuda64.dll", 2: "C:\\x\\user32.dll"}[self.pid]})]
    monkeypatch.setattr(providers.psutil, "Process", Proc)
    providers._runtimes.clear()
    assert [providers._process_hint(i) for i in (1, 2)] == ["Newengine", None]
    assert providers._process_hint(2, usual_port=True) == "Notes"
    providers._runtimes.clear()


def test_unrelated_service_is_rejected():
    assert detect({}) is None
    assert detect({"/v1/models": {"errorCode": "route_handler_not_found"}}) is None


def test_homemade_servers():
    # a generic list of several models does not prove which one is in memory
    p = detect({"/v1/models": {"data": [{"id": "a"}, {"id": "b"}, {"no": "id"}]}})
    assert [m["name"] for m in p.installed] == ["a", "b"] and not p.loaded
    assert detect({"/v1/models": [{"id": "a", "meta": "odd"}]}).loaded
    assert detect({"/openapi.json": {"paths": {"/v1/chat/completions": {}}}}).listless


def test_one_odd_or_busy_server_does_not_hide_the_others(monkeypatch):
    calls = {"busy": False}

    def handler(req):
        port = req.url.port
        if port == 2 and calls["busy"]:
            raise httpx.ReadTimeout("generating")
        if port == 3:
            return httpx.Response(401)
        if req.url.path != "/v1/models":
            return httpx.Response(404)
        return httpx.Response(200, json=openai_list("x", **({"meta": {"size": "big"}} if port == 1 else {})))
    monkeypatch.setattr(providers, "listening_candidates", lambda _: {f"http://127.0.0.1:{i}": "X" for i in (1, 2, 3)})
    monkeypatch.setattr(providers, "configured", dict)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            reg = Registry(set())
            await reg.discover(c)
            assert sorted(reg.online) == ["http://127.0.0.1:1", "http://127.0.0.1:2"] and reg.locked == ["http://127.0.0.1:3"]
            calls["busy"] = True
            reg.online["http://127.0.0.1:2"].next_refresh = 0
            await reg.refresh(c)
            assert "http://127.0.0.1:2" in reg.online
    asyncio.run(go())


def test_keys_are_sent_but_never_shown(web):
    p = web.state.registry.online["2"]
    p.key = "s3cret"
    web.post("/v1/chat/completions", json={"model": "b"}, headers={"authorization": "Bearer dummy"})
    assert web.seen[-1].headers["authorization"] == "Bearer s3cret"
    assert "s3cret" not in web.get("/api/monitor/status").text + repr(p)


def test_reported_details():
    m = detect(FAKES["ollama"]).loaded[0]
    assert (m["vram_gb"], m["ram_gb"], m["gpu_pct"], m["split_known"]) == (4, 6, 40, True)
    m = detect(FAKES["llamacpp"]).loaded[0]
    assert (m["context_length"], m["params"], m["quant"], m["split_known"]) == (16384, "7.2B", "Q4_K_M", False)
    assert [x["active"] for x in detect(FAKES["lmstudio"]).installed] == [True, False]


def test_ollama_host_never_points_back_at_the_proxy(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11435")
    monkeypatch.setenv("NEURAL_PROVIDERS", "http://10.0.0.5:11434/")
    monkeypatch.setattr(providers, "custom_lines", lambda: ["http://localhost:9000/v1/ key=abc", "D:\\Models"])
    assert providers.configured() == {"http://10.0.0.5:11434": "", "http://127.0.0.1:11435": "", "http://127.0.0.1:9000": "abc"}
    assert Registry({11435})._is_self("http://127.0.0.1:11435")


def test_private_child_servers_are_ignored(monkeypatch):
    class Proc:
        tree = {1: ("ollama.exe", None), 2: ("llama-server.exe", 1), 3: ("llama-server.exe", 4), 4: ("explorer.exe", None), 5: ("january.exe", 4), 8: ("python3.11.exe", 4),
                6: ("ollama app.exe", None), 7: ("ollama.exe", 6)}

        def __init__(self, pid):
            self.pid = pid

        def name(self):
            return self.tree[self.pid][0]

        def parent(self):
            up = self.tree[self.pid][1]
            return Proc(up) if up else None

        def create_time(self):
            return 1.0

        def memory_maps(self):
            return []
    monkeypatch.setattr(providers.psutil, "Process", Proc)
    providers._runtimes.clear()
    assert [providers._process_hint(i) for i in (1, 2, 3, 5, 7, 8)] == ["Ollama", None, "llama.cpp", None, "Ollama", providers.CUSTOM]


def test_fit_adapts_to_the_pc():
    assert library.fit(8, 24, 64) == "100% VRAM"
    assert library.fit(8, 8, 32) == "HYBRID RAM"
    assert library.fit(8, 0, 32) == library.fit(8, 0.5, 32) == "CPU RAM"
    assert library.fit(70, 8, 32) == "TOO LARGE"
    assert library.fit(0, 8, 32) == ""


def test_disk_scan(tmp_path, monkeypatch):
    for n in ("big-70B-Q4_K_M-00001-of-00002.gguf", "big-70B-Q4_K_M-00002-of-00002.gguf", "mmproj-x.gguf", "note.txt"):
        (tmp_path / n).write_bytes(b"x" * 1000)
    assert not list(library._walk("Test", tmp_path, set()))  # no GGUF header: a download that has just begun
    manifest = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "14b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "size": GB}]}))
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    assert [(m["name"], m["size_gb"]) for m in library._ollama_manifests()] == [("qwen3:14b", 1)]


def test_hugging_face_safetensors(tmp_path):
    snap = tmp_path / "models--org--Big-7B" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    for i in (1, 2):
        (snap / f"model-{i}.safetensors").write_bytes(b"x" * 1000)
    assert not list(library._walk("Hugging Face", tmp_path, set()))  # no headers and an empty config: see test_library for real ones


def test_merge():
    served = [model_entry("org/deep-32b", "LM Studio")]
    disk = [model_entry("Deep-32B-Q4_K_M", "LM Studio", 18 * GB), model_entry("other-7b", "Jan", 4 * GB)]
    out = library.merge(served, disk, {"LM Studio"})
    assert [(m["name"], m["size_gb"]) for m in out] == [("org/deep-32b", 18), ("other-7b", 4)]


# ------------------------------------------------------------ advisor

def advice(**over):
    fits = {**model_entry("good-14b", "Ollama", 9 * GB), "fit": "100% VRAM"}
    embed = {**model_entry("embed-30b", "Ollama", 12 * GB), "fit": "100% VRAM"}
    args = dict(providers=[Provider(URL, "ollama", "Ollama")], loaded=[], installed=[fits, embed], stats=[], last=None, hardware={},
                vram_gb=16, ram_gb=64, ram_pct=40, disk_free_gb=500)
    return {n["title"]: n["detail"] for n in advisor.advise(**{**args, **over})}


def test_advice_follows_the_facts():
    notes = advice()
    assert set(notes) == {"NO MODEL IN MEMORY", "BEST FIT FOR THIS PC", "WHAT THIS PC CAN RUN"}
    assert "good-14b" in notes["BEST FIT FOR THIS PC"]  # never an embedding model
    big = loaded_entry(model_entry("big-70b", "Ollama", 40 * GB), 0, 10 * GB)
    assert "good-14b" in advice(loaded=[big])["RAM OFFLOAD (75% CPU / 25% GPU)"]
    stats = [{"model": "m", "runs": 9, "avg_tps": 50}]
    assert "SLOWER THAN USUAL" in advice(stats=stats, last={"model": "m", "tok_per_s": 20})
    assert "SLOWER THAN USUAL" not in advice(stats=stats, last={"model": "m", "tok_per_s": 45})
    hw = {"ram_modules": 1, "ram_mts": 4800, "ram_rated_mts": 6000}
    assert {"SINGLE MEMORY MODULE", "RAM BELOW ITS RATED SPEED"} <= set(advice(hardware=hw))
    assert "NO LLM SERVER FOUND" in advice(providers=[], installed=[])


def test_params_and_inventory():
    assert [advisor.params_b({"params": p}) for p in ("30.5B", "137M", "8X7B", "", None)] == [30.5, 0.137, 56, 0, 0]
    hw = advisor.summarise({"cpu": [{"Name": " X ", "NumberOfCores": 8, "NumberOfLogicalProcessors": 16}] * 2, "npu": None,
                            "memory": [{"SMBIOSMemoryType": 34, "ConfiguredClockSpeed": 5600, "Speed": 6000}] * 2})
    assert (hw["cpu"], hw["cores"], hw["threads"], hw["ram_type"], hw["ram_mts"]) == ("X + X", 16, 32, "DDR5", 5600)
    assert advisor.summarise({})["cpu"] == ""


def test_model_paths_are_not_shown():
    names = {r"C:\Users\me\models\a-7b.gguf": "a-7b.gguf", "D:/m/a-7b.gguf": "a-7b.gguf", "/home/me/a-7b/": "a-7b", "./a.gguf": "a.gguf",
             "org/a-7b": "org/a-7b", "hf.co/org/a-7b:Q4_0": "hf.co/org/a-7b:Q4_0", "a:latest": "a:latest"}
    assert {k: library.shown_name(k) for k in names} == names


# ------------------------------------------------------------ measuring

def test_cached_prompt_is_not_a_reading_speed():
    g = server.Gen("m", "x")
    g.feed({"done": True, "prompt_eval_count": 200_000, "prompt_eval_duration": 1e6, "eval_count": 50, "eval_duration": 1e9}, 1)
    r = g.record(g.t0 + 2)
    assert r["prefill_tok_per_s"] == 0 and r["tok_per_s"] == 50
    g = server.Gen("m", "x")
    g.feed({"choices": [], "timings": {"cache_n": 900, "prompt_n": 100, "prompt_ms": 100, "predicted_n": 20, "predicted_ms": 500}}, 1)
    r = g.record(g.t0 + 2)
    assert (r["prompt_tokens"], r["prefill_tok_per_s"], r["tok_per_s"]) == (1000, 1000, 40)
    assert r["ttft_ms"] == 0  # not streamed: the time to first token is unknown, not the whole duration


# ------------------------------------------------------------ HTTP

@pytest.fixture
def web(monkeypatch):
    """The app with one Ollama and one vLLM behind it; polling is off."""
    seen = []

    def handler(req):
        seen.append(req)
        if req.url.path == "/v1/chat/completions":
            chunks = [{"choices": [{"delta": {"content": "hi"}}]}] * 3 + [{"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")
        if req.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "ok"}, "done": True, "eval_count": 5, "eval_duration": 1e8})
        return httpx.Response(200, json={"path": req.url.path})

    async def idle(*_):
        await asyncio.sleep(3600)
    monkeypatch.setattr(server, "telemetry_poller", idle)
    monkeypatch.setattr(server, "engine_poller", idle)
    monkeypatch.setattr(server, "hardware_reader", idle)
    monkeypatch.setattr(server, "disk_scanner", idle)
    state = server.TelemetryState()
    for port, kind, name in ((1, "ollama", "a:latest"), (2, "vllm", "b")):
        e = model_entry(name, kind)
        state.registry.online[str(port)] = Provider(f"http://127.0.0.1:{port}", kind, kind, [e], [loaded_entry(e)])
    monkeypatch.setattr(server, "state", state)
    with TestClient(server.app, base_url="http://127.0.0.1:11435") as c:
        c.portal.call(server.app.state.client.aclose)
        server.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        c.seen, c.state = seen, state
        yield c


def test_requests_go_to_the_server_that_has_the_model(web):
    for model, port in (("a", 1), ("b", 2)):
        assert web.post("/v1/chat/completions", json={"model": model, "stream": True}).text.endswith("[DONE]\n\n")
        assert web.seen[-1].url.port == port
        assert json.loads(web.seen[-1].content)["stream_options"] == {"include_usage": True}
    assert web.get("/api/tags").json() == {"path": "/api/tags"} and web.seen[-1].url.port == 1
    assert [m["id"] for m in web.get("/v1/models").json()["data"]] == ["a:latest", "b"]


def test_streaming_and_plain_replies_are_measured(web):
    web.post("/v1/chat/completions", json={"model": "b", "stream": True})
    web.post("/api/chat", json={"model": "a", "stream": False})
    assert (web.state.session_requests, web.state.session_tokens) == (2, 8)
    assert not web.state.active


def test_ask_answers_from_live_data(web):
    web.state.registry.online["1"].loaded[0]["context_length"] = 16384
    r = web.post("/api/monitor/ask", json={"question": "how is it going?", "live": "GPU 60C"})
    assert json.loads(web.seen[-1].content)["options"]["num_ctx"] == 16384
    assert r.json() == {"answer": "ok", "model": "a:latest"}
    system = json.loads(web.seen[-1].content)["messages"][0]["content"]
    assert "GPU 60C" in system and '"name": "ollama"' in system and '"kind": "vllm"' in system
    assert web.post("/api/monitor/ask", json={"question": " "}).status_code == 400
    assert web.post("/api/monitor/ask", json=[1]).status_code == 400


def test_the_proxy_changes_nothing_the_client_did_not_ask_for(web):
    text = web.post("/v1/chat/completions", json={"model": "b", "stream": True}).text
    assert '"choices": []' not in text and text.count("hi") == 3
    text = web.post("/v1/chat/completions", json={"model": "b", "stream": True, "stream_options": {"include_usage": True}}).text
    assert '"choices": []' in text

    def strict(req):
        return httpx.Response(422 if "stream_options" in json.loads(req.content) else 200, json={})
    server.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(strict))
    assert web.post("/v1/chat/completions", json={"model": "b", "stream": True}).status_code == 200


def test_responses_and_messages_apis_are_measured():
    g = server.Gen("m", "x")
    for o in ({"type": "message_start", "message": {"usage": {"input_tokens": 40}}}, {"type": "content_block_delta"}, {"type": "message_delta", "usage": {"output_tokens": 9}}):
        g.feed(o, 1)
    assert (g.prompt_tokens, g.completion_tokens, g.tokens) == (40, 9, 1)
    g = server.Gen("m", "x")
    for o in ({"type": "response.output_text.delta"}, {"type": "response.completed", "response": {"usage": {"input_tokens": 5, "output_tokens": 7}}}):
        g.feed(o, 1)
    assert (g.prompt_tokens, g.completion_tokens, g.tokens) == (5, 7, 1)
    for o in ({"choices": [{"delta": "x"}]}, {"choices": ["x"]}, {"usage": {"completion_tokens": "7", "prompt_tokens_details": "?"}}, {"message": 3}):
        server.feed_line(g, json.dumps(o).encode())
    assert g.record(g.t0 + 1)["completion_tokens"] == 7


def test_failures_leave_nothing_active(web):
    def down(req):
        raise httpx.ConnectError("refused")
    server.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(down))
    assert web.post("/api/chat", json={"model": "a"}).status_code == 502
    assert web.post("/api/monitor/benchmark").status_code == 502
    assert not web.state.active
    web.state.registry.online.clear()
    assert web.post("/api/chat", json={"model": "a"}).status_code == 503


@pytest.mark.parametrize("headers, ok", [
    ({}, True), ({"origin": "http://localhost:3000"}, True), ({"origin": "tauri://localhost"}, True),
    ({"origin": "https://evil.example"}, False), ({"origin": "null"}, False),
    ({"origin": "http://localhost.evil.example"}, False), ({"host": "evil.example:8790"}, False),
])
def test_web_pages_cannot_reach_the_backend(web, headers, ok):
    assert (web.get("/api/monitor/status", headers=headers).status_code == 200) == ok
    assert (web.post("/api/monitor/unload", headers=headers, json={"model": "a"}).status_code == 200) == ok
    if ok:
        with web.websocket_connect("ws://127.0.0.1:8790/ws", headers=headers) as ws:
            assert ws.receive_json()["type"] == "state"
    else:
        with pytest.raises(WebSocketDisconnect):
            with web.websocket_connect("ws://127.0.0.1:8790/ws", headers=headers):
                pass
