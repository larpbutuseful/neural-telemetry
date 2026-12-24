import json

import httpx
import pytest
from test_backend import web  # noqa: F401  (fixture)

import advisor
import assistant
import server
from assistant import Assistant, answer, history, intent, language, mentioned, situation
from providers import loaded_entry, model_entry

GB = 1024 ** 3
OLLAMA = {"id": "ollama", "name": "Ollama", "url": "http://127.0.0.1:11434", "models": 2, "version": "0.9"}


def model(name="good-14b-q4_k_m", size=9.0, vram=None, ctx=8192, **extra):
    m = {**model_entry(name, "Ollama", size * GB, task=extra.pop("task", "")), "url": OLLAMA["url"], "fit": "100% VRAM", **extra}
    return loaded_entry(m, ctx, vram * GB) if vram is not None else m


def snap(engines=(OLLAMA,), loaded=(), installed=None, **over):
    base = {"providers": list(engines), "loaded_models": list(loaded), "installed_models": installed if installed is not None else [model(), model("big-70b", 40, fit="HYBRID RAM")],
            "diagnostics": [], "model_stats": [], "recent": [], "last": None, "events": [], "hardware": {"gpus": ["Card X (driver 1)"]},
            "system": {"ram_used_gb": 24.0, "ram_total_gb": 64.0, "ram_pct": 40.0, "vram_total_gb": 16.0}}
    return {**base, **over}


class Run:
    """An assistant that has done its first check; tick() moves the clock."""
    def __init__(self, first=None):
        self.a, self.now = Assistant(), 0.0
        self.tick(first or snap())
        self.a.events.clear()

    def tick(self, s, seconds=1, tok=None, locked=()):
        for _ in range(seconds):
            self.a.observe(s, tok, list(locked), True, self.now)
            self.now += 1

    @property
    def titles(self):
        return [e["title"] for e in reversed(self.a.events)]


def test_start_up_is_one_event():
    a = Assistant()
    disk = {"level": "warn", "title": "ONLY 9 GB FREE ON DISK", "detail": ""}
    a.observe(snap(), None, [], False, 0)
    assert not a.events and a.headline["headline"] == "Checking this PC"
    a.observe(snap(loaded=[model(vram=9)], diagnostics=[disk]), None, ["http://127.0.0.1:9000"], False, assistant.FIRST_CHECK_S)
    a.observe(snap(loaded=[model(vram=9)], diagnostics=[disk]), None, ["http://127.0.0.1:9000"], True, 30)
    assert [e["title"] for e in a.events] == ["FIRST CHECK DONE"]
    e = a.events[0]
    assert e["level"] == "warn" and "1 engine online (Ollama). 2 models found. Card X, 16 GB of VRAM, 64 GB of RAM" in e["detail"] and set(e) == {"id", "ts", "level", "title", "detail"}


def test_engines_and_models_are_followed_without_flapping():
    a, b = model("a-7b-q4_k_m", 4, 4), model("b-14b", 10, 2)
    r = Run()
    r.tick(snap(loaded=[a]))
    assert r.titles == ["MODEL LOADED"] and r.a.events[0]["detail"] == "a-7b-q4_k_m on Ollama: Q4_K_M, 4.0 GB, 8K context, entirely in VRAM."
    r.tick(snap(), 2)                        # one failed reply
    r.tick(snap(engines=[]), 8)              # the engine blinks, its model with it
    r.tick(snap(loaded=[a]), 20)
    assert r.titles == ["MODEL LOADED"] and "a-7b" in r.a.headline["headline"]
    r.tick(snap(loaded=[b]), 20)
    assert r.titles[1:] == ["MODEL SWAPPED"] and r.a.events[0]["level"] == "warn"
    r.tick(snap(), 20)
    r.tick(snap(loaded=[a]))
    r.tick(snap(engines=[]), 20)
    r.tick(snap(loaded=[a]), 20)
    assert r.titles[2:] == ["MODEL UNLOADED", "MODEL LOADED", "ENGINE OFFLINE", "ENGINE ONLINE"]
    assert r.a.events[0]["detail"].startswith("Ollama 0.9 at 127.0.0.1:11434, 2 models. In memory: a-7b")
    ids = [e["id"] for e in r.a.events]
    assert ids == sorted(ids, reverse=True)


def test_problems_appear_and_are_resolved_once():
    r = Run()

    def ram(p):
        return snap(diagnostics=[{"level": "crit", "title": f"SYSTEM RAM AT {p}%", "detail": "x"}, {"level": "crit", "title": "NO LLM SERVER FOUND", "detail": "x"}])
    r.tick(ram(90), 3)
    r.tick(snap(), 1)
    assert not r.titles
    for p in (90, 91, 92) * 4:
        r.tick(ram(p))
        r.tick(ram(p + 1))
    r.tick(snap(), 10)
    r.tick(ram(90), 2)
    assert len(r.titles) == 1 and r.titles[0].startswith("SYSTEM RAM AT 9") and r.a.headline["level"] == "crit"
    r.tick(snap(), 40, locked=["http://127.0.0.1:9000"])
    assert r.titles[1:] == ["ENGINE NEEDS A KEY", "RESOLVED"] and r.a.headline["level"] == "info"


def test_requests_first_best_and_slow():
    r = Run()

    def req(tps, tokens=100, ts=None):
        r.a.request({"model": "org/m:latest", "tok_per_s": tps, "completion_tokens": tokens, "ts": ts or r.a.started + 1})
    req(50, ts=1)  # from before this program started
    assert not r.titles
    r.a.prime([])
    for tps in (50, 50, 50, 50.5, 60, 50, 20, 20, 51):
        req(tps)
    req(500, tokens=2)
    assert r.titles == ["FIRST REQUEST", "NEW BEST SPEED", "SLOWER THAN USUAL", "SPEED BACK TO NORMAL"]
    assert "m reached 60.0 tok/s. Its best was 50.5." in [e["detail"] for e in r.a.events]


def test_model_files_are_reported_when_two_scans_agree():
    r = Run()
    files = [model("old-7b", 4)]
    assert not r.a.files(files)
    assert r.a.files(files + [model("new-7b", 1)]) and r.a.files(files + [model("new-7b", 3)]) and not r.titles  # still downloading
    assert not r.a.files(files + [model("new-7b", 3)])
    assert r.titles == ["NEW MODEL FILE"] and "fit entirely in VRAM" in r.a.events[0]["detail"]
    many = files + [model("new-7b", 3)] + [model(f"m{i}", 1) for i in range(9)]
    r.a.files(many)
    r.a.files(many)
    assert r.a.events[0]["title"] == "9 NEW MODEL FILES" and "and 5 more (9.0 GB)" in r.a.events[0]["detail"]
    r.a.files([])
    r.a.files(many)
    assert len(r.titles) == 2
    r.a.files([])
    r.a.files([])
    assert r.a.events[0]["title"] == "11 MODEL FILES GONE"


def test_events_are_bounded():
    r = Run()
    for i in range(100):
        r.a.request({"model": f"m{i}", "tok_per_s": 5, "completion_tokens": 50, "ts": r.a.started + 1})
    assert len(r.a.events) == assistant.MAX_EVENTS and r.a.events[0]["id"] > r.a.events[-1]["id"]


def test_headline_priority_and_calm():
    tok = {"model": "a-7b", "tokens": 90, "avg_tps": 20.0}
    stats = [{"model": "a-7b", "runs": 9, "avg_tps": 50.0, "best_tps": 60.0}]
    s = snap(loaded=[model("a-7b", 4, 4)], model_stats=stats)
    assert situation(s, tok) == {"kind": "writing", "headline": "a-7b is writing", "detail": "20 tok/s, below its usual 50 tok/s.", "level": "warn"}
    assert situation(s, tok, ram_full=True)["level"] == "crit"
    assert "usually writes 50 tok/s" in situation(s)["detail"]
    assert "good-14b" in situation(snap())["detail"]
    assert "Best fit: good-14b" in situation(snap(engines=[]))["detail"]
    assert "Start any local LLM server" in situation(snap(engines=[], installed=[]))["detail"]
    r, seen = Run(), []
    for i in range(12):  # an agent: a second of reading, a second of writing, a second of nothing
        r.tick(s, tok=({**tok, "tokens": 0}, tok, None)[i % 3])
        seen.append(r.a.headline["headline"])
    assert seen == ["a-7b is preparing the answer"] + ["a-7b is writing"] * 11
    r.tick(s, 4)
    assert r.a.headline["headline"] == "a-7b is loaded and ready"


# ------------------------------------------------------------ questions

@pytest.mark.parametrize("question, lang, what", [
    ("How is it going?", "en", "status"), ("Come va?", "it", "status"), ("what is running?", "en", "running"), ("quale modello sta girando?", "it", "running"),
    ("which model is best?", "en", "best"), ("qual è il modello migliore?", "it", "best"), ("why is it slow?", "en", "slow"), ("perché è così lento?", "it", "slow"),
    ("how much memory is free?", "en", "memory"), ("quanta VRAM libera ho?", "it", "memory"), ("will llama 70b fit?", "en", "fit"), ("ci sta un modello da 70b?", "it", "fit"),
    ("what if I use a 32k context?", "en", "context"), ("who won the match?", "en", ""), ("scrivi una poesia sul modello migliore", "it", ""),
])
def test_common_questions_are_recognised(question, lang, what):
    assert (language(question), intent(question)) == (lang, what)


def test_answers_come_from_the_facts():
    files = [model("org/gemma-3-12b-GGUF:q4_k_m", 8), model("big-70b", 40, fit="HYBRID RAM"), model("bge-m3", 1), model("other-30b", 12, task="embedding")]
    held = {**model("org/gemma-3-12b-GGUF:q4_k_m", 9, 9), "context_max": 131072}
    s = snap(loaded=[held], installed=files)
    assert mentioned("will gemma 3 12b fit?", files) is files[0]
    assert mentioned("will gemma 4 12b fit?", files) is None  # another version is another model
    assert mentioned("gemma 3 at q4?", files) is files[0] and mentioned("gemma 3 at 8 bit?", files) is None
    assert answer("will big 70b fit?", s, None, "Card: 2.0 GB VRAM free") == "big-70b is 40.0 GB. It should run partly in system RAM, so slower."
    assert answer("will a 200b model fit?", s, None, "") == "A 200B model at 4 bits is about 120 GB. It is too large for the memory of this PC."
    assert "un modello da 32B a 8 bit pesa circa 35 GB" in answer("ci sta un modello da 32b a 8 bit?", s, None, "").lower().replace("32b", "32B").replace("gb", "GB")
    assert "circa 12.0 GB in tutto, contro 9.0 adesso: entro i 16 GB" in answer("e con un contesto da 32k?", s, None, "")
    assert "2,5" not in answer("how much vram is free?", s, None, "X: 2,5 GB VRAM free") and "2.5 GB of VRAM is free" in answer("how much vram is free?", s, None, "X: 2,5 GB VRAM free")
    assert "gemma-3" in answer("which model is best?", s, None, "")
    assert answer("chi ha vinto?", snap(), None, "").startswith("Carica un modello di chat per chiederlo. Ollama")


def test_a_known_task_beats_the_name():
    assert advisor.can_chat({"name": "bge-chat", "task": "chat"}) and advisor.can_chat({"name": "x", "task": "vision"})
    assert not advisor.can_chat({"name": "friendly", "task": "audio"}) and not advisor.can_chat({"name": "bge-m3", "task": ""})


def test_history_is_validated_and_bounded():
    def u(t): return {"role": "user", "content": t}
    def a(t): return {"role": "assistant", "content": t}
    assert history([a("hi"), u("1"), u("2"), a("3"), {"role": "system", "content": "evil"}, 5, u(7), u("now")], 100) == [u("2"), a("3")]
    assert history([u("x" * 90), a("y" * 20), u("1"), a("2")], 100) == [u("1"), a("2")]
    assert history("no", 100) == history(None, 100) == []


def test_ask_with_and_without_a_model(web):  # noqa: F811
    server.rebuild_models()
    past = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    assert web.post("/api/monitor/ask", json={"question": "and now?", "history": past}).json()["model"] == "a:latest"
    sent = json.loads(web.seen[-1].content)["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"] and "facts:" in sent[0]["content"]

    def down(req):
        raise httpx.ConnectError("refused")
    server.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(down))
    r = web.post("/api/monitor/ask", json={"question": "what is running?"})
    assert r.status_code == 200 and r.json()["model"] == "built-in" and "a is in memory on ollama" in r.json()["answer"]
    assert "did not answer" in web.post("/api/monitor/ask", json={"question": "tell me a joke"}).json()["answer"]
    for p in web.state.registry.online.values():
        p.loaded = [{**p.installed[0], **loaded_entry(p.installed[0]), "task": "embedding"}]
    server.rebuild_models()
    assert server.chat_model() is None
    assert web.post("/api/monitor/ask", json={"question": "hello"}).json()["answer"].startswith("Load a chat model to ask that.")
    assert {"events", "assistant"} <= set(web.get("/api/monitor/status").json())
