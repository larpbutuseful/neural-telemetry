"""The assistant: notices what changes, says the most useful thing right now, and answers common questions without a model.
Everything it says is read from the state or computed from it."""
import re
import time
from collections import Counter, deque
from typing import Any, Callable, Deque, Dict, Hashable, List, Optional, Tuple

import advisor
import library

Model = Dict[str, Any]
MAX_EVENTS = 60
FIRST_CHECK_S = 20.0  # do not wait longer than this for a slow disk or a slow hardware inventory
HOLD_S = 3.0          # agents send many short requests: "writing" stays on between them
MIN_TOKENS = 20       # the speed of a shorter reply says little
# These notes have events of their own.
OWN_EVENTS = ("NO LLM SERVER", "SERVER NEEDS", "RAM OFFLOAD", "SLOWER THAN USUAL")
RANK = {"memory": 0, "writing": 1, "reading": 2}  # lower comes first; the others follow the state as it is
GB_PER_B = {2: 0.4, 3: 0.5, 4: advisor.Q4_GB_PER_B, 5: 0.72, 6: 0.85, 8: 1.1, 16: 2.0}  # typical size per billion parameters


# ------------------------------------------------------------ words

def _say(lang: str) -> Callable[[str, str], str]:
    return (lambda en, it: it) if lang == "it" else (lambda en, it: en)


def _n(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def short(name: Any) -> str:
    """The part of a model name people use: no publisher, no default tag."""
    text = " ".join(library.shown_name(name).split()).rstrip("/").split("/")[-1].removesuffix(":latest").removesuffix(".gguf") or "?"
    return text if len(text) <= 48 else text[:47] + "…"


def _ctx(n: float) -> str:
    return f"{n / 1024:.0f}K" if n >= 1024 else f"{n:.0f}"


def _tps(v: float) -> str:
    return f"{v:.0f} tok/s" if v >= 10 else f"{v:.1f} tok/s"


def _address(url: str) -> str:
    return url.split("//")[-1]


def _place(m: Model) -> str:
    return re.sub(r" \((file|offline)\)$", "", m["provider"])


def where(m: Model, lang: str = "en") -> str:
    say = _say(lang)
    if m.get("remote"):
        return say("on another PC", "su un altro PC")
    if not m.get("split_known"):
        return say("memory split not reported", "divisione della memoria non dichiarata")
    if m["cpu_pct"] <= 5:
        return say("entirely in VRAM", "tutto in VRAM")
    if m["gpu_pct"] < 1:
        return say("entirely in system RAM", "tutto nella RAM di sistema")
    return say(f"{m['gpu_pct']:.0f}% in VRAM, {m['cpu_pct']:.0f}% in system RAM", f"{m['gpu_pct']:.0f}% in VRAM, {m['cpu_pct']:.0f}% nella RAM di sistema")


def traits(m: Model, lang: str = "en") -> str:
    ctx = m.get("context_length") or 0
    parts = [m["quant"], f"{m['size_gb']:.1f} GB" if m["size_gb"] else "", _say(lang)(f"{_ctx(ctx)} context", f"contesto {_ctx(ctx)}") if ctx else "",
             where(m, lang) if "split_known" in m else ""]
    return ", ".join(p for p in parts if p)


def _usual(stats: List[Dict[str, Any]], model: str) -> float:
    return next((s["avg_tps"] for s in stats if s["model"] == model and s["runs"] >= 3), 0.0)


# ------------------------------------------------------------ other PCs

def _vram(m: Dict[str, Any]) -> Tuple[Optional[float], float]:
    """(free or None when not known, total) GB on the graphics cards; integrated GPUs hold no model."""
    cards = [g for g in m["gpus"] if g["vram_total_gb"] >= 2]
    return (sum(g["vram_total_gb"] - g["vram_used_gb"] for g in cards) if cards and m["online"] else None), sum(g["vram_total_gb"] for g in cards)


def others(snap: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The other PCs that are on and share their figures."""
    return [m for m in snap.get("machines") or [] if m["source"] == "app" and m["online"] and not m["self"]]


def about_pc(m: Dict[str, Any], lang: str = "en") -> str:
    say, (free, total) = _say(lang), _vram(m)
    if not m["online"]:
        return say("offline", "non raggiungibile")
    load = max((g["load"] for g in m["gpus"]), default=-1)
    parts = [", ".join(f"{n}x {name}" if n > 1 else name for name, n in Counter(g["name"] for g in m["gpus"] if g["name"]).items()),
             "" if free is None else say(f"{free:.1f} of {total:.0f} GB of VRAM free", f"{free:.1f} di {total:.0f} GB di VRAM liberi"),
             say(f"GPU at {load:.0f}%", f"GPU al {load:.0f}%") if load >= 0 else "",
             ", ".join(m["engines"][:3]) if m["source"] != "app" else "",
             say("in memory: ", "in memoria: ") + ", ".join(short(x) for x in m["models"][:2]) if m["models"] else "",
             say(f"writing at {_tps(m['tps'])}", f"scrive a {_tps(m['tps'])}") if m["tps"] > 0 else ""]
    return ", ".join(p for p in parts if p) or say("shares no figures", "non condivide dati")


def _pcs(snap: Dict[str, Any], lang: str) -> str:
    """Compares the PCs by what they report: their real speed is known only while they write."""
    say, rows = _say(lang), snap.get("machines") or []
    if len(rows) < 2:
        text = say("I only see this PC.", "Vedo solo questo PC.")
        return text if (snap.get("network") or {}).get("enabled") else text + say(" Turn on MY NETWORK in SETTINGS on each PC, with the same code, to see the others.",
                                                                                 " Attiva MY NETWORK in SETTINGS su ogni PC, con lo stesso codice, per vedere gli altri.")
    text = " ".join(f"{m['name']}{say(' (this PC)', ' (questo PC)') if m['self'] else ''}: {about_pc(m, lang)}." for m in rows[:6])
    known = [(free, m["name"]) for m in rows if (free := _vram(m)[0]) is not None]
    busy = [m for m in rows if m["tps"] > 0]
    if len(known) > 1:
        text += say(" Most VRAM free: ", " Più VRAM libera: ") + max(known)[1] + "."
    if len(busy) > 1:
        text += say(" Fastest right now: ", " Il più veloce adesso: ") + max(busy, key=lambda m: m["tps"])["name"] + "."
    return text


# ------------------------------------------------------------ the situation

def situation(snap: Dict[str, Any], tok: Optional[Dict[str, Any]] = None, lang: str = "en", ram_full: bool = False) -> Dict[str, str]:
    """The single most useful sentence, by priority. "kind" says which case it is."""
    say, system = _say(lang), snap["system"]
    engines, loaded, installed = snap["providers"], snap["loaded_models"], snap["installed_models"]

    def out(kind: str, level: str, headline: str, detail: str) -> Dict[str, str]:
        return {"kind": kind, "headline": headline, "detail": detail, "level": level}

    if ram_full:
        free = system["ram_total_gb"] - system["ram_used_gb"]
        return out("memory", "crit", say("System RAM is almost full", "La RAM di sistema è quasi piena"),
                   say(f"{system['ram_pct']:.0f}% in use, {free:.1f} GB free. Models in RAM can slow down heavily.",
                       f"{system['ram_pct']:.0f}% in uso, {free:.1f} GB liberi. I modelli in RAM possono rallentare molto."))
    if tok:
        name, speed, usual = short(tok["model"]), tok["avg_tps"], _usual(snap["model_stats"], tok["model"])
        if not tok["tokens"] or not speed:
            return out("reading", "info", say(f"{name} is preparing the answer", f"{name} sta preparando la risposta"),
                       say("No text received yet.", "Non è ancora arrivato testo."))
        detail, level = _tps(speed), "ok"
        if usual:
            ratio = speed / usual
            detail += ", " + (say("faster than its usual", "più veloce del solito:") if ratio > 1.15 else say("close to its usual", "vicino al solito:")
                              if ratio > 0.85 else say("below its usual", "sotto il solito:")) + f" {_tps(usual)}"
            level = "warn" if ratio < advisor.SLOW and tok["tokens"] >= MIN_TOKENS else "ok"
        return out("writing", level, say(f"{name} is writing", f"{name} sta scrivendo"), detail + ".")
    if loaded:
        m, more = loaded[0], len(loaded) - 1
        name, cpu = short(m["name"]), m["cpu_pct"] if m.get("split_known") and not m.get("remote") else 0
        head = (say(f"{name} is loaded, {cpu:.0f}% of it in system RAM", f"{name} è caricato, per il {cpu:.0f}% nella RAM di sistema") if cpu > 5
                else say(f"{name} is loaded and ready", f"{name} è caricato e pronto"))
        if more:
            head += say(f", with {_n(more, 'other', 'others')}", f", con {_n(more, 'altro', 'altri')}")
        usual, about = _usual(snap["model_stats"], m["name"]), traits(m, lang)
        detail = say("On ", "Su ") + _place(m) + (f": {about}." if about else ".")
        if usual:
            detail += say(f" It usually writes {_tps(usual)}.", f" Di solito scrive a {_tps(usual)}.")
        alt = advisor.best_model(installed, below_gb=m["size_gb"]) if cpu > 5 else None
        if alt:
            detail += say(f" {short(alt['name'])} should fit entirely in VRAM.", f" {short(alt['name'])} dovrebbe entrare tutto in VRAM.")
        roomy = next((x for x in others(snap) if (_vram(x)[0] or 0) >= m["size_gb"] + library.OVERHEAD_GB), None) if cpu > 50 and m["size_gb"] else None
        if roomy:
            detail += say(f" {roomy['name']} has {_vram(roomy)[0]:.0f} GB of VRAM free: it should fit there.", f" {roomy['name']} ha {_vram(roomy)[0]:.0f} GB di VRAM liberi: lì dovrebbe entrare.")
        return out("loaded", "warn" if cpu > 50 else "info" if cpu > 5 else "ok", head, detail)
    ready = next((x for x in others(snap) if x["models"]), None)
    elsewhere = say(f" {ready['name']} has {short(ready['models'][0])} in memory.", f" {ready['name']} ha {short(ready['models'][0])} in memoria.") if ready else ""
    if engines:
        who = engines[0]["name"] if len(engines) == 1 else say(f"{len(engines)} engines", f"{len(engines)} motori")
        if all(e["id"] == "openai" for e in engines):
            return out("idle", "info", say(f"{who} online", f"{who} online"),
                       say("No engine says which model is in memory. Send a request through the proxy to measure it.",
                           "Nessun motore dice quale modello è in memoria. Invia una richiesta tramite il proxy per misurarlo."))
        return out("idle", "info", say(f"{who} ready, no model in memory", f"{who}: pronto, nessun modello in memoria" if len(engines) == 1 else f"{who} pronti, nessun modello in memoria"),
                   (_suggest([m for m in installed if m.get("url")], lang) or say("Load a model or send a prompt.", "Carica un modello o invia una richiesta.")) + elsewhere)
    locked = next((d for d in snap["diagnostics"] if d["title"].startswith("SERVER NEEDS")), None)
    if locked:
        url = locked["detail"].split()[0]
        return out("none", "warn", say("An engine needs its API key", "Un motore chiede la sua chiave API"),
                   say(f"{_address(url)} is running but refuses requests without a key.", f"{_address(url)} è attivo ma rifiuta le richieste senza chiave."))
    detail = say("Start any local LLM server: it is detected by itself.", "Avvia un qualsiasi server LLM locale: viene rilevato da solo.")
    best = advisor.best_model(installed)
    if installed:
        detail += say(f" {_n(len(installed), 'model is', 'models are')} on this PC.", f" Su questo PC {_n(len(installed), 'modello', 'modelli')}.")
    if best:
        detail += say(f" Best fit: {short(best['name'])} ({best['size_gb']:.1f} GB, {_place(best)}).", f" Il più adatto: {short(best['name'])} ({best['size_gb']:.1f} GB, {_place(best)}).")
    return out("none", "warn", say("No AI engine is running", "Nessun motore AI in esecuzione"), detail + elsewhere)


def _suggest(models: List[Model], lang: str) -> str:
    """Which model to load, or "" when nothing sensible can be said."""
    say, best = _say(lang), advisor.best_model(models)
    if best:
        return say(f"{short(best['name'])} is the largest installed model that should fit entirely in VRAM ({best['size_gb']:.1f} GB).",
                   f"{short(best['name'])} è il modello installato più grande che dovrebbe entrare tutto in VRAM ({best['size_gb']:.1f} GB).")
    small = min((m for m in models if m.get("fit") in ("HYBRID RAM", "CPU RAM") and advisor.can_chat(m)), key=lambda m: m["size_gb"], default=None)
    if small:
        return say(f"No installed model should fit entirely in VRAM. {short(small['name'])} is the smallest ({small['size_gb']:.1f} GB), so the most responsive choice.",
                   f"Nessun modello installato dovrebbe entrare tutto in VRAM. {short(small['name'])} è il più piccolo ({small['size_gb']:.1f} GB), quindi il più reattivo.")
    return ""


# ------------------------------------------------------------ events

class Watch:
    """Follows a set of things and reports a change only once it has lasted: a server that blinks is not news."""

    def __init__(self, on_s: float, off_s: float) -> None:
        self.on_s, self.off_s = on_s, off_s
        self.known: Dict[Hashable, Any] = {}
        self._since: Dict[Hashable, float] = {}

    def update(self, items: Dict[Hashable, Any], now: float) -> Tuple[Dict[Hashable, Any], Dict[Hashable, Any]]:
        """(new, gone)"""
        self._since = {k: self._since.get(k, now) for k in items.keys() ^ self.known.keys()}
        gone = {k: self.known.pop(k) for k in list(self.known) if k not in items and now - self._since[k] >= self.off_s}
        new = {k: v for k, v in items.items() if k not in self.known and now - self._since[k] >= self.on_s}
        self.known.update({k: v for k, v in items.items() if k in self.known or k in new})
        return new, gone


class Assistant:
    def __init__(self) -> None:
        self.events: Deque[Dict[str, Any]] = deque(maxlen=MAX_EVENTS)  # newest first
        self.headline = {"headline": "Checking this PC", "detail": "Looking for engines, models and hardware.", "level": "info"}
        self.ready = False  # nothing is news until the first check is done
        self.started = time.time()
        self._first: Optional[float] = None
        self._id = 0
        self._engines, self._models = Watch(0, 12), Watch(0, 4)
        self._problems, self._locked, self._pcs = Watch(5, 30), Watch(0, 30), Watch(1, 10)
        self._kind, self._kept = "", 0.0
        self._system: Dict[str, Any] = {}
        self._files: Optional[Dict[str, Model]] = None
        self._scan: Dict[str, Model] = {}
        self._speeds: Dict[str, Tuple[int, float, float]] = {}  # model: (runs, average, best)
        self._slow: set = set()

    def _emit(self, level: str, title: str, detail: str) -> None:
        if self.ready:
            self._id += 1
            self.events.appendleft({"id": self._id, "ts": round(time.time(), 1), "level": level, "title": title, "detail": detail[:300]})

    def observe(self, snap: Dict[str, Any], tok: Optional[Dict[str, Any]], locked: List[str], checked: bool, now: float) -> None:
        """Called about once a second. checked: the disk and the hardware have been read."""
        self._first = now if self._first is None else self._first
        self._system = snap["system"]
        self._follow_engines(snap, now)
        self._follow_pcs(snap, now)
        problems = {re.sub(r"\d+", "#", d["title"]): d for d in snap["diagnostics"] if d["level"] in ("warn", "crit") and not d["title"].startswith(OWN_EVENTS)}
        if not self.ready and (checked or now - self._first >= FIRST_CHECK_S):
            self.ready = True
            self._problems.known.update(problems)
            self._first_check(snap, [*problems.values()], locked)
            self._locked.known.update(dict.fromkeys(locked))
        new, gone = self._problems.update(problems, now)
        for d in new.values():
            self._emit(d["level"], d["title"], d["detail"])
        for d in gone.values():
            self._emit("ok", "RESOLVED", f"\"{d['title']}\" no longer applies.")
        if self.ready:
            for url in self._locked.update(dict.fromkeys(locked), now)[0]:
                self._emit("warn", "ENGINE NEEDS A KEY", f"{_address(str(url))} refuses requests without an API key. Add it in SETTINGS, MY SERVERS AND FOLDERS.")
            self._update_headline(snap, tok, now)

    def _follow_engines(self, snap: Dict[str, Any], now: float) -> None:
        engines = {(e["url"], e["name"]): e for e in snap["providers"]}
        new, gone = self._engines.update(engines, now)
        for key, e in gone.items():
            held = [k for k in self._models.known if k[0] == key[0]]
            names = ", ".join(short(k[1]) for k in held[:3])
            for k in held:
                del self._models.known[k]
            self._emit("warn", "ENGINE OFFLINE", f"{e['name']} at {_address(e['url'])} stopped answering." + (f" It had {names} in memory." if names else ""))
        loaded = {(m.get("url", ""), m["name"]): m for m in snap["loaded_models"]}
        for key, e in new.items():
            mine = {k: m for k, m in loaded.items() if k[0] == key[0]}
            self._models.known.update(mine)
            version = str(e.get("version") or "")
            self._emit("ok", "ENGINE ONLINE", f"{e['name']}{f' {version}' if version else ''} at {_address(e['url'])}, {_n(e['models'], 'model', 'models')}."
                       + "".join(f" In memory: {short(m['name'])} ({traits(m)})." for m in list(mine.values())[:2]))
        # an engine that is blinking has not unloaded its models
        here = {k[0] for k in engines}
        new, gone = self._models.update({**{k: m for k, m in self._models.known.items() if k[0] not in here}, **loaded}, now)
        for key, m in new.items():
            level = "warn" if m["split_known"] and m["cpu_pct"] > 50 else "ok"
            old = next((k for k in self._models.known if k[0] == key[0] and k not in loaded), None)
            if old:
                del self._models.known[old]
                self._emit(level, "MODEL SWAPPED", f"{short(old[1])} left memory, {short(m['name'])} is now on {m['provider']}: {traits(m)}.")
            else:
                self._emit(level, "MODEL LOADED", f"{short(m['name'])} on {m['provider']}: {traits(m)}.")
        for m in gone.values():
            self._emit("info", "MODEL UNLOADED", f"{short(m['name'])} left the memory of {m['provider']}." + (f" It used {m['vram_gb']:.1f} GB of VRAM." if m["vram_gb"] else ""))

    def _follow_pcs(self, snap: Dict[str, Any], now: float) -> None:
        if not (snap.get("network") or {}).get("enabled"):
            self._pcs = Watch(1, 10)  # the user turned it off: nobody left
            return
        new, gone = self._pcs.update({m["id"]: m for m in others(snap)}, now)
        for m in new.values():
            self._emit("ok", "PC JOINED", f"{m['name']} is on your network: {about_pc(m)}.")
        for m in gone.values():
            self._emit("info", "PC LEFT", f"{m['name']} is no longer on your network." + (f" It had {short(m['models'][0])} in memory." if m["models"] else ""))

    def _first_check(self, snap: Dict[str, Any], problems: List[Dict[str, str]], locked: List[str]) -> None:
        engines, hw, system = snap["providers"], snap["hardware"], snap["system"]
        names = ", ".join(e["name"] for e in engines[:4])
        parts = [f"{_n(len(engines), 'engine', 'engines')} online ({names})" if engines else "No engine online", _n(len(snap["installed_models"]), "model", "models") + " found"]
        gpus = [g.split(" (driver")[0] for g in hw.get("gpus") or []]
        parts += [", ".join([*gpus[:2], *([f"{system['vram_total_gb']:.0f} GB of VRAM"] if system["vram_total_gb"] else []), f"{system['ram_total_gb']:.0f} GB of RAM"])]
        warnings = [d["title"] for d in problems] + ["ENGINE NEEDS A KEY"] * bool(locked)
        if warnings:
            parts.append("Needs attention: " + ", ".join(warnings))
        self._emit("warn" if warnings else "ok", "FIRST CHECK DONE", ". ".join(parts) + ".")

    def _update_headline(self, snap: Dict[str, Any], tok: Optional[Dict[str, Any]], now: float) -> None:
        held = [m for k, m in self._models.known.items() if k not in {(m.get("url", ""), m["name"]) for m in snap["loaded_models"]}]
        steady = {**snap, "providers": list(self._engines.known.values()), "loaded_models": snap["loaded_models"] + held}
        s = situation(steady, tok, ram_full=any(str(k).startswith("SYSTEM RAM") for k in self._problems.known))
        kind = s.pop("kind")
        if self._kind in ("writing", "reading") and RANK.get(kind, 9) > RANK[self._kind] and now - self._kept < HOLD_S:
            return
        self.headline, self._kind, self._kept = s, kind, now

    def files(self, disk: List[Model]) -> bool:
        """Compares two disk scans. True: something is still changing (a download), so look again soon."""
        cur: Dict[str, Model] = {}
        for m in disk:
            k = m["name"].lower()
            if k not in cur or m["size_gb"] > cur[k]["size_gb"]:
                cur[k] = m
        last, self._scan = self._scan, cur
        if self._files is None:
            self._files = dict(cur)
            return False
        # only what two scans agree on: a file being downloaded grows, a network folder can vanish for a moment
        known = self._files
        new = [k for k in cur if k not in known and k in last and last[k]["size_gb"] == cur[k]["size_gb"]]
        gone = [k for k in known if k not in cur and k not in last]
        if new:
            rows = [cur[k] for k in new]
            fit = library.fit(rows[0]["size_gb"], self._system.get("vram_total_gb", 0), self._system.get("ram_total_gb", 0))
            self._emit("info", "NEW MODEL FILE" if len(rows) == 1 else f"{len(rows)} NEW MODEL FILES",
                       f"{short(rows[0]['name'])} in {rows[0]['provider']}: {traits(rows[0])}. {_verdict(fit)}" if len(rows) == 1 else _many(rows))
        if gone:
            rows = [known[k] for k in gone]
            self._emit("info", "MODEL FILE GONE" if len(rows) == 1 else f"{len(rows)} MODEL FILES GONE", _many(rows) + " No longer found in the model folders.")
        for k in new:
            known[k] = cur[k]
        for k in gone:
            del known[k]
        return cur.keys() != known.keys()

    def prime(self, stats: List[Dict[str, Any]]) -> None:
        self._speeds = {s["model"]: (s["runs"], s["avg_tps"], s["best_tps"]) for s in stats}

    def request(self, rec: Dict[str, Any]) -> None:
        """One finished request, measured."""
        name, tps = rec["model"], rec["tok_per_s"]
        if tps <= 0 or name == "-":
            return
        runs, avg, best = self._speeds.get(name, (0, 0.0, 0.0))
        fair = rec["completion_tokens"] >= MIN_TOKENS
        self._speeds[name] = (runs + 1, (avg * runs + tps) / (runs + 1), max(best, tps) if fair else best)
        if rec["ts"] < self.started:  # an engine also reports what it did before this program started
            return
        if runs == 0:
            self._emit("info", "FIRST REQUEST", f"First measured request to {short(name)}: {_tps(tps)}.")
        elif fair and runs >= 3 and tps > best * 1.02:
            self._emit("ok", "NEW BEST SPEED", f"{short(name)} reached {tps:.1f} tok/s. Its best was {best:.1f}.")
        if fair and runs >= 5:
            if tps < avg * advisor.SLOW and name not in self._slow:
                self._slow.add(name)
                self._emit("warn", "SLOWER THAN USUAL", f"{short(name)} wrote {_tps(tps)} against an average of {_tps(avg)}.")
            elif tps >= avg * 0.85 and name in self._slow:
                self._slow.discard(name)
                self._emit("ok", "SPEED BACK TO NORMAL", f"{short(name)} wrote {_tps(tps)}; its average is {_tps(avg)}.")


def _many(rows: List[Model]) -> str:
    more = len(rows) - 4
    return ", ".join(short(m["name"]) for m in rows[:4]) + (f" and {more} more" if more > 0 else "") + f" ({sum(m['size_gb'] for m in rows):.1f} GB)."


def _verdict(fit: str, lang: str = "en") -> str:
    return _say(lang)(*{
        "100% VRAM": ("It should fit entirely in VRAM.", "Dovrebbe entrare tutto in VRAM."),
        "HYBRID RAM": ("It should run partly in system RAM, so slower.", "Dovrebbe girare in parte nella RAM di sistema, quindi più lento."),
        "CPU RAM": ("It should run from system RAM on the CPU.", "Dovrebbe girare nella RAM di sistema, sulla CPU."),
        "TOO LARGE": ("It is too large for the memory of this PC.", "È troppo grande per la memoria di questo PC."),
    }.get(fit, ("Its size is not known.", "La sua dimensione non è nota.")))


# ------------------------------------------------------------ answers without a model

ITALIAN = re.compile(r"\b(che|chi|cosa|qual[ei]?|quant[oaie]|perch[eé]|come|modell[oi]|memoria|lent[oaie]|stato|entra|entrano|il|lo|gli|una?|di|del|della|nella|con|sono|sta|stai|"
                     r"va|gira|girare|libera|posso|caricat[oi]|esecuzione|migliore|veloce|più|piu|contesto|mio|questo|funziona|tutto|bene|adesso|ora|ci|non|ho|problem[ai]|e|è)\b", re.I)
ENGLISH = re.compile(r"\b(the|is|are|what|which|why|how|much|will|would|does|do|can|could|my|this|it|model|models|memory|running|free|best|fits?|and|with|of|to|i|so|slow|status|if|a)\b", re.I)
SIZE = re.compile(r"\b((?:\d+x)?\d+(?:\.\d+)?)\s?(?:b\b|billion|miliardi)", re.I)
CONTEXT = re.compile(r"\b(\d+)\s?k\b", re.I)
NOT_FOR_US = re.compile(r"^\W*(write|translate|summari[sz]e|scrivi|scrivimi|traduci|riassumi)\b", re.I)
# The first match wins. The model of this PC answers everything else.
INTENTS = [(k, re.compile(p, re.I)) for k, p in (
    ("pcs", r"\b(which|other|another|all( my)?|my other) (pcs?|computers?|machines?)\b|\bmy (pcs|computers|machines)\b|\b(my|the) network\b|"
            r"\b(quale|quali|altr[oaie]|un altro|miei|tutti i|tutte le) (pc|computer|macchin[ae])\b|\b(mia|nella|in|sulla) rete\b(?! neural)"),
    ("context", r"\bcontext|\bcontesto"),
    ("fit", r"\bfits?\b|\bcan (i|it|this pc|my pc|we) (run|load|use|handle)|\bhandle\b|\bentr(a|ano|erebbe)\b|\bci st(a|anno|arebbe)\b|\bposso (usare|eseguire|caricare|far girare)|"
            r"\bregge\b|\briesc[oe] a (usare|eseguire|caricare|far)|\bgirerebbe\b"),
    ("slow", r"\bslow|\bsluggish|\blent[oaie]\b|\brallent"),
    ("memory", r"\b(how much|free|left|available|out of|quant[aoe]|liber[aoi]|disponibil\w*|esaurit\w*)\b.*(memor|\bv?ram\b)|(memor|\bv?ram\b).*\b(free|left|available|full|liber[aoi]|disponibil\w*|pien[ao])\b|"
               r"^\W*(memory|memoria|v?ram)\W*$"),
    ("best", r"\b(best|fastest|recommend\w*|should i (use|load|run)|miglior\w*|consigli\w*|più adatto|più veloce|piu veloce|dovrei (usare|caricare))\b"),
    ("running", r"\b(running|loaded|in memory|in memoria|in esecuzione|caricat[oi]|girando|(what|which) (model|engine|server)|(quale|che|quali) (modell|motor|server)\w*|sta girando)\b"),
    ("status", r"\bstatus\b|\bhow('s| is| are) (it|things|everything|my|this|the) ?(going|pc|system|computer)?\W*$|\bhow is it going|\beverything (ok|fine|good)|\b(any )?problems?\b|\bstato\b|"
               r"\bcome (va|sta|siamo|stanno|procede)\b|\btutto (ok|bene|a posto)|\bproblemi?\b"),
)]


def language(question: str) -> str:
    return "it" if len(ITALIAN.findall(question)) > len(ENGLISH.findall(question)) else "en"


def intent(question: str) -> str:
    if NOT_FOR_US.search(question) or len(question.split()) > 30:
        return ""
    return next((k for k, p in INTENTS if p.search(question)), "")


def _tokens(text: str) -> set:
    text = re.sub(r"\b(\d+)[ -]?bits?\b", r"q\1", text.lower())
    text, quants = re.sub(r"(?<![a-z])i?(q\d+)\w*", " ", text), re.findall(r"(?<![a-z])i?(q\d+)", text)  # the 4 of "q4" is not a version
    return {*quants, *re.findall(r"(?:\d+x)?\d+(?:\.\d+)?b(?![a-z])|[a-z]{3,}|\d+(?:\.\d+)?", text)}


COMMON = {"gguf", "latest", "instruct", "chat", "model", "the", "will", "fit", "agent", "long", "mini", "and"}


def mentioned(question: str, models: List[Model]) -> Optional[Model]:
    """The installed model a question is about: it shares a word with it and every number (version, size) agrees."""
    asked = _tokens(SIZE.sub(r"\1b", re.sub(r"\b\d+(\.\d+)?\s?(gb|k)\b", "", question, flags=re.I)))
    numbers = {t for t in asked if not t.isalpha()}
    hits = []
    for m in models:
        has = _tokens(m["name"])
        common = asked & has
        if any(t.isalpha() and t not in COMMON for t in common) and numbers <= has:
            hits.append((len(common), -len(has), m))
    return max(hits, key=lambda h: h[:2], default=(0, 0, None))[2]


def _vram_free(live: str) -> Optional[float]:
    """The window reads the sensors and sends them as text with the question."""
    found = re.findall(r"(\d+(?:[.,]\d+)?) GB VRAM free", live)
    return max((float(x.replace(",", ".")) for x in found), default=None)


def _fit(question: str, snap: Dict[str, Any], live: str, lang: str) -> str:
    say, system = _say(lang), snap["system"]
    m = mentioned(question, snap["installed_models"])
    if m and m.get("remote"):
        return say(f"{short(m['name'])} is on another PC: its memory is not visible from here.", f"{short(m['name'])} è su un altro PC: la sua memoria non è visibile da qui.")
    if m:
        size, text = m["size_gb"], short(m["name"]) + (say(f" is {m['size_gb']:.1f} GB. ", f" è di {m['size_gb']:.1f} GB. ") if m["size_gb"] else ". ")
        if any(x["name"] == m["name"] for x in snap["loaded_models"]):
            return text + say("It is already in memory: ", "È già in memoria: ") + next(where(x, lang) for x in snap["loaded_models"] if x["name"] == m["name"]) + "."
    else:
        b = SIZE.search(question)
        if not b:
            return ""
        quant = re.search(r"(?:q|int|fp|f)(\d+)|(\d+)[ -]?bit", question, re.I)
        bits = int(quant[1] or quant[2]) if quant else 4
        bits = bits if bits in GB_PER_B else 4
        size = advisor.params_b({"params": b[1] + "B"}) * GB_PER_B[bits]
        text = say(f"A {b[1]}B model at {bits} bits is about {size:.0f} GB. ", f"Un modello da {b[1]}B a {bits} bit pesa circa {size:.0f} GB. ")
    fit = library.fit(size, system["vram_total_gb"], system["ram_total_gb"])
    free = _vram_free(live)
    text += _verdict(fit, lang)
    if fit == "100% VRAM" and free is not None and size + library.OVERHEAD_GB > free:
        text += say(f" Right now only {free:.1f} GB of VRAM is free, so something has to leave it first.", f" Adesso però sono liberi solo {free:.1f} GB di VRAM: prima va liberato spazio.")
    return text


def _context(question: str, snap: Dict[str, Any], lang: str) -> str:
    say, m = _say(lang), next(iter(snap["loaded_models"]), None)
    now = (m or {}).get("context_length") or 0
    if not m or not now:
        return ""
    name, limit = short(m["name"]), m.get("context_max") or 0
    text = say(f"{name} has a context of {now} tokens", f"{name} ha un contesto di {now} token") + (say(f"; the model supports up to {limit}.", f"; il modello arriva a {limit}.") if limit else ".")
    asked = CONTEXT.search(question)
    want = int(asked[1]) * 1024 if asked and len(asked[1]) < 6 else now * 2
    if limit and want > limit:
        return text + (say(f" {_ctx(want)} is more than it supports.", f" {_ctx(want)} è più di quanto supporta.") if asked else "")
    if want <= now:
        return text
    # what an engine reports beyond the size of the file is mostly the context
    file = next((x["size_gb"] for x in snap["installed_models"] if x["name"] == m["name"] and x["provider"] == m["provider"]), 0)
    used = m["size_gb"] - file
    if not m["split_known"] or not file or used < 0.1:
        return text + say(f" {m['provider']} does not report how much memory the context takes, so I cannot say what {_ctx(want)} would need.",
                          f" {m['provider']} non dichiara quanta memoria occupa il contesto, quindi non so dire quanta ne servirebbe per {_ctx(want)}.")
    total, vram = file + used * want / now, snap["system"]["vram_total_gb"]
    return text + say(f" With {_ctx(want)} it would need roughly {total:.1f} GB in total, against {m['size_gb']:.1f} now: ", f" Con {_ctx(want)} servirebbero circa {total:.1f} GB in tutto, contro {m['size_gb']:.1f} adesso: ") + (
        say(f"within the {vram:.0f} GB of VRAM.", f"entro i {vram:.0f} GB di VRAM.") if total <= vram else say(f"more than the {vram:.0f} GB of VRAM.", f"più dei {vram:.0f} GB di VRAM."))


def _memory(snap: Dict[str, Any], live: str, lang: str) -> str:
    say, system, free = _say(lang), snap["system"], _vram_free(live)
    ram = system["ram_total_gb"] - system["ram_used_gb"]
    text = say(f"{ram:.1f} GB of {system['ram_total_gb']:.0f} GB of RAM is free.", f"Sono liberi {ram:.1f} GB di RAM su {system['ram_total_gb']:.0f}.")
    held = sum(m["vram_gb"] for m in snap["loaded_models"] if m["split_known"])
    if free is not None:
        text += say(f" {free:.1f} GB of VRAM is free.", f" Sono liberi {free:.1f} GB di VRAM.")
    elif system["vram_total_gb"]:
        text += say(f" The PC has {system['vram_total_gb']:.0f} GB of VRAM; I cannot see from here how much is free.", f" Il PC ha {system['vram_total_gb']:.0f} GB di VRAM; da qui non vedo quanta è libera.")
    return text + (say(f" Loaded models use {held:.1f} GB of VRAM.", f" I modelli caricati usano {held:.1f} GB di VRAM.") if held else "")


def _best(snap: Dict[str, Any], lang: str) -> str:
    say, fast = _say(lang), max((s for s in snap["model_stats"] if s["runs"] >= 3), key=lambda s: s["avg_tps"], default=None)
    parts = [_suggest(snap["installed_models"], lang)]
    if fast:
        parts.append(say(f"The fastest measured is {short(fast['model'])}: {_tps(fast['avg_tps'])} on average over {fast['runs']} runs.",
                         f"Il più veloce misurato è {short(fast['model'])}: {_tps(fast['avg_tps'])} di media su {fast['runs']} richieste."))
    return " ".join(p for p in parts if p) or say("No installed chat model with a known size was found.", "Non ho trovato modelli di chat installati di dimensione nota.")


def _running(snap: Dict[str, Any], lang: str) -> str:
    say = _say(lang)
    return " ".join(say(f"{short(m['name'])} is in memory on {m['provider']}", f"{short(m['name'])} è in memoria su {m['provider']}") + (f": {traits(m, lang)}." if traits(m, lang) else ".")
                    for m in snap["loaded_models"][:4])


def _slow(snap: Dict[str, Any], lang: str) -> str:
    say, last, parts = _say(lang), snap["last"], []
    if last and last["tok_per_s"] > 0:
        usual = _usual(snap["model_stats"], last["model"])
        parts.append(say(f"The last request to {short(last['model'])} ran at {_tps(last['tok_per_s'])}", f"L'ultima richiesta a {short(last['model'])} è andata a {_tps(last['tok_per_s'])}")
                     + (say(f", its average is {_tps(usual)}.", f", la sua media è {_tps(usual)}.") if usual else "."))
    causes = [say(f"{short(m['name'])} has {m['cpu_pct']:.0f}% of its weight in system RAM, which is much slower than VRAM.",
                  f"{short(m['name'])} è per il {m['cpu_pct']:.0f}% nella RAM di sistema, molto più lenta della VRAM.")
              for m in snap["loaded_models"] if m["split_known"] and m["cpu_pct"] > 5]
    if causes:
        alt = advisor.best_model(snap["installed_models"])
        if alt:
            causes.append(say(f"{short(alt['name'])} should fit entirely in VRAM.", f"{short(alt['name'])} dovrebbe entrare tutto in VRAM."))
    if snap["system"]["ram_pct"] > advisor.RAM_FULL_PCT:
        causes.append(say(f"System RAM is at {snap['system']['ram_pct']:.0f}%, so Windows may be swapping to disk.", f"La RAM di sistema è al {snap['system']['ram_pct']:.0f}%: Windows potrebbe usare il disco."))
    return " ".join(parts + (causes or [say("I see no memory problem that explains a slowdown. A long conversation or another program using the GPU can.",
                                            "Non vedo problemi di memoria che spieghino un rallentamento. Possono causarlo una conversazione lunga o un altro programma che usa la GPU.")]))


def _status(snap: Dict[str, Any], tok: Optional[Dict[str, Any]], live: str, lang: str) -> str:
    s = situation(snap, tok, lang, snap["system"]["ram_pct"] > advisor.RAM_FULL_PCT)
    return f"{s['headline']}. {s['detail']}"


def facts(question: str, snap: Dict[str, Any], live: str, lang: str) -> List[str]:
    """Worked out here, because small models are bad at arithmetic."""
    rows = [_pcs(snap, lang) if len(snap.get("machines") or []) > 1 else "", _memory(snap, live, lang), _best(snap, lang), _slow(snap, lang) if intent(question) == "slow" else "", _context(question, snap, lang), _fit(question, snap, live, lang)]
    return [r for r in rows if r]


def answer(question: str, snap: Dict[str, Any], tok: Optional[Dict[str, Any]], live: str, failed: bool = False) -> str:
    """Answers the common questions from the facts, in the language of the question."""
    lang = language(question)
    say, what, status = _say(lang), intent(question), _status(snap, tok, live, lang)
    if what == "status":
        return status + " " + _memory(snap, live, lang)
    text = {"pcs": lambda: _pcs(snap, lang), "context": lambda: _context(question, snap, lang) or say("No model with a known context is in memory. ", "Nessun modello con un contesto noto è in memoria. ") + status, "fit": lambda: _fit(question, snap, live, lang) or _best(snap, lang), "slow": lambda: _slow(snap, lang),
            "memory": lambda: _memory(snap, live, lang), "best": lambda: _best(snap, lang), "running": lambda: _running(snap, lang) or status}.get(what, str)()
    if text:
        return text
    return (say("The loaded model did not answer, and I can only answer simple questions about this PC without it. ", "Il modello caricato non ha risposto, e senza so rispondere solo a domande semplici su questo PC. ") if failed
            else say("Load a chat model to ask that. ", "Carica un modello di chat per chiederlo. ")) + status


def history(raw: Any, budget: int) -> List[Dict[str, str]]:
    """The latest question and answer pairs that fit in budget characters. Pairs, because many chat templates refuse any other order."""
    rows = [m for m in raw if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip()][-40:] if isinstance(raw, list) else []
    out: List[Dict[str, str]] = []
    for q, a in reversed(list(zip(rows, rows[1:]))):
        if q.get("role") == "user" and a.get("role") == "assistant":
            budget -= len(q["content"]) + len(a["content"])
            if budget < 0:
                break
            out[:0] = [{"role": "user", "content": q["content"]}, {"role": "assistant", "content": a["content"]}]
    return out
