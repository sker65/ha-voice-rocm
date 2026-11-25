"""Offline-Analyse: Pausen finden, an jeder Pause Richter und spekulative Lesung, dann Strategien simulieren.

Zeitachse je Aufnahme (Sekunden ab Beginn der Datei):
  true_end   Ende der letzten Sprachregion (Silero, 100 ms Mindeststille): wann die Person aufgehört hat.
  file_end   Ende der Datei: wann HAs VAD den Turn beendet hat (die Aufnahme ist genau das an STT Gestreamte).
  Kandidat   jedes Regionsende e; nach PAUSE s Stille (e + PAUSE) laufen die Richter auf dem Audio bis dahin.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .audio import RATE, load_wav, vad_regions

PAUSE = 0.2  # Stille, nach der Richter und Lesung laufen (pipecat: stop_secs 0.2)


@dataclass
class Candidate:
    t: float            # Regionsende
    gap: float          # Stille bis zur nächsten Region bzw. bis file_end
    final: bool         # letzte Region der Aufnahme
    smart: float = float("nan")
    smart_s: float = float("nan")
    text: str = ""
    asr_s: float = float("nan")
    judge: float = float("nan")
    judge_s: float = float("nan")


@dataclass
class FileResult:
    name: str
    ref: str
    duration: float
    true_end: float
    regions: list[list[float]]
    full_text: str = ""
    full_asr_s: float = float("nan")
    candidates: list[Candidate] = field(default_factory=list)


def norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def load_dataset(path: Path) -> list[tuple[Path, str]]:
    """Ein Verzeichnis mit transcripts.tsv (Shim) oder manifest.jsonl (fetch) oder nur WAVs."""
    items: list[tuple[Path, str]] = []
    if (path / "transcripts.tsv").exists():
        for line in (path / "transcripts.tsv").read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 4 and (path / parts[1]).exists():
                items.append((path / parts[1], parts[3]))
    elif (path / "manifest.jsonl").exists():
        for line in (path / "manifest.jsonl").read_text().splitlines():
            d = json.loads(line)
            items.append((path / d["file"], d.get("text", "")))
    else:
        items = [(f, "") for f in sorted(path.glob("*.wav"))]
    return items


def analyze(items: list[tuple[Path, str]], out: Path, asr, smart, judge, log=print) -> list[FileResult]:
    files = [f for f, _ in items]
    regions = vad_regions(files)
    results: list[FileResult] = []
    done = set()
    if out.exists():  # fortsetzen
        for line in out.read_text().splitlines():
            done.add(json.loads(line)["name"])
    with out.open("a") as fh:
        for i, (f, ref) in enumerate(items):
            if f.name in done:
                continue
            regs = regions[f.name]
            x = load_wav(f)
            dur = len(x) / RATE
            if not regs:
                log(f"[{i + 1}/{len(items)}] {f.name}: keine Sprache, übersprungen")
                continue
            r = FileResult(f.name, ref, dur, regs[-1].end, [[g.start, g.end] for g in regs])
            r.full_text, r.full_asr_s = asr(x)
            for k, g in enumerate(regs):
                nxt = regs[k + 1].start if k + 1 < len(regs) else dur
                final = k + 1 == len(regs)
                # Nach dem letzten Wort spricht niemand mehr, auch wenn HA die Aufnahme früher beendet hat.
                c = Candidate(t=g.end, gap=float("inf") if final else nxt - g.end, final=final)
                if c.gap >= PAUSE or c.final:
                    upto = x[: int((g.end + PAUSE) * RATE)]
                    if len(upto) < int((g.end + PAUSE) * RATE):  # über das Dateiende hinaus: Stille
                        upto = np.pad(upto, (0, int((g.end + PAUSE) * RATE) - len(upto)))
                    c.smart, c.smart_s = smart(upto)
                    c.text, c.asr_s = asr(upto)
                    if judge is not None:
                        c.judge, c.judge_s = judge(c.text)
                r.candidates.append(c)
            fc = r.candidates[-1]
            log(f"[{i + 1}/{len(items)}] {f.name} end={r.true_end:.2f}/{dur:.2f}s "
                f"smart={fc.smart:.2f} judge={fc.judge:.2f} spec={'=' if norm(fc.text) == norm(r.full_text) else '≠'} "
                f"«{r.full_text[:60]}»")
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            fh.flush()
            results.append(r)
    return results


def read_results(path: Path) -> list[FileResult]:
    res = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        d["candidates"] = [Candidate(**c) for c in d["candidates"]]
        res.append(FileResult(**d))
    return res


# --- Strategien -------------------------------------------------------------------------------------

def endpoint(r: FileResult, kind: str, th: float = 0.5, fallback: float = 1.5, silence: float = 0.7,
             done: float = 0.8, incomplete: float = 2.0):
    """Gibt (Zeitpunkt des Endpoints, verfrüht?) zurück. None = HA hätte beendet.

    adaptive: wie huggingface/speech-to-speech; Smart Turn beendet nicht, es wählt die Stille, die abgewartet
    wird: done, wenn es die Äußerung für fertig hält, sonst incomplete.
    """
    for c in r.candidates:
        if kind == "adaptive":
            wait = done if c.smart >= th else incomplete
            if np.isnan(c.smart):  # Pause unter 200 ms: Smart Turn lief nicht
                continue
            if c.gap >= wait:
                return c.t + wait, not c.final
            continue
        if kind == "silence":
            if c.gap >= silence:
                return c.t + silence, not c.final
            continue
        if c.gap < PAUSE and not c.final:
            continue
        if kind == "smart":
            ok, cost = c.smart >= th, c.smart_s
        elif kind == "judge":
            ok, cost = c.judge >= th, c.asr_s + c.judge_s
        elif kind == "either":
            ok, cost = (c.smart >= th or c.judge >= th), max(c.smart_s, c.asr_s + c.judge_s)
        elif kind == "both":
            ok, cost = (c.smart >= th and c.judge >= th), max(c.smart_s, c.asr_s + c.judge_s)
        else:
            raise ValueError(kind)
        if ok:
            return c.t + PAUSE + cost, not c.final
        if c.gap >= fallback:
            return c.t + fallback, not c.final
    return None


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def report(results: list[FileResult], fallback: float = 1.5, file=sys.stdout):
    p = lambda *a: print(*a, file=file)  # noqa: E731
    n = len(results)
    ha_wait = [r.duration - r.true_end for r in results]
    full_asr = [r.full_asr_s for r in results]
    p(f"# turnbench – {n} Aufnahmen\n")
    p("Wartezeit = Endpoint minus Ende der letzten Sprache. Verfrüht = Endpoint in einer Pause, nach der noch "
      "gesprochen wurde.\n")
    p("| Strategie | Wartezeit p50 | p90 | verfrüht | kein Endpoint (HA) |")
    p("|---|---|---|---|---|")
    p(f"| HA heute (Ende der Aufnahme) | {pct(ha_wait, 50):.2f} s | {pct(ha_wait, 90):.2f} s | – | – |")
    rows = [(f"Stille {s * 1000:.0f} ms", dict(kind="silence", silence=s)) for s in (0.3, 0.5, 0.7, 1.0)]
    for th in (0.5, 0.7, 0.9):
        rows.append((f"Smart Turn ≥{th}, sonst {fallback} s", dict(kind="smart", th=th, fallback=fallback)))
    for d, i in ((0.8, 2.0), (0.6, 1.5)):
        rows.append((f"adaptiv: Smart Turn fertig {d} s, sonst {i} s", dict(kind="adaptive", done=d, incomplete=i)))
    rows.append(("Stille 1250 ms (HA relaxed)", dict(kind="silence", silence=1.25)))
    has_judge = any(not np.isnan(c.judge) for r in results for c in r.candidates)
    if has_judge:
        for th in (0.5, 0.8):
            rows.append((f"Text-Richter ≥{th}, sonst {fallback} s", dict(kind="judge", th=th, fallback=fallback)))
        rows.append((f"beide ≥0.5, sonst {fallback} s", dict(kind="both", th=0.5, fallback=fallback)))
    for label, kw in rows:
        waits, early, none = [], 0, 0
        for r in results:
            e = endpoint(r, **kw)
            if e is None:
                none += 1
                waits.append(r.duration - r.true_end)
                continue
            t, premature = e
            early += premature
            waits.append(t - r.true_end)
        p(f"| {label} | {pct(waits, 50):.2f} s | {pct(waits, 90):.2f} s | {early} | {none} |")

    # Spekulation: Stimmt die Lesung an der letzten Pause (true_end + 0.2 s) schon mit dem Endtext überein?
    finals = [r.candidates[-1] for r in results]
    same = [norm(c.text) == norm(r.full_text) for c, r in zip(finals, results)]
    p("\n## Spekulative Lesung\n")
    p(f"- Lesung 200 ms nach dem letzten Wort = Endtext (normalisiert): **{sum(same)}/{n}** "
      f"({100 * sum(same) / n:.0f} %)")
    p(f"- Zeit der Lesung (ASR auf dem Teil-Audio): p50 {pct([c.asr_s for c in finals], 50):.2f} s, "
      f"p90 {pct([c.asr_s for c in finals], 90):.2f} s")
    p(f"- Zeit der Erkennung der ganzen Aufnahme (wie HA sie nach dem Ende anstößt): p50 {pct(full_asr, 50):.2f} s")
    p(f"- Smart Turn je Aufruf: p50 {1000 * pct([c.smart_s for c in finals], 50):.0f} ms")
    if has_judge:
        p(f"- Text-Richter je Aufruf: p50 {1000 * pct([c.judge_s for c in finals], 50):.0f} ms")

    # Grob: Wann könnte das LLM starten? HA: file_end + volle STT. Spekulativ: true_end + 0.2 + Lesung.
    ha_llm = [r.duration - r.true_end + r.full_asr_s for r in results]
    spec_llm = [PAUSE + c.asr_s for c in finals]
    p("\n## Wann kann das LLM mit dem richtigen Text starten? (ab Ende der Sprache)\n")
    p(f"- HA heute (Endpoint + STT): p50 **{pct(ha_llm, 50):.2f} s**, p90 {pct(ha_llm, 90):.2f} s")
    p(f"- Spekulativ an der letzten Pause: p50 **{pct(spec_llm, 50):.2f} s**, p90 {pct(spec_llm, 90):.2f} s "
      f"(bei {sum(same)}/{n} schon mit dem Endtext; sonst neu starten)")

    # Richter an Pausen mitten in der Aufnahme (sollten 'unfertig' sagen) und am Ende ('fertig')
    mids = [c for r in results for c in r.candidates if not c.final and c.gap >= PAUSE]
    p("\n## Richter im Detail\n")
    p(f"- Pausen ≥200 ms mitten in einer Aufnahme: {len(mids)}; am Ende: {n}")
    for key, label in (("smart", "Smart Turn"), ("judge", "Text-Richter")):
        if key == "judge" and not has_judge:
            continue
        end_ok = sum(getattr(c, key) >= 0.5 for c in finals)
        mid_ok = sum(getattr(c, key) < 0.5 for c in mids)
        p(f"- {label}: Ende als fertig erkannt {end_ok}/{n}; Pause mitten drin als unfertig {mid_ok}/{len(mids)}")
