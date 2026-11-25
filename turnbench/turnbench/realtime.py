"""Echtzeit-Messung gegen speech serve /v1/realtime (server_vad).

Jede Aufnahme wird mit der Geschwindigkeit des Sprechens in 100-ms-Stücken gestreamt (24 kHz PCM), danach
2 s Stille. Gemessen wird in Audio-Zeit (s ab Beginn der Aufnahme), also so, wie es ein Satellit erlebt:
  speech_stopped  wann speech.cpp das Turn-Ende meldet
  first_delta     wann der erste spekulative Text kommt
  completed       wann der Endtext da ist
und jeweils relativ zum Ende der Sprache (Silero offline, true_end).
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path

import numpy as np
import websockets

from .audio import load_wav, pcm16, vad_regions
from .offline import norm, pct

RATE = 24000
CHUNK = RATE // 10


async def stream_one(url: str, x: np.ndarray, silence_ms: int, speed: float) -> dict:
    ev: list[tuple[float, dict]] = []
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": RATE},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": silence_ms}}}}}))
        audio = np.concatenate([x, np.zeros(2 * RATE, dtype=np.float32)])
        t0 = time.perf_counter()
        done = asyncio.Event()

        async def reader():
            async for msg in ws:
                d = json.loads(msg)
                # Audio-Zeit: Wandzeit seit Start mal Geschwindigkeit
                ev.append(((time.perf_counter() - t0) * speed, d))
                if d["type"] == "error":
                    print("  Fehler:", d.get("error"))

        rt = asyncio.create_task(reader())
        for i in range(0, len(audio), CHUNK):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm16(audio[i:i + CHUNK])).decode()}))
            due = t0 + (i + CHUNK) / RATE / speed
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
        # auf ausstehende completed warten
        deadline = time.perf_counter() + 10
        while time.perf_counter() < deadline:
            committed = {d["item_id"] for _, d in ev if d["type"] == "input_audio_buffer.committed"}
            completed = {d["item_id"] for _, d in ev if d["type"].endswith("transcription.completed")}
            if committed <= completed:
                break
            await asyncio.sleep(0.05)
        done.set()
        rt.cancel()
    return {"events": [(round(t, 3), d) for t, d in ev if d["type"] not in ("session.created", "session.updated")]}


def run(items, url: str, out: Path, silence_ms: int = 500, speed: float = 1.0):
    regions = vad_regions([f for f, _ in items])
    rows = []
    with out.open("w") as fh:
        for i, (f, ref) in enumerate(items):
            regs = regions[f.name]
            if not regs:
                continue
            x = load_wav(f, RATE)
            res = asyncio.run(stream_one(url, x, silence_ms, speed))
            true_end = regs[-1].end
            evs = res["events"]
            stopped = [t for t, d in evs if d["type"] == "input_audio_buffer.speech_stopped"]
            deltas = [(t, d) for t, d in evs if d["type"].endswith("transcription.delta")]
            comps = [(t, d) for t, d in evs if d["type"].endswith("transcription.completed")]
            text = " ".join(d["transcript"] for _, d in comps)
            spec = "".join(d["delta"] for t, d in deltas if t <= true_end + 0.2)
            row = {
                "name": f.name, "ref": ref, "true_end": true_end, "text": text,
                "stopped_after": (stopped[-1] - true_end) if stopped else None,
                "completed_after": (comps[-1][0] - true_end) if comps else None,
                "first_delta": deltas[0][0] if deltas else None,
                "speech_start": regs[0].start,
                "turns": len(comps),
                "spec_at_end": spec,
                "events": evs,
            }
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i + 1}/{len(items)}] {f.name} stopped+{row['stopped_after'] or float('nan'):.2f}s "
                  f"completed+{row['completed_after'] or float('nan'):.2f}s turns={row['turns']} «{text[:60]}»")
    ok = [r for r in rows if r["completed_after"] is not None]
    print(f"\n# Realtime, server_vad silence_duration_ms={silence_ms}, {len(ok)} Aufnahmen\n")
    for key, label in (("stopped_after", "speech_stopped nach Sprachende"),
                       ("completed_after", "completed (Endtext) nach Sprachende")):
        v = [r[key] for r in ok]
        print(f"- {label}: p50 {pct(v, 50):.2f} s, p90 {pct(v, 90):.2f} s")
    lead = [r["first_delta"] - r["speech_start"] for r in ok if r["first_delta"] is not None]
    print(f"- erster spekulativer Text nach Sprachbeginn: p50 {pct(lead, 50):.2f} s")
    split = sum(r["turns"] > 1 for r in ok)
    print(f"- in mehrere Turns zerlegt: {split}/{len(ok)}")
    same = sum(norm(r["spec_at_end"]) == norm(r["text"]) for r in ok)
    print(f"- Deltas bis 200 ms nach Sprachende = Endtext: {same}/{len(ok)}")
