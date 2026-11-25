"""Wie HA: Aufnahmen in Echtzeit an einen Wyoming-STT-Server, gemessen wird AudioStop → Transcript."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncClient

from .audio import RATE, load_wav, pcm16
from .offline import norm, pct

CHUNK = 1024  # Samples je Chunk (64 ms), wie ein Satellit sie in etwa liefert


async def one(uri: str, x, speed: float) -> tuple[str, float]:
    async with AsyncClient.from_uri(uri) as c:
        await c.write_event(Transcribe(language="de").event())
        await c.write_event(AudioStart(rate=RATE, width=2, channels=1).event())
        t0 = time.perf_counter()
        for i in range(0, len(x), CHUNK):
            await c.write_event(AudioChunk(rate=RATE, width=2, channels=1, audio=pcm16(x[i:i + CHUNK])).event())
            await asyncio.sleep(max(0.0, t0 + (i + CHUNK) / RATE / speed - time.perf_counter()))
        stop = time.perf_counter()
        await c.write_event(AudioStop().event())
        while True:
            ev = await c.read_event()
            if ev is None:
                return "", time.perf_counter() - stop
            if Transcript.is_type(ev.type):
                return Transcript.from_event(ev).text, time.perf_counter() - stop


def run(items, uris: list[str], out: Path, speed: float = 1.0):
    """Jede Aufnahme an jeden Server nacheinander, damit beide dieselbe Last sehen."""
    rows = []
    with out.open("w") as fh:
        for i, (f, ref) in enumerate(items):
            x = load_wav(f)
            row = {"name": f.name, "ref": ref}
            for u in uris:
                text, dt = asyncio.run(one(u, x, speed))
                row[u] = {"text": text, "s": dt}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i + 1}/{len(items)}] {f.name} " + "  ".join(
                f"{row[u]['s']:.2f}s" for u in uris) + f"  «{row[uris[-1]]['text'][:50]}»")
    print(f"\n# AudioStop → Transcript, {len(rows)} Aufnahmen\n")
    print("| Server | p50 | p90 | max |")
    print("|---|---|---|---|")
    for u in uris:
        v = [r[u]["s"] for r in rows]
        print(f"| {u} | {pct(v, 50):.3f} s | {pct(v, 90):.3f} s | {max(v):.3f} s |")
    if len(uris) == 2:
        same = sum(norm(r[uris[0]]["text"]) == norm(r[uris[1]]["text"]) for r in rows)
        print(f"\nGleicher Text (normalisiert): {same}/{len(rows)}")
