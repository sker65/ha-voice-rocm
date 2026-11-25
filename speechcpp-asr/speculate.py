"""Spekulative Erkennung während der Stille am Ende einer Äußerung, und der Side-Channel dazu.

Silero VAD hört den Strom, während HA ihn schickt. Sobald nach Sprache PAUSE_MS Stille vergangen sind,
liest der Server das bisherige Audio (dieselbe Anfrage wie am Ende). Spricht die Person weiter, ist die
Lesung verworfen; die nächste Pause startet eine neue. Kommt AudioStop und seit der Lesung war keine
Sprache mehr, ist ihr Text das Transkript: Das Ende der Äußerung wartet dann nicht mehr auf die STT,
sondern höchstens auf den Rest einer Lesung, die schon läuft.

Der Side-Channel (GET /api/now, /api/turns) zeigt den Turn, der läuft, und die letzten: was bisher
gelesen wurde, ob gerade gesprochen wird, seit wann Stille ist. Baustein für eine spekulative Antwort.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

import numpy as np

_LOGGER = logging.getLogger(__name__)

RATE = 16000
FRAME = 512          # Silero bei 16 kHz: 32 ms
CONTEXT = 64


class SileroStream:
    """Silero VAD (ONNX, v6.2) für einen Strom, Rahmen für Rahmen wie OnnxWrapper in silero-vad."""

    def __init__(self, session):
        self.session = session
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.sr = np.array(RATE, dtype=np.int64)

    def feed(self, pcm: bytes) -> list[float]:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self.pending = np.concatenate([self.pending, x])
        probs = []
        while len(self.pending) >= FRAME:
            frame, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            inp = np.concatenate([self.context, frame[None, :]], axis=1)
            out, self.state = self.session.run(None, {"input": inp, "state": self.state, "sr": self.sr})
            self.context = inp[:, -CONTEXT:]
            probs.append(float(out.reshape(-1)[0]))
        return probs


def load_silero(path: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


@dataclass
class Reading:
    cut: int                      # Bytes des Audios, die gelesen werden
    task: asyncio.Task
    started: float
    stale: bool = False           # nach der Lesung wurde weitergesprochen
    text: Optional[str] = None
    seconds: Optional[float] = None


@dataclass
class Turn:
    """Ein Turn, wie der Side-Channel ihn zeigt."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.time)
    audio_s: float = 0.0
    speaking: bool = False
    speech_s: float = 0.0            # Sekunden Sprache bisher
    last_speech_end_s: Optional[float] = None
    silence_s: float = 0.0
    readings: int = 0
    reading_text: Optional[str] = None   # letzte gültige Lesung
    reading_audio_s: Optional[float] = None
    reading_state: str = "none"          # none, running, done, stale
    ended: Optional[float] = None
    transcript: Optional[str] = None
    source: Optional[str] = None         # speculative oder fresh
    stop_to_text_s: Optional[float] = None

    def view(self) -> dict:
        d = dict(self.__dict__)
        d["age_s"] = round(time.time() - self.started, 3)
        for k in ("audio_s", "speech_s", "silence_s", "last_speech_end_s", "reading_audio_s", "stop_to_text_s"):
            if d[k] is not None:
                d[k] = round(d[k], 3)
        return d


class Registry:
    def __init__(self, keep: int = 20):
        self.turns: collections.deque[Turn] = collections.deque(maxlen=keep)

    def new(self) -> Turn:
        t = Turn()
        self.turns.append(t)
        return t

    def now(self) -> Optional[dict]:
        return self.turns[-1].view() if self.turns else None

    def all(self) -> list[dict]:
        return [t.view() for t in reversed(self.turns)]


class Speculator:
    """Begleitet eine Äußerung: VAD auf jedem Chunk, eine Lesung je Pause, das Ergebnis bei AudioStop."""

    def __init__(self, session, transcribe: Callable[[bytes], Awaitable[str]], turn: Turn,
                 pause_ms: int = 200, on: float = 0.5, off: float = 0.35):
        self.vad = SileroStream(session)
        self.transcribe = transcribe
        self.turn = turn
        self.pause_frames = max(1, round(pause_ms / 1000 * RATE / FRAME))
        self.on, self.off = on, off
        self.audio = bytearray()
        self.frames = 0
        self.in_speech = False
        self.quiet = 0
        self.reading: Optional[Reading] = None

    def feed(self, pcm: bytes) -> None:
        self.audio.extend(pcm)
        self.turn.audio_s = len(self.audio) / (2 * RATE)
        for p in self.vad.feed(pcm):
            self.frames += 1
            if p >= self.on:
                if not self.in_speech:
                    self.in_speech = True
                    self.turn.speaking = True
                    if self.reading and not self.reading.stale:
                        self._stale("weitergesprochen")
                self.quiet = 0
                self.turn.speech_s += FRAME / RATE
            elif p < self.off and self.in_speech:
                self.quiet += 1
                if self.quiet >= self.pause_frames:
                    self.in_speech = False
                    self.turn.speaking = False
                    self.turn.last_speech_end_s = (self.frames - self.quiet) * FRAME / RATE
                    self._read()
            elif self.in_speech:
                self.quiet = 0
        if not self.in_speech and self.turn.last_speech_end_s is not None:
            self.turn.silence_s = self.turn.audio_s - self.turn.last_speech_end_s

    def _stale(self, why: str) -> None:
        r = self.reading
        r.stale = True
        if not r.task.done():
            r.task.cancel()
        self.turn.reading_state = "stale"
        _LOGGER.debug("Lesung bei %.2f s verworfen: %s", r.cut / (2 * RATE), why)

    def _read(self) -> None:
        cut = len(self.audio)
        audio = bytes(self.audio)
        started = time.monotonic()

        async def run():
            text = await self.transcribe(audio)
            r.text, r.seconds = text, time.monotonic() - started
            if not r.stale and self.reading is r:
                self.turn.reading_text = text
                self.turn.reading_audio_s = cut / (2 * RATE)
                self.turn.reading_state = "done"
            return text

        r = Reading(cut=cut, task=asyncio.create_task(run()), started=started)
        self.reading = r
        self.turn.readings += 1
        self.turn.reading_state = "running"

    async def result(self) -> Optional[str]:
        """Bei AudioStop: der Text der gültigen Lesung, oder None, wenn neu gelesen werden muss."""
        r = self.reading
        if r is None or r.stale or self.in_speech:
            if r is not None and not r.task.done():
                r.task.cancel()
            return None
        try:
            return await r.task
        except asyncio.CancelledError:
            return None
        except Exception:  # noqa: BLE001 - dann eben neu lesen
            _LOGGER.exception("Lesung fehlgeschlagen")
            return None

    def cancel(self) -> None:
        if self.reading and not self.reading.task.done():
            self.reading.task.cancel()


async def serve_side_channel(registry: Registry, host: str, port: int):
    from aiohttp import web

    async def now(_):
        return web.json_response(registry.now())

    async def turns(_):
        return web.json_response(registry.all())

    app = web.Application()
    app.router.add_get("/api/now", now)
    app.router.add_get("/api/turns", turns)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    _LOGGER.info("Side-Channel auf http://%s:%d/api/now", host, port)
