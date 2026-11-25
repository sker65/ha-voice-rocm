"""Spekulative Erkennung während der Stille am Ende einer Äußerung, und der Side-Channel dazu.

Silero VAD hört den Strom, während HA ihn schickt. Sobald nach Sprache PAUSE_MS Stille vergangen sind,
liest der Server das bisherige Audio (dieselbe Anfrage wie am Ende). Spricht die Person weiter, ist die
Lesung verworfen; die nächste Pause startet eine neue. Kommt AudioStop und seit der Lesung war keine
Sprache mehr, ist ihr Text das Transkript: Das Ende der Äußerung wartet dann nicht mehr auf die STT,
sondern höchstens auf den Rest einer Lesung, die schon läuft.

Der Side-Channel zeigt den Turn, der läuft, und die letzten: GET /api/now, /api/turns als Zustand,
GET /api/events als Server-Sent Events, sobald etwas geschieht (siehe EVENTS). Mit Smart Turn trägt jede
Pause, ob die Äußerung fertig klingt (complete, 0..1). Baustein für eine spekulative Antwort.
"""

from __future__ import annotations

import asyncio
import collections
import json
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


EVENTS = """
turn.started    {turn, t}                                   AudioStart: ein Turn beginnt
speech.started  {turn, t, at_s}                             Silero hört Sprache (at_s: Sekunde im Turn)
speech.paused   {turn, t, at_s, complete}                   PAUSE_MS Stille nach Sprache; complete von Smart Turn
reading         {turn, t, rev, text, audio_s, complete, took_s}  Lesung des Audios bis audio_s fertig
reading.stale   {turn, t, rev}                              nach Lesung rev wurde weitergesprochen
turn.final      {turn, t, text, source, rev, stop_to_text_s} AudioStop: das Transkript, das an HA geht
"""


class SmartTurn:
    """pipecat-ai/smart-turn-v3.2 (BSD-2) ohne transformers: Whisper-Log-Mel mit numpy, wie
    WhisperFeatureExtractor(chunk_length=8) es rechnet (Filterbank aus transformers exportiert)."""

    N = 8 * RATE

    def __init__(self, model: str, mel: str):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
        self.mel = np.load(mel)  # (201, 80)
        n = np.arange(400)
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * n / 400)  # Hann, periodisch

    def features(self, x: np.ndarray) -> np.ndarray:
        x = x[-self.N:] if len(x) > self.N else np.pad(x, (self.N - len(x), 0))
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        x = np.pad(x, 200, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
        power = np.abs(np.fft.rfft(frames * self.window, axis=1)) ** 2       # (801, 201)
        logmel = np.log10(np.maximum(power @ self.mel, 1e-10)).T[:, :-1]    # (80, 800)
        logmel = np.maximum(logmel, logmel.max() - 8.0)
        return ((logmel + 4.0) / 4.0)[None].astype(np.float32)

    def __call__(self, pcm: bytes) -> float:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        out = self.session.run(None, {"input_features": self.features(x)})[0]
        return float(np.asarray(out).reshape(-1)[0])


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
    rev: int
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
    reading_rev: int = 0
    complete: Optional[float] = None     # Smart Turn an der letzten Pause
    ended: Optional[float] = None
    transcript: Optional[str] = None
    source: Optional[str] = None         # speculative oder fresh
    stop_to_text_s: Optional[float] = None

    def view(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        d["age_s"] = round(time.time() - self.started, 3)
        for k in ("audio_s", "speech_s", "silence_s", "last_speech_end_s", "reading_audio_s", "stop_to_text_s"):
            if d[k] is not None:
                d[k] = round(d[k], 3)
        return d


class Registry:
    def __init__(self, keep: int = 20):
        self.turns: collections.deque[Turn] = collections.deque(maxlen=keep)
        self.subscribers: set[asyncio.Queue] = set()

    def new(self) -> Turn:
        t = Turn()
        self.turns.append(t)
        self.emit("turn.started", t)
        return t

    def emit(self, event: str, turn: Turn, **data) -> None:
        """An jeden Abonnenten; wer nicht nachkommt, verliert Events statt den Turn aufzuhalten."""
        payload = {"turn": turn.id, "t": round(time.time(), 3), **data}
        for q in list(self.subscribers):
            try:
                q.put_nowait((event, payload))
            except asyncio.QueueFull:
                _LOGGER.warning("Side-Channel-Abonnent kommt nicht nach, Event %s verworfen", event)

    def now(self) -> Optional[dict]:
        return self.turns[-1].view() if self.turns else None

    def all(self) -> list[dict]:
        return [t.view() for t in reversed(self.turns)]


class Speculator:
    """Begleitet eine Äußerung: VAD auf jedem Chunk, eine Lesung je Pause, das Ergebnis bei AudioStop."""

    def __init__(self, session, transcribe: Callable[[bytes], Awaitable[str]], turn: Turn,
                 registry: Registry, smart: Optional[SmartTurn] = None,
                 pause_ms: int = 200, on: float = 0.5, off: float = 0.35):
        self.vad = SileroStream(session)
        self.transcribe = transcribe
        self.turn = turn
        self.registry = registry
        self.smart = smart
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
                    self.registry.emit("speech.started", self.turn, at_s=round(self.frames * FRAME / RATE, 3))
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
        self.registry.emit("reading.stale", self.turn, rev=r.rev)
        _LOGGER.debug("Lesung bei %.2f s verworfen: %s", r.cut / (2 * RATE), why)

    def _read(self) -> None:
        cut = len(self.audio)
        audio = bytes(self.audio)
        started = time.monotonic()
        rev = self.turn.readings + 1
        at_s = self.turn.last_speech_end_s

        async def run():
            complete = None
            if self.smart is not None:
                # Smart Turn (~60 ms CPU) im Thread, die Lesung läuft auf dem Server parallel
                smart = asyncio.get_running_loop().run_in_executor(None, self.smart, audio)
                reading = asyncio.ensure_future(self.transcribe(audio))
                try:
                    try:
                        complete = round(await smart, 3)
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001 - ohne Urteil weiter
                        _LOGGER.exception("Smart Turn fehlgeschlagen")
                    if not r.stale:
                        self.turn.complete = complete
                        self.registry.emit("speech.paused", self.turn, at_s=round(at_s, 3), complete=complete)
                    text = await reading
                except asyncio.CancelledError:
                    reading.cancel()
                    raise
            else:
                self.registry.emit("speech.paused", self.turn, at_s=round(at_s, 3), complete=None)
                text = await self.transcribe(audio)
            r.text, r.seconds = text, time.monotonic() - started
            if not r.stale and self.reading is r:
                self.turn.reading_text = text
                self.turn.reading_audio_s = cut / (2 * RATE)
                self.turn.reading_state = "done"
                self.registry.emit("reading", self.turn, rev=rev, text=text, audio_s=round(cut / (2 * RATE), 3),
                                   complete=complete, took_s=round(r.seconds, 3))
            return text

        r = Reading(rev=rev, cut=cut, task=asyncio.create_task(run()), started=started)
        self.reading = r
        self.turn.readings = rev
        self.turn.reading_rev = rev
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

    async def events(request):
        """Server-Sent Events: event: <name>, data: <json>; alle 15 s ein Kommentar als Lebenszeichen."""
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                           "X-Accel-Buffering": "no"})
        await resp.prepare(request)
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        registry.subscribers.add(q)
        try:
            await resp.write(b": speechcpp-asr side channel\n\n")
            while True:
                try:
                    event, payload = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    await resp.write(b": ping\n\n")
                    continue
                data = json.dumps(payload, ensure_ascii=False)
                await resp.write(f"event: {event}\ndata: {data}\n\n".encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            registry.subscribers.discard(q)
        return resp

    app = web.Application()
    app.router.add_get("/api/now", now)
    app.router.add_get("/api/turns", turns)
    app.router.add_get("/api/events", events)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    _LOGGER.info("Side-Channel auf http://%s:%d/api/now", host, port)
