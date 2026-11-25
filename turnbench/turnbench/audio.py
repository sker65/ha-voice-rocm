"""WAV lesen und schreiben, Silero-VAD über die speech-CLI."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

RATE = 16000


def load_wav(path: str | Path, rate: int = RATE) -> np.ndarray:
    """Mono float32 in [-1, 1] mit der gewünschten Rate."""
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: nur 16-bit PCM, nicht {sw * 8}-bit")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != rate:
        g = np.gcd(sr, rate)
        x = resample_poly(x, rate // g, sr // g).astype(np.float32)
    return x


def wav_bytes(x: np.ndarray, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm16(x))
    return buf.getvalue()


def pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


@dataclass
class Region:
    start: float
    end: float


def vad_regions(files: list[Path], min_silence_ms: int = 100, threshold: float = 0.5) -> dict[str, list[Region]]:
    """Silero-VAD (speech vad) für viele Dateien in einem Aufruf; Schlüssel ist der Dateiname."""
    exe = shutil.which("speech")
    if not exe:
        raise SystemExit("speech nicht im PATH (~/.local/bin/speech)")
    out: dict[str, list[Region]] = {}
    for i in range(0, len(files), 200):
        chunk = files[i : i + 200]
        p = subprocess.run(
            [exe, "vad", "silero-vad", "--format", "json", "--threshold", str(threshold),
             "--min-silence-duration-ms", str(min_silence_ms), *map(str, chunk)],
            capture_output=True, text=True, check=True,
        )
        for line in p.stdout.splitlines():
            d = json.loads(line)
            out[Path(d["file"]).name] = [Region(r["start"], r["end"]) for r in d["regions"]]
    for f in files:
        out.setdefault(f.name, [])
    return out
