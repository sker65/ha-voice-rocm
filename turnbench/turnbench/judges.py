"""Bewertungsmodelle: Ist die Äußerung fertig?

- SmartTurn: pipecat-ai/smart-turn-v3 (BSD-2), hört die letzten 8 s Audio (Prosodie, Satzmelodie).
- TextJudge: ein LLM hinter einer OpenAI-kompatiblen API liest den bisher erkannten Text.
- Asr: eine spekulative Lesung des bisherigen Audios über /v1/audio/transcriptions (speech serve).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import httpx
import numpy as np

from .audio import RATE, wav_bytes

DEFAULT_SMART_TURN = Path(__file__).resolve().parent.parent / "models" / "smart-turn-v3.2-cpu.onnx"


class SmartTurn:
    name = "smart_turn"

    def __init__(self, model: Path = DEFAULT_SMART_TURN, threads: int = 1):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=8)
        self.model = Path(model).name
        self(np.zeros(RATE, dtype=np.float32))  # aufwärmen

    def __call__(self, audio: np.ndarray) -> tuple[float, float]:
        """Wahrscheinlichkeit 'fertig' und Rechenzeit in s, wie die Referenz-inference.py."""
        t0 = time.perf_counter()
        n = 8 * RATE
        x = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))
        feats = self.fe(x, sampling_rate=RATE, return_tensors="np", padding="max_length",
                        max_length=n, truncation=True, do_normalize=True).input_features
        p = float(self.session.run(None, {"input_features": feats.astype(np.float32)})[0].reshape(-1)[0])
        return p, time.perf_counter() - t0


TEXT_PROMPT = (
    "Du bewertest die Spracheingabe an einen Sprachassistenten im Smart Home, während die Person noch "
    "sprechen könnte. Du bekommst den bisher erkannten Text. Ist die Äußerung vollständig, sodass der "
    "Assistent jetzt antworten sollte (J), oder fehlt offensichtlich noch etwas, etwa weil der Satz "
    "mitten im Gedanken abbricht, auf eine Präposition, einen Artikel, 'und', 'äh' endet (N)? "
    "Auch kurze Antworten wie 'Ja.', 'Wald.', 'Acht.' sind vollständig. Antworte nur mit J oder N."
)


class TextJudge:
    name = "text_judge"

    def __init__(self, base_url: str = "http://127.0.0.1:4321/v1", model: str | None = None, timeout: float = 30):
        self.client = httpx.Client(base_url=base_url, timeout=timeout)
        if model is None:
            model = self.client.get("/models").json()["data"][0]["id"]
        self.model = model
        self("Schalte das Licht an.")  # aufwärmen, Prompt-Cache füllen

    def __call__(self, text: str) -> tuple[float, float]:
        """Wahrscheinlichkeit 'fertig' aus den Logprobs von J/N, und die Zeit in s."""
        t0 = time.perf_counter()
        if not text.strip():
            return 0.0, 0.0
        r = self.client.post("/chat/completions", json={
            "model": self.model,
            "messages": [{"role": "system", "content": TEXT_PROMPT},
                         {"role": "user", "content": f"Bisher erkannt: «{text.strip()}»"}],
            "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 10,
            "cache_prompt": True,
        })
        r.raise_for_status()
        choice = r.json()["choices"][0]
        pj = pn = 0.0
        for c in choice.get("logprobs", {}).get("content", [{}])[0].get("top_logprobs", []):
            tok = c["token"].strip().upper()
            if tok == "J":
                pj += math.exp(c["logprob"])
            elif tok == "N":
                pn += math.exp(c["logprob"])
        if pj + pn > 0:
            p = pj / (pj + pn)
        else:  # keine Logprobs: das erzeugte Token nehmen
            p = 1.0 if choice["message"]["content"].strip().upper().startswith("J") else 0.0
        return p, time.perf_counter() - t0


class Asr:
    def __init__(self, base_url: str = "http://127.0.0.1:8095/v1", model: str | None = None,
                 language: str | None = None, timeout: float = 60):
        self.client = httpx.Client(base_url=base_url, timeout=timeout)
        if model is None:
            ids = [m["id"] for m in self.client.get("/models").json()["data"]]
            model = next(i for i in ids if "vad" not in i)
        self.model = model
        self.language = language
        self(np.zeros(RATE, dtype=np.float32))  # aufwärmen

    def __call__(self, audio: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        data = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        r = self.client.post("/audio/transcriptions", data=data,
                             files={"file": ("a.wav", wav_bytes(audio), "audio/wav")})
        r.raise_for_status()
        return r.json()["text"].strip(), time.perf_counter() - t0
