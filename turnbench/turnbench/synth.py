"""Synthetische Anfragen mit Denkpausen, als Ersatz, solange keine echten stockenden Aufnahmen da sind.

Jeder Satz wird am Stück gesprochen (Qwen3-TTS über die OpenAI-API von speech serve), damit die Satzmelodie
die eines ganzen Satzes bleibt: Ein Bruchstück allein spräche die TTS wie einen fertigen Satz. Parakeet TDT v3
(speech asr --timestamps) findet die Wortgrenze, und dort wird eine Pause eingesetzt. Grenzen: Die Stimme
ist synthetisch, und wer stockt, spricht das Wort vor der Pause anders als ein flüssiger Satz; die Prosodie
vor der Pause ist hier also die eines Satzes, der weitergeht, ohne Zögern. Für Smart Turn ist das ein
Anhaltspunkt, kein Ersatz für echte Aufnahmen.

Ein "|" im Satz ist eine Pause; die Zahl danach in Klammern ihre Länge in s, z. B. "Schalte das Licht im |0.8 Wohnzimmer an."
"""

from __future__ import annotations

import difflib
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import httpx
import numpy as np

from .audio import RATE, load_wav, pcm16

# (Art, Satz). Art: pause = Denkpause mitten im Satz; two = zwei Sätze mit Pause; control = ohne Pause.
SENTENCES = [
    ("pause", "Schalte das Licht im |0.8 Wohnzimmer an."),
    ("pause", "Stell die Heizung im Bad auf |0.9 zweiundzwanzig Grad."),
    ("pause", "Meine Telefonnummer ist null eins sieben drei |0.7 vier fünf sechs sieben acht."),
    ("pause", "Erinnere mich morgen um |1.0 sieben Uhr an den Zahnarzt."),
    ("pause", "Spiel Musik von |0.8 Pink Floyd im Wohnzimmer."),
    ("pause", "Was ist eigentlich der Unterschied zwischen |0.7 Strom und Spannung?"),
    ("pause", "Kannst du mir sagen, wann |0.6 der nächste Bus fährt?"),
    ("pause", "Mach die Rollläden |0.6 im Schlafzimmer |0.7 halb zu."),
    ("pause", "Setz Milch, Eier und |1.1 Butter auf die Einkaufsliste."),
    ("pause", "Wie wird das Wetter |0.5 am Wochenende in Hamburg?"),
    ("pause", "Schreib eine Nachricht an Peter, dass |0.9 ich heute später komme."),
    ("pause", "Stell einen Timer auf |1.2 zwölf Minuten."),
    ("pause", "Wie viel Strom hat die Solaranlage |0.6 heute erzeugt?"),
    ("pause", "Spiel das neue Album von |1.0 Coldplay in der Küche."),
    ("pause", "Die Postleitzahl ist zwei zwei |0.8 drei null eins."),
    ("pause", "Ich hätte gern, dass du |0.9 die Musik etwas leiser machst."),
    ("two", "Mach das Licht an. |0.8 Und die Musik bitte leiser."),
    ("two", "Danke. |0.7 Wie spät ist es eigentlich?"),
    ("two", "Nein, nicht im Bad. |0.9 Ich meine die Küche."),
    ("two", "Stopp. |0.6 Spiel lieber etwas Ruhiges."),
    ("control", "Licht aus."),
    ("control", "Wie spät ist es?"),
    ("control", "Nächster Titel."),
    ("control", "Mach das Licht im Wohnzimmer an."),
    ("control", "Wie wird das Wetter morgen?"),
    ("control", "Stell einen Timer auf zehn Minuten."),
    ("control", "Spiel Musik von Queen in der Küche."),
    ("control", "Was ist der Unterschied zwischen Strom und Spannung?"),
]

VOICES = ["ono_anna", "ryan"]
LEAD, TAIL = 0.6, 2.0
FADE = int(0.015 * RATE)


def parse(sentence: str) -> tuple[str, list[tuple[int, float]]]:
    """Text ohne Marken und die Pausen als (Anzahl Wörter davor, Länge)."""
    words, pauses = [], []
    for tok in sentence.split():
        m = re.fullmatch(r"\|([\d.]+)", tok)
        if m:
            pauses.append((len(words), float(m.group(1))))
        else:
            words.append(tok)
    return " ".join(words), pauses


def tts(client: httpx.Client, text: str, voice: str, seed: int) -> np.ndarray:
    r = client.post("/audio/speech", json={"model": client.get("/models").json()["data"][0]["id"],
                                           "input": text, "voice": voice, "response_format": "wav",
                                           "language": "de", "seed": seed})
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(r.content)
        f.flush()
        return load_wav(f.name)


def word_starts(path: Path) -> tuple[str, list[float]]:
    """Beginn jedes Worts (s) nach Parakeets Tokens: ein Wort beginnt mit einem Token mit Leerzeichen."""
    p = subprocess.run(["speech", "asr", "parakeet-tdt-0.6b-v3:q8_0", "--timestamps", "--format", "json",
                        "--language", "de", str(path)], capture_output=True, text=True, check=True)
    d = json.loads(p.stdout.splitlines()[0])
    starts = []
    for i, t in enumerate(d["tokens"]):
        if i == 0 or t["text"].startswith(" "):
            if t["text"].strip() and re.search(r"\w", t["text"]):
                starts.append(t["start"])
    return d["text"], starts


def norm_words(s: str) -> list[str]:
    return re.sub(r"[^\w]+", " ", s.lower()).split()


def build(out: Path, tts_url: str = "http://127.0.0.1:8093/v1", voices=VOICES, seed: int = 1):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    client = httpx.Client(base_url=tts_url, timeout=120)
    manifest = []
    for vi, voice in enumerate(voices):
        for si, (kind, sentence) in enumerate(SENTENCES):
            text, pauses = parse(sentence)
            name = f"{kind}-{si:02d}-{voice}.wav"
            want = norm_words(text)
            need = max((n for n, _ in pauses), default=0)  # Wörter bis zur letzten Pause müssen stimmen
            for attempt in range(4):
                x = tts(client, text, voice, seed + si + 100 * attempt)
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    with wave.open(f.name, "wb") as w:
                        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE), w.writeframes(pcm16(x))
                    heard, starts = word_starts(Path(f.name))
                got = norm_words(heard)
                if pauses:  # die Wörter vor der Pause gleich, und das Wort danach hat einen Beginn
                    ok = len(starts) > need and got[:need] == want[:need]
                else:  # ohne Pause genügt, dass es kein Kauderwelsch ist
                    ok = difflib.SequenceMatcher(None, " ".join(got), " ".join(want)).ratio() >= 0.7
                if ok:
                    break
                print(f"  {name}: Versuch {attempt + 1}, Parakeet hört «{heard}»")
            else:
                print(f"  {name}: übersprungen")
                continue
            parts, last = [], 0
            for nwords, secs in pauses:
                cut = int(starts[nwords] * RATE)
                seg = x[last:cut].copy()
                seg[-FADE:] *= np.linspace(1, 0, FADE)
                parts += [seg, np.zeros(int(secs * RATE), dtype=np.float32)]
                last = cut
            seg = x[last:].copy()
            if pauses:
                seg[:FADE] *= np.linspace(0, 1, FADE)
            parts.append(seg)
            y = np.concatenate([np.zeros(int(LEAD * RATE), np.float32), *parts,
                                np.zeros(int(TAIL * RATE), np.float32)])
            y = y + rng.normal(0, 10 ** (-60 / 20), len(y)).astype(np.float32)  # Raumrauschen -60 dBFS
            with wave.open(str(out / name), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE), w.writeframes(pcm16(y))
            manifest.append({"file": name, "text": text, "kind": kind, "voice": voice,
                             "pauses": [p[1] for p in pauses]})
            print(f"  {name}  {text}  Pausen {[p[1] for p in pauses]}")
    (out / "manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest))
    print(f"{len(manifest)} Dateien in {out}")
