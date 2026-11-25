# turnbench

Misst an echten Aufnahmen, wie früh eine Sprach-Pipeline antworten könnte: Turn-Ende vorhersagen statt auf
x ms Stille warten, und die Erkennung bzw. die LLM-Inferenz spekulativ starten.

## Voraussetzungen

- `speech` 0.11.2 (Vulkan) unter `~/.local/bin/speech`, Release-Archiv mit SHA256SUMS geprüft
- ein Server mit ASR und VAD, getrennt von den Diensten:
  `speech serve qwen3-asr-1.7b silero-vad --host 127.0.0.1 --port 8095 --device gpu`
- Smart Turn v3.2 (pipecat-ai/smart-turn-v3, BSD-2) in `models/smart-turn-v3.2-cpu.onnx`
- Text-Richter: OpenAI-kompatibles LLM, standardmäßig der llama-service auf :4321

## Befehle

```sh
uv run turnbench analyze ../speechcpp-asr-recordings            # Pausen, Richter, spekulative Lesungen
uv run turnbench report runs/analyze-all-1.jsonl                # Strategien vergleichen
uv run turnbench realtime ../speechcpp-asr-recordings --limit 40 # speech.cpp /v1/realtime in Echtzeit
HA_TOKEN=… uv run turnbench fetch --ha http://ha:8123 --node kueche  # techo5-Turns holen (ungetestet)
uv run turnbench analyze data/device
```

Ein Datensatz ist ein Verzeichnis mit WAVs und `transcripts.tsv` (Shim), `manifest.jsonl` (fetch) oder nichts.

## Wie gemessen wird

- `true_end`: Ende der letzten Sprachregion (Silero, 100 ms Mindeststille).
- `file_end`: Ende der Aufnahme = wann der Turn heute endet (Satellit oder HA).
- An jedem Regionsende + 200 ms: Smart Turn auf dem Audio bis dahin, eine Lesung (ASR) des Audios bis
  dahin, der Text-Richter auf dieser Lesung. Daraus werden Endpoint-Strategien simuliert.
- „verfrüht“ zählt jede Pause, nach der noch gesprochen wurde, auch Weckwort-Reste vor der Anfrage.

## Erster Lauf (25.11.2026, 241 Aufnahmen mit Sprache von 288)

| | p50 | p90 |
|---|---|---|
| Warten heute nach dem letzten Wort | 0,42 s | 1,55 s |
| bis das LLM heute den Text hat (Endpoint + STT) | 0,87 s | 1,96 s |
| /v1/realtime 0.11.2: Endtext nach dem letzten Wort (500 ms Stille) | 0,49 s | 0,54 s |
| spekulative Lesung 200 ms nach dem letzten Wort fertig | 0,56 s | 0,82 s |

- Lesung 200 ms nach dem letzten Wort = Endtext: 215/241 (89 %).
- Smart Turn: 58 ms je Aufruf, erkennt das Ende in 217/241, hält aber 16 von 18 echten Denkpausen für das
  Ende (7 davon Ziffernfolgen wie Telefonnummern).
- Text-Richter (Qwen3-30B-A3B): 160 ms je Aufruf, Ende 192/241, 11 von 18 Denkpausen falsch.
- 46 Aufnahmen ohne Sprache laut Silero (meist leeres Transkript, aber auch 3 echte leise Anfragen).
