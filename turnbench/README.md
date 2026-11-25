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

## Synthetische Denkpausen (25.11.2026, `turnbench synth`, 56 Sätze)

Qwen3-TTS (ono_anna, ryan) spricht jeden Satz am Stück; an der Wortgrenze (Parakeet TDT v3, `--timestamps`)
wird eine Pause von 0,5–1,2 s eingesetzt. 32 Sätze mit Denkpause, 8 mit zwei Sätzen, 16 ohne Pause.

| Strategie | Wartezeit p50 | verfrüht |
|---|---|---|
| Stille 700 ms | 0,70 s | 23 |
| Stille 1000 ms | 1,00 s | 8 |
| Stille 1250 ms (HA relaxed) | 1,25 s | 1 |
| adaptiv: Smart Turn fertig 0,8 s, sonst 2,0 s | 0,80 s | 10 |
| Smart Turn ≥0,9, sonst 1,5 s | 1,50 s | 7 |

- Smart Turn erkennt das Ende der synthetischen Stimmen schlecht (31/56; echt 217/241): Für Smart Turn sind diese
  Sätze nur ein Anhaltspunkt.
- Der Text-Richter hält 18 von 35 Denkpausen für fertig: Qwen3-ASR setzt an der Pause einen Punkt
  („Stell einen Timer auf.“). Ohne Satzzeichen am Ende wird das besser (26/35 unfertig), aber echte Enden fallen
  von 192/239 auf 119/239: kein Gewinn.
- Die Lesung 200 ms nach dem letzten Wort war in 53/56 der Endtext.
