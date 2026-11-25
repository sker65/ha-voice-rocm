# Side-Channel des ASR-Shims: was gerade gesagt wird

Der Qwen3-ASR-Shim (`speechcpp-asr`, Wyoming auf 10309) sieht das Audio jedes Turns, während Home Assistant es
streamt. Mit `ASR_SPECULATE=1` hört Silero VAD mit, liest das Audio an jeder Pause schon (`reading`) und bewertet
mit Smart Turn v3.2, ob die Äußerung fertig klingt (`complete`). Der Side-Channel gibt das nach außen, damit ein
Agent wie Mira seine Antwort beginnen kann, bevor HA ihn mit dem Transkript aufruft.

```
Satellit ─audio→ HA ─audio→ speaker-id (10320) ─audio→ Shim (10309) ─→ speech serve (8094)
                                                        │
                                                        └─ HTTP 10312: /api/events, /api/now, /api/turns
```

## Endpunkte (Port 10312, ohne Authentifizierung, nur im LAN)

| | |
|---|---|
| `GET /api/events` | Server-Sent Events, siehe unten; alle 15 s ein Kommentar `: ping` |
| `GET /api/now` | der letzte Turn als JSON, `null` vor dem ersten |
| `GET /api/turns` | die letzten 20 Turns, neuester zuerst |

## Events

Jedes Event trägt `turn` (ID des Turns im Shim) und `t` (Unix-Zeit in s, beim Senden). `at_s` und `audio_s` sind
Sekunden ab Beginn des Turn-Audios.

| Event | Daten | Wann |
|---|---|---|
| `turn.started` | – | AudioStart: HA öffnet einen Turn (kurz nach dem Weckwort) |
| `speech.started` | `at_s` | Silero hört Sprache, auch nach einer Pause wieder |
| `speech.paused` | `at_s` (Ende der Sprache), `complete` | 200 ms Stille nach Sprache, sobald Smart Turn geurteilt hat (~60 ms) |
| `reading` | `rev`, `text`, `audio_s`, `complete`, `took_s` | die Lesung des Audios bis `audio_s` ist fertig |
| `reading.stale` | `rev` | nach der Lesung `rev` wurde weitergesprochen: sie gilt nicht mehr |
| `turn.final` | `text`, `source`, `rev`, `stop_to_text_s` | AudioStop: das Transkript, das jetzt an HA geht. `source` ist `speculative` (Text der Lesung `rev`) oder `fresh` (neu gelesen) |

`complete` ist die Wahrscheinlichkeit von Smart Turn, dass die Äußerung fertig ist (0..1), `null` ohne Smart Turn.
Ein `reading` folgt höchstens einmal je `rev`; nach `reading.stale` kommt für dieselbe `rev` keins mehr.

Beispiel, stockend gesprochen (aus `turnbench synth`):

```
event: turn.started    {"turn": "06deba79e74c", "t": 1795621249.404}
event: speech.started  {"turn": "06deba79e74c", "t": 1795621250.109, "at_s": 0.768}
event: speech.paused   {"turn": "06deba79e74c", "t": 1795621251.686, "at_s": 1.984, "complete": 0.177}
event: reading         {"turn": "06deba79e74c", "t": 1795621251.887, "rev": 1, "text": "Schalte das Licht im.", "audio_s": 2.176, "complete": 0.177, "took_s": 0.37}
event: speech.started  {"turn": "06deba79e74c", "t": 1795621252.093, "at_s": 2.72}
event: reading.stale   {"turn": "06deba79e74c", "t": 1795621252.093, "rev": 1}
event: speech.paused   {"turn": "06deba79e74c", "t": 1795621253.39, "at_s": 3.776, "complete": 0.009}
event: reading         {"turn": "06deba79e74c", "t": 1795621253.739, "rev": 2, "text": "Schalte das Licht im Wohnzimmer an.", "audio_s": 3.968, "complete": 0.009, "took_s": 0.43}
event: turn.final      {"turn": "06deba79e74c", "t": 1795621255.164, "text": "Schalte das Licht im Wohnzimmer an.", "source": "speculative", "rev": 2, "stop_to_text_s": 0.0}
```

(`complete` 0,009 am echten Ende: Smart Turn erkennt das Ende der synthetischen Stimme schlecht, 31 von 56; bei
echten Aufnahmen 217 von 241.)

## Wie ein Agent es nutzt

Verbindlich ist nur der Aufruf durch HA (bei Mira `POST /v1/conversation` über die Integration). HA kann einen Turn
auch selbst erledigen (lokale Intents) oder verwerfen; alles davor ist Spekulation.

1. `reading` mit `complete` über einer Schwelle: einen spekulativen Lauf mit `text` starten. Nur lesende Tools
   ausführen; schreibende (schalten, senden, kaufen) nur vormerken. Die Antwort puffern, nicht sprechen.
2. `reading.stale` für die `rev` des Laufs: abbrechen.
3. `turn.final`: Der Text steht. Gibt es keinen Lauf mit diesem Text, jetzt einen starten.
4. Aufruf durch HA mit Text X: Lauf mit gleichem Text (normalisiert: Kleinschreibung, Satzzeichen, Leerraum)
   der letzten ~10 s suchen. Passt er, vorgemerkte Aktionen ausführen und die gepufferte Antwort sofort
   streamen; sonst verwerfen und normal rechnen.

**Zuordnung.** Der Shim kennt den Satelliten nicht (Wyoming von HA trägt keine Geräte-ID), und HA reicht die
Turn-ID des Shims nicht weiter. Zugeordnet wird wie bei speaker-id (`/api/match?text=…&within=…`) über Text und
Zeit. Zwei Satelliten mit demselben Satz zur selben Zeit sind der Fall, in dem das versagt.

**Wie oft der Text stimmt.** Auf 241 echten Turns war die Lesung 200 ms nach dem letzten Wort in 89 % der Endtext
(`turnbench analyze`). Die übrigen unterscheiden sich meist wie zwei Erkennungen desselben Audios
(„16 Uhr“ / „sechzehn Uhr“): normalisiert vergleichen, bei Abweichung neu rechnen.

**Was es spart.** Ab dem letzten Wort hat ein Agent den Text heute nach Turn-Ende + STT (p50 0,87 s, p90 1,96 s
auf den echten Turns); über `reading` nach ~0,5–0,7 s, unabhängig davon, wie lange Satellit oder HA noch auf
Stille warten. Mit Gemini Flash Lite verdeckt das auch die Netzlatenz bis zum ersten Token.

## Einstellungen (`.env` / `docker-compose.speechcpp-asr.yml`)

| | |
|---|---|
| `ASR_SPECULATE=1` | Silero, Lesungen, Events; `0` = Shim wie früher, der Side-Channel zeigt dann nur leere Turns |
| `ASR_SMART_TURN=1` | Smart Turn an jeder Pause (Standard an); `0` = `complete` ist `null` |
| `ASR_PAUSE_MS=200` | Stille nach Sprache, nach der gelesen wird |
| `ASR_SIDE_CHANNEL=0.0.0.0:10312` | Adresse des Side-Channels |
