"""turnbench: misst, wie früh eine Sprach-Pipeline antworten könnte.

  turnbench analyze DIR [--out runs/x.jsonl] [--limit N]   Pausen, Richter, spekulative Lesungen
  turnbench report runs/x.jsonl                            Tabelle der Strategien
  turnbench realtime DIR                                   speech.cpp /v1/realtime in Echtzeit messen
  turnbench wyoming DIR URI...                             Wyoming-STT wie HA, AudioStop → Transcript
  turnbench synth [--out data/synthetic]                   synthetische Sätze mit Denkpausen
  turnbench fetch --ha URL --node NAME                     Turn-Aufnahmen eines techo5-Satelliten holen
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="turnbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="Pausen finden und an jeder Richter und Lesung laufen lassen")
    a.add_argument("dataset", type=Path)
    a.add_argument("--out", type=Path)
    a.add_argument("--limit", type=int)
    a.add_argument("--seed", type=int, default=1, help="Auswahl bei --limit")
    a.add_argument("--asr-url", default="http://127.0.0.1:8095/v1")
    a.add_argument("--asr-language")
    a.add_argument("--judge-url", default="http://127.0.0.1:4321/v1")
    a.add_argument("--no-judge", action="store_true")
    a.add_argument("--smart-turn", type=Path)

    r = sub.add_parser("report", help="Strategien aus einem analyze-Lauf vergleichen")
    r.add_argument("results", type=Path)
    r.add_argument("--fallback", type=float, default=1.5)

    rt = sub.add_parser("realtime", help="Aufnahmen in Echtzeit an /v1/realtime streamen")
    rt.add_argument("dataset", type=Path)
    rt.add_argument("--url", default="ws://127.0.0.1:8095/v1/realtime")
    rt.add_argument("--silence-ms", type=int, default=500)
    rt.add_argument("--limit", type=int)
    rt.add_argument("--seed", type=int, default=1)
    rt.add_argument("--speed", type=float, default=1.0, help=">1 streamt schneller als Echtzeit")
    rt.add_argument("--out", type=Path)

    w = sub.add_parser("wyoming", help="Aufnahmen wie HA an Wyoming-STT-Server, AudioStop → Transcript")
    w.add_argument("dataset", type=Path)
    w.add_argument("uris", nargs="+", help="z. B. tcp://127.0.0.1:10409 tcp://127.0.0.1:10410")
    w.add_argument("--limit", type=int)
    w.add_argument("--seed", type=int, default=1)
    w.add_argument("--speed", type=float, default=1.0)
    w.add_argument("--out", type=Path)

    sy = sub.add_parser("synth", help="synthetische Anfragen mit Denkpausen (Qwen3-TTS + Parakeet)")
    sy.add_argument("--out", type=Path, default=Path("data/synthetic"))
    sy.add_argument("--tts-url", default="http://127.0.0.1:8093/v1")

    f = sub.add_parser("fetch", help="Turn-Aufnahmen eines techo5-Satelliten über HA holen")
    f.add_argument("--ha", required=True, help="z. B. http://homeassistant.local:8123")
    f.add_argument("--token", help="Long-lived token; sonst $HA_TOKEN")
    f.add_argument("--node", required=True, help="ESPHome-Knoten, z. B. office (esphome.office_turn_audio)")
    f.add_argument("--dest", type=Path, default=Path("data/device"))

    args = ap.parse_args(argv)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")

    if args.cmd == "analyze":
        from .judges import DEFAULT_SMART_TURN, Asr, SmartTurn, TextJudge
        from .offline import analyze, load_dataset, read_results, report

        items = load_dataset(args.dataset)
        if args.limit:
            items = sorted(random.Random(args.seed).sample(items, min(args.limit, len(items))))
        out = args.out or Path("runs") / f"analyze-{stamp}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        asr = Asr(args.asr_url, language=args.asr_language)
        smart = SmartTurn(args.smart_turn or DEFAULT_SMART_TURN)
        judge = None if args.no_judge else TextJudge(args.judge_url)
        print(f"{len(items)} Aufnahmen, ASR {asr.model}, Smart Turn {smart.model}, "
              f"Richter {judge.model if judge else '-'} → {out}")
        analyze(items, out, asr, smart, judge)
        report(read_results(out))
    elif args.cmd == "report":
        from .offline import read_results, report

        report(read_results(args.results), fallback=args.fallback)
    elif args.cmd == "realtime":
        from .offline import load_dataset
        from .realtime import run

        items = load_dataset(args.dataset)
        if args.limit:
            items = sorted(random.Random(args.seed).sample(items, min(args.limit, len(items))))
        out = args.out or Path("runs") / f"realtime-{stamp}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        run(items, args.url, out, silence_ms=args.silence_ms, speed=args.speed)
    elif args.cmd == "wyoming":
        from .offline import load_dataset
        from .wyo import run as run_wyoming

        items = load_dataset(args.dataset)
        if args.limit:
            items = sorted(random.Random(args.seed).sample(items, min(args.limit, len(items))))
        out = args.out or Path("runs") / f"wyoming-{stamp}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        run_wyoming(items, args.uris, out, speed=args.speed)
    elif args.cmd == "synth":
        from .synth import build

        build(args.out, args.tts_url)
    elif args.cmd == "fetch":
        from .fetch import fetch

        fetch(args.ha, args.token, args.node, args.dest)


if __name__ == "__main__":
    main()
