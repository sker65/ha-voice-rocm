"""Turn-Aufnahmen eines techo5-Satelliten über Home Assistant holen.

Auf dem Gerät "Recordings kept" (Nummer je Assistent, 0–10) hochsetzen. Dann hält es die letzten Turns
genau so, wie sie an STT gingen. Abgerufen wird über die ESPHome-Actions esphome.<node>_recordings und
esphome.<node>_turn_audio (seitenweise base64-WAV), per HA-REST mit ?return_response.
Geholte Turns landen als <id>.wav in DEST; schon vorhandene werden übersprungen, daher lohnt es sich,
fetch regelmäßig laufen zu lassen, bevor das Gerät die ältesten verwirft.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import httpx


def _call(c: httpx.Client, node: str, action: str, data: dict) -> dict:
    r = c.post(f"/api/services/esphome/{node}_{action}?return_response", json=data)
    r.raise_for_status()
    return r.json()["service_response"]


def fetch(ha: str, token: str | None, node: str, dest: Path):
    token = token or os.environ.get("HA_TOKEN")
    if not token:
        raise SystemExit("Kein Token: --token oder HA_TOKEN")
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "manifest.jsonl"
    with httpx.Client(base_url=ha.rstrip("/"), headers={"Authorization": f"Bearer {token}"}, timeout=30) as c:
        ids = _call(c, node, "recordings", {}).get("ids", [])
        print(f"{node}: {len(ids)} Turns auf dem Gerät")
        for tid in ids:
            out = dest / f"{node}-{tid}.wav"
            if out.exists():
                continue
            first = _call(c, node, "turn_audio", {"id": tid, "page": 0})
            parts = [base64.b64decode(first["data"])]
            for p in range(1, first.get("pages", 1)):
                parts.append(base64.b64decode(_call(c, node, "turn_audio", {"id": tid, "page": p})["data"]))
            out.write_bytes(b"".join(parts))
            with manifest.open("a") as fh:
                fh.write(json.dumps({"file": out.name, "node": node, "id": tid, "text": ""}) + "\n")
            print(f"  {out.name}")
