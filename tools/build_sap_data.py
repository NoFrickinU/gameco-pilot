#!/usr/bin/env python3
"""
Rebuilds games/sap_data/{pets,foods}.json from data extracted directly from the
Super Auto Pets game files (github.com/seriaati/sap-wiki). Re-run after a game patch:
    py tools/build_sap_data.py
"""
import json
import re
import urllib.request
from pathlib import Path

SRC = "https://raw.githubusercontent.com/seriaati/sap-wiki/HEAD/dumper/output/{}.json"
OUT = Path(__file__).resolve().parent.parent / "games" / "sap_data"

ICON = re.compile(r"\{(\w+?)Icon\}\s*")
LINK = re.compile(r"\[\[([^|\]]+)(?:\|[^\]]*)?\]\]")


def clean(text: str) -> str:
    text = LINK.sub(r"\1", text or "")
    text = ICON.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch(name: str) -> dict:
    with urllib.request.urlopen(SRC.format(name), timeout=30) as r:
        return json.load(r)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pets = {}
    for key, v in fetch("pets").items():
        if not v.get("active"):
            continue
        pets[v["name"]] = {
            "key": key,
            "tier": v["tier"],
            "attack": v["attack"],
            "health": v["health"],
            "rollable": v.get("rollable", False),
            "trigger": clean(v.get("trigger", "")),
            "abilities": [clean(v.get(f"ability{i}", "")) for i in (1, 2, 3)],
            "image": v.get("image", ""),
        }
    foods = {}
    for key, v in fetch("foods").items():
        if not v.get("active"):
            continue
        foods[v["name"]] = {
            "key": key,
            "tier": v["tier"],
            "cost": v.get("cost", 3),
            "rollable": v.get("rollable", False),
            "ability": clean(v.get("ability", "")),
            "image": v.get("image", ""),
        }
    (OUT / "pets.json").write_text(json.dumps(pets, indent=0), encoding="utf-8")
    (OUT / "foods.json").write_text(json.dumps(foods, indent=0), encoding="utf-8")
    print(f"Wrote {len(pets)} pets, {len(foods)} foods to {OUT}")


if __name__ == "__main__":
    main()
