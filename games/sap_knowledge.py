"""Ground-truth Super Auto Pets knowledge: game-file data + verified core rules.
Everything the coach is told about pets/food comes from here, never from the model's memory."""
import difflib
import json
from pathlib import Path
from typing import Dict, List, Optional

DATA = Path(__file__).resolve().parent / "sap_data"

CORE_RULES = """SUPER AUTO PETS CORE RULES (authoritative):
- Team of up to 5 pets. On the shop screen the RIGHTMOST pet is the FRONT and fights first.
- You get 10 gold every turn; unspent gold does not carry over. Pets cost 3 gold, a roll costs 1, food costs listed below. Selling a pet refunds gold equal to its level.
- Shop tier = ceil(turn / 2), max 6 (Tier 2 on turn 3, Tier 3 on turn 5 ... Tier 6 on turn 11).
- Combine two copies of the same pet to give it experience: Level 2 needs 3 copies total, Level 3 needs 6. Combining keeps the higher attack and higher health and adds +1/+1.
- When a pet reaches Level 2 or 3, a bonus pet from one tier above the current shop tier is added to the shop (if below tier 6).
- Freezing keeps a shop item through rolls and into next turn.
- Battle: the two front pets hit each other at the same time for their attack; a pet at 0 health faints and the next one steps up. Abilities trigger as written below.
- Pet ability strength depends on its level (L1/L2/L3)."""


class SAPKnowledge:
    def __init__(self, pack: str = "turtle"):
        self.pets: Dict[str, dict] = json.loads((DATA / "pets.json").read_text(encoding="utf-8"))
        self.foods: Dict[str, dict] = json.loads((DATA / "foods.json").read_text(encoding="utf-8"))
        packs = json.loads((DATA / "packs.json").read_text(encoding="utf-8"))
        if pack not in packs:
            raise ValueError(f"Unknown pack '{pack}'. Known: {[k for k in packs if not k.startswith('_')]}")
        p = packs[pack]
        self.pack = pack
        self.pack_pets = {int(t): names for t, names in p["pets"].items()}
        self.pack_foods = {int(t): names for t, names in p["foods"].items()}
        self.food_aliases = p.get("food_aliases", {})
        self.pet_names = [n for t in sorted(self.pack_pets) for n in self.pack_pets[t]]
        self.food_names = [n for t in sorted(self.pack_foods) for n in self.pack_foods[t]]

    # ---------- tier math ----------
    @staticmethod
    def shop_tier(turn: int) -> int:
        return max(1, min(6, (turn + 1) // 2))

    def tier_outlook(self, turn: int) -> str:
        tier = self.shop_tier(turn)
        if tier >= 6:
            return "Shop is at max Tier 6."
        until = 2 if turn % 2 == 1 else 1
        return f"Shop Tier {tier}; Tier {tier + 1} unlocks in {until} turn(s) (turn {turn + until})."

    # ---------- name resolution ----------
    def resolve_pet(self, name: str) -> Optional[str]:
        if not name or name.lower() in ("empty", "unknown", "none"):
            return None
        if name in self.pets:
            return name
        m = difflib.get_close_matches(name, self.pet_names, n=1, cutoff=0.75)
        return m[0] if m else None

    def resolve_food(self, name: str) -> Optional[str]:
        if not name or name.lower() in ("empty", "unknown", "none"):
            return None
        name = self.food_aliases.get(name, name)
        if name in self.foods:
            return name
        m = difflib.get_close_matches(name, self.food_names, n=1, cutoff=0.75)
        return m[0] if m else None

    def pet_tier(self, name: str) -> int:
        return self.pets[name]["tier"] if name in self.pets else 0

    # ---------- prompt snippets ----------
    def pet_line(self, name: str, level: int) -> str:
        p = self.pets[name]
        lvl = max(1, min(3, level))
        return f"{name} (T{p['tier']}, base {p['attack']}/{p['health']}) — {p['trigger']}: {p['abilities'][lvl - 1]}"

    def food_line(self, name: str) -> str:
        f = self.foods[name]
        return f"{name} ({f['cost']}g): {f['ability']}"
