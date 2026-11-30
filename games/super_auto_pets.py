"""Super Auto Pets co-pilot.

Pipeline per settled frame:
  1. Vision model reads the board into a strict schema whose pet/food fields are ENUMS of the
     real pack roster, so it cannot invent pets.
  2. Code validates the read (tier limits, turn continuity, number ranges) and keeps run state
     on disk, so you can start or restart the co-pilot mid-run.
  3. Code computes hard facts (tier outlook, merges, gold math) and looks up each visible pet's
     REAL ability from game-file data.
  4. The strategy model only reasons over those facts.
"""
import json
import time
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field
from rich.console import Console

from core.models import FrameContext, CoachAdvice
from core.ollama_client import OllamaRouter
from games.base import BaseGamePlugin
from games.sap_knowledge import SAPKnowledge, CORE_RULES

console = Console()
STATE_FILE = Path(__file__).resolve().parent.parent / "state" / "sap_run.json"
RESUME_WINDOW_SEC = 45 * 60


def _i(v, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


class SAPAdvice(BaseModel):
    analysis: str = Field(description="2-3 sentences of reasoning using ONLY the given facts")
    headline: str = Field(description="One-line top priority this turn")
    recommended_actions: List[str] = Field(description="Ordered concrete actions, e.g. 'Buy shop Otter (slot 2)'")
    upcoming_forecast: str
    confidence: str = Field(description="low / medium / high")


class SuperAutoPetsPlugin(BaseGamePlugin):
    name = "Super Auto Pets"

    def __init__(self, pack: str = "turtle"):
        self.kb = SAPKnowledge(pack)
        self.reset_state()
        self._load_state()

    # ------------------------------------------------------------------ state
    def reset_state(self) -> None:
        self.turn: Optional[int] = None
        self._pending_turn: Optional[int] = None
        self.last_board: Optional[dict] = None
        self.history: List[str] = []

    def _save_state(self) -> None:
        STATE_FILE.parent.mkdir(exist_ok=True)
        STATE_FILE.write_text(json.dumps({
            "saved_at": time.time(), "pack": self.kb.pack, "turn": self.turn,
            "last_board": self.last_board, "history": self.history,
        }), encoding="utf-8")

    def _load_state(self) -> None:
        try:
            d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if d.get("pack") == self.kb.pack and time.time() - d.get("saved_at", 0) < RESUME_WINDOW_SEC:
            self.turn, self.last_board, self.history = d.get("turn"), d.get("last_board"), d.get("history", [])
            console.print(f"[dim]Resumed saved run at turn {self.turn}.[/]")

    # ------------------------------------------------------------------ vision
    def _vision_schema(self) -> dict:
        pet_enum = ["Empty", "Unknown"] + self.kb.pet_names
        food_enum = ["Empty", "Unknown"] + self.kb.food_names
        stat = {"type": "integer"}
        return {
            "type": "object",
            "properties": {
                "phase": {"type": "string", "enum": ["shop", "battle", "other"]},
                "turn": stat, "gold": stat, "lives": stat, "trophies": stat,
                "squad": {"type": "array", "maxItems": 5, "items": {
                    "type": "object",
                    "properties": {"pet": {"type": "string", "enum": pet_enum},
                                   "attack": stat, "health": stat, "level": stat},
                    "required": ["pet", "attack", "health", "level"]}},
                "shop_pets": {"type": "array", "maxItems": 7, "items": {
                    "type": "object",
                    "properties": {"pet": {"type": "string", "enum": pet_enum},
                                   "attack": stat, "health": stat, "frozen": {"type": "boolean"}},
                    "required": ["pet", "attack", "health", "frozen"]}},
                "shop_food": {"type": "array", "maxItems": 3, "items": {
                    "type": "object",
                    "properties": {"food": {"type": "string", "enum": food_enum},
                                   "frozen": {"type": "boolean"}},
                    "required": ["food", "frozen"]}},
            },
            "required": ["phase", "turn", "gold", "lives", "trophies", "squad", "shop_pets", "shop_food"],
        }

    VISION_SYSTEM = (
        "You read Super Auto Pets screenshots into JSON. Be literal: report only what is visible.\n"
        "SHOP screen: HUD at the top (gold, lives, turn number, trophies), your team row of 5 slots in the "
        "upper-middle, the shop row below it (pets on the left, food on the right), and Roll / End Turn buttons "
        "at the bottom. BATTLE screen: two teams facing each other in one row, no Roll/End Turn buttons.\n"
        "Each pet shows attack (left number) and health (right number) under its sprite, and a level badge.\n"
        "List team slots LEFT to RIGHT including empty slots as 'Empty'. Frozen shop items have an icy blue overlay.\n"
        "Pets and foods are cartoon animals/foods: pick the closest name from the allowed list. "
        "If you are not sure which animal it is, answer 'Unknown' rather than guessing."
    )

    async def _read_board(self, frame: FrameContext, cfg: dict) -> dict:
        hint = f" The previous turn was {self.turn}." if self.turn else ""
        return await self.router.generate_json(
            model=cfg["vision_model"],
            system_prompt=self.VISION_SYSTEM,
            user_prompt="Read this screen." + hint,
            json_schema=self._vision_schema(),
            images=[frame.raw_image_bytes],
            temperature=0.0,
        )

    # ------------------------------------------------------------------ validation
    def _accept_turn(self, read_turn: int) -> Optional[int]:
        """Turn only moves forward by 0 or 1. Any other jump must be read twice in a row."""
        if not 1 <= read_turn <= 40:
            return self.turn
        if self.turn is None or read_turn in (self.turn, self.turn + 1):
            self._pending_turn = None
            return read_turn
        if self._pending_turn == read_turn:          # confirmed twice -> new run or missed turns
            self._pending_turn = None
            if read_turn < self.turn:
                console.print("[yellow]Turn went backwards twice — treating as a new run.[/]")
                self.reset_state()
            return read_turn
        self._pending_turn = read_turn
        return self.turn

    def _clean_board(self, raw: dict, turn: int) -> dict:
        max_tier = min(6, self.kb.shop_tier(turn) + 1)   # level-up bonus pets can be one tier higher
        notes = []

        def fix_pet(slot: dict, where: str) -> dict:
            name = self.kb.resolve_pet(slot.get("pet", ""))
            if name and self.kb.pet_tier(name) > max_tier:
                notes.append(f"{where}: read '{name}' (T{self.kb.pet_tier(name)}) impossible on turn {turn}")
                name = None
                slot["pet"] = "Unknown"
            out = {"pet": name or slot.get("pet", "Unknown"), "known": bool(name),
                   "attack": max(0, min(99, _i(slot.get("attack", 0)))),
                   "health": max(0, min(99, _i(slot.get("health", 0))))}
            if "level" in slot:
                out["level"] = max(1, min(3, _i(slot.get("level", 1))))
            if "frozen" in slot:
                out["frozen"] = bool(slot["frozen"])
            return out

        squad = [fix_pet(s, f"team slot {i+1}") for i, s in enumerate(raw.get("squad", [])[:5])]
        shop = [fix_pet(s, f"shop slot {i+1}") for i, s in enumerate(raw.get("shop_pets", [])[:7])
                if s.get("pet") != "Empty"]
        food = []
        for s in raw.get("shop_food", [])[:3]:
            n = self.kb.resolve_food(s.get("food", ""))
            if s.get("food") == "Empty":
                continue
            food.append({"food": n or "Unknown", "known": bool(n), "frozen": bool(s.get("frozen"))})
        return {
            "turn": turn,
            "gold": max(0, min(50, _i(raw.get("gold", 0)))),
            "lives": max(0, min(10, _i(raw.get("lives", 0)))),
            "trophies": max(0, min(10, _i(raw.get("trophies", 0)))),
            "squad": squad, "shop_pets": shop, "shop_food": food, "read_notes": notes,
        }

    # ------------------------------------------------------------------ facts
    def _facts(self, b: dict) -> List[str]:
        facts = [self.kb.tier_outlook(b["turn"])]
        team = [s for s in b["squad"] if s["pet"] != "Empty"]
        empty = 5 - len(team)
        facts.append(f"Gold {b['gold']}: enough for {b['gold'] // 3} pet/food buys or {b['gold']} rolls. "
                     f"{empty} empty team slot(s)" + (" — buying a new (non-merging) pet requires selling one first." if empty == 0 else "."))
        if team:
            front = [s for s in b["squad"] if s["pet"] != "Empty"][-1]
            facts.append(f"Front pet (fights first): {front['pet']} {front['attack']}/{front['health']}.")
        names = [s["pet"] for s in team if s["known"]]
        for i, sp in enumerate(b["shop_pets"], 1):
            if sp["known"] and sp["pet"] in names:
                lv = next(s.get("level", 1) for s in team if s["pet"] == sp["pet"])
                facts.append(f"Shop slot {i} {sp['pet']} can combine with your {sp['pet']} (L{lv}) for +1 exp.")
        dups = {n for n in names if names.count(n) > 1}
        for n in dups:
            facts.append(f"You have two+ {n} on the team — they can be combined to free a slot and gain exp.")
        unknown = sum(not s["known"] for s in team) + sum(not s["known"] for s in b["shop_pets"])
        if unknown:
            facts.append(f"{unknown} pet(s) could not be identified; do not assume what they are.")
        return facts

    def _ability_block(self, b: dict) -> str:
        lines, seen = [], set()
        for s in b["squad"]:
            if s["known"] and (s["pet"], s.get("level", 1)) not in seen:
                seen.add((s["pet"], s.get("level", 1)))
                lines.append(f"[team L{s.get('level', 1)}] " + self.kb.pet_line(s["pet"], s.get("level", 1)))
        for s in b["shop_pets"]:
            if s["known"] and (s["pet"], 1) not in seen:
                seen.add((s["pet"], 1))
                lines.append("[shop L1] " + self.kb.pet_line(s["pet"], 1))
        for f in b["shop_food"]:
            if f["known"]:
                lines.append("[food] " + self.kb.food_line(f["food"]))
        return "\n".join(lines) or "(none identified)"

    @staticmethod
    def _fmt_board(b: dict) -> str:
        sq = " | ".join("—" if s["pet"] == "Empty" else f"{s['pet']} {s['attack']}/{s['health']} L{s.get('level', 1)}"
                        for s in b["squad"]) or "(empty)"
        sh = " | ".join(f"{s['pet']} {s['attack']}/{s['health']}" + (" ❄" if s.get("frozen") else "")
                        for s in b["shop_pets"]) or "(none)"
        fd = " | ".join(f["food"] + (" ❄" if f["frozen"] else "") for f in b["shop_food"]) or "(none)"
        return f"Team (back→FRONT): {sq}\nShop pets: {sh}\nShop food: {fd}"

    def _infer_action(self, b: dict) -> str:
        p = self.last_board
        if p is None or p["turn"] != b["turn"]:
            return f"Started turn {b['turn']} shop"
        dg = p["gold"] - b["gold"]
        team_changed = [s["pet"] for s in p["squad"]] != [s["pet"] for s in b["squad"]]
        if dg == 1 and not team_changed:
            return "Rolled"
        if dg >= 3 and team_changed:
            return "Bought/combined a pet"
        if dg > 0:
            return f"Spent {dg}g"
        if dg < 0:
            return f"Sold a pet (+{-dg}g)"
        if team_changed:
            return "Reordered team"
        return ""

    # ------------------------------------------------------------------ main
    async def analyze_frame(self, frame: FrameContext, router: OllamaRouter, cfg: dict) -> Optional[CoachAdvice]:
        self.router = router
        raw = await self._read_board(frame, cfg)
        if raw.get("phase") != "shop":
            console.print(f"[dim]Skipped: phase '{raw.get('phase')}' (waiting for shop)[/]")
            self.status_msg = f"Saw '{raw.get('phase')}' screen - waiting for the shop"
            return None

        turn = self._accept_turn(_i(raw.get("turn", 0)))
        if turn is None:
            console.print("[yellow]Couldn't read the turn number yet — waiting for a clearer frame.[/]")
            self.status_msg = "Shop seen but couldn't read the turn number - retrying"
            return None
        board = self._clean_board(raw, turn)

        action = self._infer_action(board)
        if action:
            self.history.append(f"T{turn}: {action}")
            self.history = self.history[-10:]
        self.turn, self.last_board = turn, board
        self._save_state()

        console.print(f"[dim]Read → Turn {turn} | {board['gold']}g | {board['lives']} lives | "
                      f"{board['trophies']} trophies\n{self._fmt_board(board)}[/]")
        for n in board["read_notes"]:
            console.print(f"[yellow]Corrected misread:[/] {n}")

        coach_system = (
            "You are a Super Auto Pets coach. Base every claim ONLY on the rules, facts and ability texts provided. "
            "Never describe an ability that is not listed. Never invent pets. Unknown pets are unknown. "
            "Recommend concrete actions that fit the available gold (buys, combines, sells, rolls, freezes, team order)."
        )
        coach_prompt = (
            f"{CORE_RULES}\n\nBOARD (turn {turn}, {board['gold']} gold, {board['lives']} lives, "
            f"{board['trophies']}/10 trophies):\n{self._fmt_board(board)}\n\n"
            "FACTS (computed, trust these):\n- " + "\n- ".join(self._facts(board)) +
            f"\n\nABILITIES OF VISIBLE PETS/FOOD (from game files):\n{self._ability_block(board)}\n\n"
            f"Recent actions: {self.history[-5:]}\n\n"
            f"Plan how to spend the {board['gold']} gold this turn and what to set up for upcoming turns."
        )
        a = await router.generate_structured(
            model=cfg["strategy_model"], system_prompt=coach_system, user_prompt=coach_prompt,
            response_schema=SAPAdvice, temperature=0.2,
        )
        return CoachAdvice(headline=a.headline, recommended_actions=a.recommended_actions,
                           upcoming_forecast=a.upcoming_forecast, confidence=a.confidence)
