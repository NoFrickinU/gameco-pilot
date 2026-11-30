from typing import List, Optional
from pydantic import BaseModel
from core.models import FrameContext, CoachAdvice
from core.ollama_client import OllamaRouter
from games.base import BaseGamePlugin


class ChessPlugin(BaseGamePlugin):
    name = "Chess"

    def __init__(self):
        self.reset_state()

    def reset_state(self) -> None:
        self.move_history: List[str] = []

    async def analyze_frame(self, frame: FrameContext, router: OllamaRouter, cfg: dict) -> Optional[CoachAdvice]:
        # 1. Use VLM to transcribe board position
        fen_or_desc = await router.generate_text(
            model=cfg["vision_model"],
            system_prompt="Transcribe the visible chess board into FEN notation and state whose turn it is.",
            user_prompt="Read the board accurately from the image.",
            images=[frame.raw_image_bytes],
            temperature=0.1,
        )
        # 2. Pass FEN to a dedicated reasoning model (e.g. deepseek-r1)
        return await router.generate_structured(
            model=cfg["strategy_model"],
            system_prompt="You are a Chess Grandmaster coach. Evaluate tactics, threats, and the top candidate move.",
            user_prompt=f"Board state:\n{fen_or_desc}\nRecent notes: {self.move_history[-5:]}",
            response_schema=CoachAdvice,
            temperature=0.2,
        )


class PhasmophobiaPlugin(BaseGamePlugin):
    name = "Phasmophobia"

    def __init__(self):
        self.reset_state()

    def reset_state(self) -> None:
        self.observed_clues: List[str] = []

    async def analyze_frame(self, frame: FrameContext, router: OllamaRouter, cfg: dict) -> Optional[CoachAdvice]:
        return await router.generate_structured(
            model=cfg["vision_model"],
            system_prompt=(
                "You are a Phasmophobia investigator assistant. Track confirmed/ruled-out evidence "
                "(EMF 5, Spirit Box, Ultraviolet, Ghost Orb, Ghost Writing, Freezing Temps, D.O.T.S.) "
                "and behavioral tells (hunt speed, blink rate, sanity threshold) to narrow down the 24 ghosts."
            ),
            user_prompt=f"Accumulated contract notes: {self.observed_clues}. Inspect the current screen/journal and suggest tests.",
            response_schema=CoachAdvice,
            images=[frame.raw_image_bytes],
        )


class DeadlockPlugin(BaseGamePlugin):
    name = "Deadlock"

    def reset_state(self) -> None:
        pass

    async def analyze_frame(self, frame: FrameContext, router: OllamaRouter, cfg: dict) -> Optional[CoachAdvice]:
        return await router.generate_structured(
            model=cfg["vision_model"],
            system_prompt=(
                "You are a Deadlock macro & build coach. Read the minimap (lane pressure, urn, mid-boss, "
                "unfarmed sinner's sacrifice/camps), soul count, and enemy items to recommend rotations and Curiosity Shop buys."
            ),
            user_prompt="Analyze current minimap state, souls, and item slots.",
            response_schema=CoachAdvice,
            images=[frame.raw_image_bytes],
        )


class ForzaPlugin(BaseGamePlugin):
    name = "Forza Motorsport / Horizon"

    def reset_state(self) -> None:
        pass

    async def analyze_frame(self, frame: FrameContext, router: OllamaRouter, cfg: dict) -> Optional[CoachAdvice]:
        return await router.generate_structured(
            model=cfg["vision_model"],
            system_prompt=(
                "You are a race engineer. Inspect the car's track position, braking line color, steering angle, "
                "gear, and upcoming corner geometry to give concrete braking-point and apex improvements."
            ),
            user_prompt="Analyze the car's line and corner entry/exit.",
            response_schema=CoachAdvice,
            images=[frame.raw_image_bytes],
        )