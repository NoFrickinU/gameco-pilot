from abc import ABC, abstractmethod
from typing import Optional
from core.models import FrameContext, CoachAdvice
from core.ollama_client import OllamaRouter


class BaseGamePlugin(ABC):
    """Contract that every game module must implement."""

    name: str = "BaseGame"

    @abstractmethod
    def reset_state(self) -> None:
        """Resets run/match memory when starting a new game."""
        pass

    @abstractmethod
    async def analyze_frame(
        self,
        frame: FrameContext,
        router: OllamaRouter,
        cfg: dict,
    ) -> Optional[CoachAdvice]:
        """Processes screen context through Ollama and returns strategic advice."""
        pass