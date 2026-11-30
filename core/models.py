from dataclasses import dataclass, field
from typing import List, Dict, Any
from pydantic import BaseModel


@dataclass
class FrameContext:
    raw_image_bytes: bytes        # Current settled full frame
    before_image_bytes: bytes     # Previous full frame before visual change
    trigger_source: str           # "on_visual_change" or "interval"
    extra_data: Dict[str, Any] = field(default_factory=dict)


class CoachAdvice(BaseModel):
    headline: str
    recommended_actions: List[str]
    upcoming_forecast: str
    confidence: str = "medium"