import time
from typing import Optional
import numpy as np
from PIL import Image


class VisualChangeDetector:
    """Detects meaningful UI/board state transitions purely from video frames."""

    def __init__(self, change_threshold: float = 2.5, settle_threshold: float = 0.8, max_settle_sec: float = 4.0):
        self.max_settle_sec = max_settle_sec
        self._pending_since = 0.0
        self.change_threshold = change_threshold
        self.settle_threshold = settle_threshold
        self._prev_thumb: Optional[np.ndarray] = None
        self._pending_change: bool = False
        self.before_change_image: Optional[Image.Image] = None

    @staticmethod
    def _thumbnail(img: Image.Image) -> np.ndarray:
        small = img.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
        return np.asarray(small, dtype=np.float32)

    def update(self, current_img: Image.Image) -> bool:
        """
        Returns True once a visual action has occurred AND animations have settled.
        """
        curr_thumb = self._thumbnail(current_img)
        if self._prev_thumb is None:
            self._prev_thumb = curr_thumb
            self.before_change_image = current_img
            return True  # Trigger initial board read

        diff = float(np.mean(np.abs(curr_thumb - self._prev_thumb)))
        self._prev_thumb = curr_thumb

        if diff >= self.change_threshold:
            # Screen is actively changing (e.g., button clicked, shop rolling, piece moving)
            if not self._pending_change:
                self._pending_since = time.monotonic()
            self._pending_change = True
            return False

        # Idle animations (bobbing pets, JPEG noise) can keep diff above settle forever — cap the wait.
        if self._pending_change and (diff <= self.settle_threshold
                                     or time.monotonic() - self._pending_since >= self.max_settle_sec):
            # Animations finished; safe to send settled frame to Ollama
            self._pending_change = False
            return True

        # Keep updating baseline while idle so 'before_change_image' reflects pre-click state
        if not self._pending_change:
            self.before_change_image = current_img
        return False