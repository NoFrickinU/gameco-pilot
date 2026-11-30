import asyncio
import time
from pynput import mouse, keyboard
from core.models import ClickEvent


class InputTracker:
    """Bridges OS mouse clicks and global hotkeys into an asyncio Queue."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        event_queue: asyncio.Queue,
        monitor_bounds: dict,
        force_hotkey: str = "<f8>",
        reset_hotkey: str = "<f9>",
    ):
        self.loop = loop
        self.queue = event_queue
        self.bounds = monitor_bounds
        self.force_hotkey = force_hotkey
        self.reset_hotkey = reset_hotkey
        self._mouse_listener = None
        self._hotkey_listener = None

    def start(self):
        self._mouse_listener = mouse.Listener(on_click=self._on_click)
        self._mouse_listener.start()

        self._hotkey_listener = keyboard.GlobalHotKeys({
            self.force_hotkey: self._on_force_hotkey,
            self.reset_hotkey: self._on_reset_hotkey,
        })
        self._hotkey_listener.start()

    def stop(self):
        if self._mouse_listener:
            self._mouse_listener.stop()
        if self._hotkey_listener:
            self._hotkey_listener.stop()

    def _on_click(self, x: int, y: int, button, pressed: bool):
        if not pressed:
            return
        # Ignore clicks outside the target monitor
        left, top = self.bounds["left"], self.bounds["top"]
        width, height = self.bounds["width"], self.bounds["height"]
        if not (left <= x <= left + width and top <= y <= top + height):
            return

        event = ClickEvent(
            x=x,
            y=y,
            norm_x=(x - left) / width,
            norm_y=(y - top) / height,
            button=button.name,
            timestamp=time.time(),
        )
        self.loop.call_soon_threadsafe(self.queue.put_nowait, ("click", event))

    def _on_force_hotkey(self):
        self.loop.call_soon_threadsafe(self.queue.put_nowait, ("hotkey", None))

    def _on_reset_hotkey(self):
        self.loop.call_soon_threadsafe(self.queue.put_nowait, ("reset", None))