import asyncio
import time
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from core import events
from core.models import FrameContext
from core.ollama_client import OllamaRouter
from core.screen_capture import SafeScreenCapturer
from core.visual_trigger import VisualChangeDetector
from games.base import BaseGamePlugin

console = Console()


class CopilotEngine:
    """Zero-hook, full-frame visual co-pilot engine."""

    def __init__(self, plugin: BaseGamePlugin, game_cfg: dict, global_cfg: dict):
        self.plugin = plugin
        self.game_cfg = game_cfg
        self.router = OllamaRouter(host=global_cfg["ollama"]["host"])
        self.overlay = None
        ov = global_cfg.get("overlay", {})
        if ov.get("enabled", True):
            from core.overlay import Overlay
            self.overlay = Overlay(ov)
        elif events.ON:
            self.overlay = events.EventsOnlyOverlay()
        self.telemetry = getattr(plugin, "telemetry", False)
        if self.telemetry:
            return
        self.capturer = SafeScreenCapturer(
            backend=global_cfg["capture"]["backend"],
            obs_host=global_cfg["capture"].get("obs_host", "localhost"),
            obs_port=global_cfg["capture"].get("obs_port", 4455),
            obs_password=global_cfg["capture"].get("obs_password", ""),
            obs_source=game_cfg.get("obs_source", "Game Capture"),
            window_name=game_cfg.get("window_name"),
        )
        self.detector = VisualChangeDetector(
            change_threshold=game_cfg.get("change_threshold", 0.6),
            settle_threshold=game_cfg.get("settle_threshold", 0.35),
            max_settle_sec=game_cfg.get("max_settle_sec", 4.0),
        )
        self._last_status = None

    def _status(self, text: str) -> None:
        if text != self._last_status:
            self._last_status = text
            console.print(f"[cyan]Status:[/] {text}")
            if self.overlay:
                self.overlay.set_status(text)

    async def run(self):
        available_models = await self.router.verify_connection()
        required = {m for m in (self.game_cfg.get("vision_model"), self.game_cfg.get("strategy_model")) if m}
        missing = [m for m in required if m not in available_models]
        if missing:
            console.print(
                f"[bold yellow]Warning:[/] Model(s) {missing} not found in `ollama list`. "
                f"Run `ollama pull <model>` if inference fails.\n"
            )

        if self.telemetry:
            console.print(f"[bold green]Active Plugin:[/] {self.plugin.name} | [cyan]Source:[/] shared-memory telemetry")
            await self.plugin.run_telemetry(self.router, self.game_cfg, self.overlay)
            return

        poll_sec = self.game_cfg.get("poll_interval_sec", 1.0)
        mode = self.game_cfg.get("trigger_mode", "on_visual_change")
        console.print(
            f"[bold green]Active Plugin:[/] {self.plugin.name} | "
            f"[cyan]Capture:[/] {self.capturer.backend.upper()} | "
            f"[magenta]Trigger:[/] {mode}"
        )
        console.print("[dim]Watching full frames... Press Ctrl+C in this terminal to stop.[/]\n")

        recheck = self.game_cfg.get("idle_recheck_sec", 8.0)
        src = self.capturer.obs_source
        last_frame_file = Path(__file__).resolve().parent.parent / "state" / "last_frame.jpg"
        waiting, last_try = True, 0.0
        self._status(f"Watching OBS source '{src}'...")
        while True:
            await asyncio.sleep(poll_sec)
            try:
                curr_img = self.capturer.capture_full_frame()
            except Exception as exc:
                self._status(f"Can't capture OBS source '{src}': {exc}")
                self.capturer.reconnect()
                await asyncio.sleep(2)
                continue
            if curr_img is None:
                self._status("No frame from capture yet")
                continue
            if self.capturer.is_blank(curr_img):
                self._status(f"OBS source '{src}' is blank/black - in OBS use Window Capture "
                             "(Windows 10+ method) on the game window")
                continue

            changed = self.detector.update(curr_img)
            now = time.monotonic()
            # While we have no advice yet (menu, misread, error), re-check periodically
            # instead of waiting for a screen change that may never come.
            should_analyze = (mode == "interval") or changed or (waiting and now - last_try >= recheck)
            if not should_analyze:
                continue
            last_try = now
            try:
                last_frame_file.parent.mkdir(exist_ok=True)
                curr_img.save(last_frame_file, quality=85)
            except Exception:
                pass

            console.print("[dim]Screen change detected — analyzing board with Ollama...[/]")
            events.emit("thinking", at=asyncio.get_running_loop().time())
            if waiting:
                self._status("Reading the screen with Ollama...")
            curr_bytes = self.capturer.to_jpeg_bytes(curr_img)
            before_bytes = (
                self.capturer.to_jpeg_bytes(self.detector.before_change_image)
                if self.detector.before_change_image is not None
                else curr_bytes
            )

            frame = FrameContext(
                raw_image_bytes=curr_bytes,
                before_image_bytes=before_bytes,
                trigger_source=mode,
            )

            try:
                advice = await self.plugin.analyze_frame(frame, self.router, self.game_cfg)
                if not advice:
                    waiting = True
                    self._status(getattr(self.plugin, "status_msg", None) or "No advice for this frame")
                if advice:
                    waiting = False
                    self._status("")
                    body = (
                        f"[bold white]{advice.headline}[/]\n\n"
                        + "\n".join(f"• {act}" for act in advice.recommended_actions)
                        + f"\n\n[bold cyan]Forecast / Next Turn:[/] {advice.upcoming_forecast}"
                    )
                    console.print(Panel(body, title=f"{self.plugin.name} Co-Pilot", border_style="bright_blue"))
                    if self.overlay:
                        self.overlay.show_advice(advice.headline, advice.recommended_actions, advice.upcoming_forecast)
            except Exception as exc:
                console.print(f"[bold red]Analysis Error:[/] {exc}")
                waiting = True
                self._status(f"Analysis error: {exc}"[:160])
                events.emit("error", text=str(exc))