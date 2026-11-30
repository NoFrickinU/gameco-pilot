import base64
import io
import threading
from typing import Optional
import numpy as np
from PIL import Image
import obsws_python as obs
from windows_capture import WindowsCapture, Frame, InternalCaptureControl


class SafeScreenCapturer:
    """
    Captures FULL frames using either:
      1. 'obs': OBS Studio's official WebSocket API (zero direct OS capture calls).
      2. 'wgc': Windows Graphics Capture API (compositor-level full-frame capture with cursor).
    """

    def __init__(
        self,
        backend: str = "obs",
        obs_host: str = "localhost",
        obs_port: int = 4455,
        obs_password: str = "",
        obs_source: str = "Game Capture",
        window_name: Optional[str] = None,
        max_width: int = 1280,
    ):
        self.backend = backend
        self.max_width = max_width
        self.obs_source = obs_source
        self._obs_client: Optional[obs.ReqClient] = None
        self._latest_wgc_frame: Optional[Image.Image] = None
        self._frame_lock = threading.Lock()

        self._obs_args = dict(host=obs_host, port=obs_port, password=obs_password, timeout=3)
        if self.backend == "obs":
            self._obs_client = obs.ReqClient(**self._obs_args)
        elif self.backend == "wgc":
            self._start_wgc_background(window_name)

    def _start_wgc_background(self, window_name: Optional[str]) -> None:
        """Runs Windows Graphics Capture in a background thread at a low, natural rate."""
        capture = WindowsCapture(
            cursor_capture=True,   # OS composites the mouse cursor naturally into the frame
            draw_border=True,      # Standard Windows capture indicator (transparent behavior)
            window_name=window_name,
        )

        @capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
            # Convert BGRA buffer to RGB PIL Image
            buf = frame.frame_buffer
            rgb = buf[:, :, :3][:, :, ::-1]
            img = Image.fromarray(rgb)
            with self._frame_lock:
                self._latest_wgc_frame = img

        @capture.event
        def on_closed():
            pass

        thread = threading.Thread(target=capture.start, daemon=True)
        thread.start()

    def capture_full_frame(self) -> Optional[Image.Image]:
        """Always retrieves the ENTIRE frame—never requests tiny pixel crops from the OS."""
        if self.backend == "obs" and self._obs_client:
            resp = self._obs_client.get_source_screenshot(
                name=self.obs_source,
                img_format="jpg",
                width=self.max_width,
                height=None,
                quality=85,
            )
            b64_data = resp.image_data.split(",")[-1]
            return Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
        if self.backend == "wgc":
            with self._frame_lock:
                img = self._latest_wgc_frame
            if img is not None and img.width > self.max_width:
                img = img.resize((self.max_width, round(img.height * self.max_width / img.width)))
            return img
        return None

    def reconnect(self) -> None:
        if self.backend != "obs":
            return
        try:
            self._obs_client = obs.ReqClient(**self._obs_args)
        except Exception:
            self._obs_client = None

    @staticmethod
    def is_blank(img: Image.Image) -> bool:
        a = np.asarray(img.convert("L").resize((64, 36)), dtype=np.float32)
        return float(a.std()) < 3.0

    @staticmethod
    def to_jpeg_bytes(img: Image.Image, quality: int = 85) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()