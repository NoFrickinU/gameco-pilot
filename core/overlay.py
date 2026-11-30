"""Always-on-top, transparent, draggable overlay (separate window — never touches the game).

Drag it with the left mouse button; the position is saved to state/overlay.json.
Right-click toggles click-through lock (locked = clicks pass to the game; unlock with the hotkey F10).
Note: overlays only show over games in Windowed / Borderless mode, not exclusive Fullscreen.
"""
import json
import queue
import sys
import threading
from pathlib import Path

from core.events import emit

POS_FILE = Path(__file__).resolve().parent.parent / "state" / "overlay.json"
CUE_POS_FILE = POS_FILE.with_name("overlay_cue.json")
KEY = "#010203"  # this exact colour is rendered fully transparent


class Overlay:
    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self.q: "queue.Queue" = queue.Queue()
        self._ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait(5)

    # ---- thread-safe API ----
    def show_advice(self, title: str, lines: list, forecast: str = "") -> None:
        emit("advice", title=title, lines=list(lines), forecast=forecast)
        self.q.put(("advice", title, lines))

    def set_live(self, text: str, color: str = "#ffffff") -> None:
        emit("live", throttle=0.2, text=text, color=color)
        self.q.put(("live", text, color))

    def show_cue(self, shape: str, color: str, text: str, sub: str = "") -> None:
        """Big top-of-screen cue. shape: up | down | up2 | warn | text"""
        emit("cue", shape=shape, color=color, text=text, sub=sub)
        self.q.put(("cue", shape, color, text, sub))

    def set_status(self, text: str) -> None:
        emit("status", text=text)
        self.q.put(("status", text))

    def clear_cue(self) -> None:
        emit("cue", shape=None, color=None, text="", sub="")
        self.q.put(("cue_clear",))

    # ---- tk thread ----
    def _run(self) -> None:
        import tkinter as tk
        c = self.cfg
        self.root = root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=KEY)
        if sys.platform == "win32":
            root.attributes("-transparentcolor", KEY)
        root.attributes("-alpha", float(c.get("opacity", 0.92)))
        width = int(c.get("width", 420))
        font = ("Segoe UI", int(c.get("font_size", 13)), "bold")
        shadow = {"bg": KEY, "justify": "left", "anchor": "w", "wraplength": width}

        self.live = tk.Label(root, text="", fg="#ffffff", font=(font[0], font[1] + 4, "bold"), **shadow)
        self.live.pack(fill="x")
        self.title = tk.Label(root, text="GameCo-Pilot", fg=c.get("title_color", "#7fd4ff"), font=font, **shadow)
        self.title.pack(fill="x")
        self.body = tk.Label(root, text="Waiting for game...", fg=c.get("text_color", "#ffffff"),
                             font=(font[0], font[1] - 1), **shadow)
        self.body.pack(fill="x")
        self.status = tk.Label(root, text="", fg="#aaaaaa", font=(font[0], font[1] - 3), **shadow)
        self.status.pack(fill="x")

        x, y = self._load_pos(root, width)
        root.geometry(f"+{x}+{y}")
        for w in (root, self.live, self.title, self.body):
            w.bind("<ButtonPress-1>", self._start_drag)
            w.bind("<B1-Motion>", self._drag)
            w.bind("<ButtonRelease-1>", lambda e: self._save_pos())
            w.bind("<Button-3>", lambda e: self._set_click_through(True))
        self._build_cue_window(tk)
        self._hotkey_unlock()
        root.after(50, self._poll)
        self._ready.set()
        root.mainloop()

    # ---- cue window (arrows) ----
    def _build_cue_window(self, tk):
        c = self.cfg
        CUE_POS_FILE.parent.mkdir(exist_ok=True)
        self.cue_size = int(c.get("cue_size", 120))
        w, h = self.cue_size * 4, self.cue_size + 70
        win = self.cue_win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=KEY)
        if sys.platform == "win32":
            win.attributes("-transparentcolor", KEY)
        self.cue = tk.Canvas(win, width=w, height=h, bg=KEY, highlightthickness=0)
        self.cue.pack()
        try:
            p = json.loads(CUE_POS_FILE.read_text())
            x, y = p["x"], p["y"]
        except (OSError, ValueError, KeyError):
            x, y = (self.root.winfo_screenwidth() - w) // 2, int(c.get("cue_top_margin", 40))
        win.geometry(f"{w}x{h}+{x}+{y}")
        self.cue.bind("<ButtonPress-1>", lambda e: setattr(self, "_cd", (e.x_root - win.winfo_x(), e.y_root - win.winfo_y())))
        self.cue.bind("<B1-Motion>", lambda e: win.geometry(f"+{e.x_root - self._cd[0]}+{e.y_root - self._cd[1]}"))
        self.cue.bind("<ButtonRelease-1>", lambda e: CUE_POS_FILE.write_text(
            json.dumps({"x": win.winfo_x(), "y": win.winfo_y()})))
        self._draw_cue(None)

    def _draw_cue(self, msg):
        cv, S = self.cue, self.cue_size
        cv.delete("all")
        W = int(cv["width"])
        if msg is None:
            if self.cfg.get("show_cue_placeholder", False):
                cv.create_text(W // 2, S // 2, text="(cue area — drag me)", fill="#888888", font=("Segoe UI", 12))
            return
        _, shape, color, text, sub = msg
        cx, top = W // 2, 4
        out = {"outline": "#000000", "width": 3}
        if shape in ("up", "up2"):
            pts = [cx, top, cx + S * .55, top + S * .55, cx + S * .22, top + S * .55,
                   cx + S * .22, top + S, cx - S * .22, top + S, cx - S * .22, top + S * .55, cx - S * .55, top + S * .55]
            cv.create_polygon(pts, fill=color, **out)
            if shape == "up2":
                cv.create_line(cx - S * .55, top + S * .78, cx, top + S * .3, cx + S * .55, top + S * .78,
                               fill="#000000", width=6)
        elif shape == "down":
            pts = [cx, top + S, cx + S * .55, top + S * .45, cx + S * .22, top + S * .45,
                   cx + S * .22, top, cx - S * .22, top, cx - S * .22, top + S * .45, cx - S * .55, top + S * .45]
            cv.create_polygon(pts, fill=color, **out)
        elif shape == "warn":
            cv.create_polygon(cx, top, cx + S * .6, top + S, cx - S * .6, top + S, fill=color, **out)
            cv.create_text(cx, top + S * .62, text="!", fill="#000000", font=("Segoe UI", int(S * .45), "bold"))
        f = ("Segoe UI", max(12, S // 6), "bold")
        ty = top + S + 22 if shape != "text" else S // 2
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):          # outline so it reads on any background
            cv.create_text(cx + dx, ty + dy, text=text, fill="#000000", font=f)
        cv.create_text(cx, ty, text=text, fill=color, font=f)
        if sub:
            cv.create_text(cx, ty + S // 5 + 8, text=sub, fill="#ffffff", font=("Segoe UI", max(10, S // 9), "bold"))

    def _load_pos(self, root, width):
        try:
            p = json.loads(POS_FILE.read_text())
            return p["x"], p["y"]
        except (OSError, ValueError, KeyError):
            pass
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        anchor = self.cfg.get("position", "top-right")
        m = 20
        return {
            "top-left": (m, m), "top-right": (sw - width - m, m),
            "bottom-left": (m, sh - 300), "bottom-right": (sw - width - m, sh - 300),
        }.get(anchor, (sw - width - m, m))

    def _start_drag(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _save_pos(self):
        POS_FILE.parent.mkdir(exist_ok=True)
        POS_FILE.write_text(json.dumps({"x": self.root.winfo_x(), "y": self.root.winfo_y()}))

    def _set_click_through(self, on: bool):
        if sys.platform != "win32":
            return
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
        GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT = -20, 0x80000, 0x20
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style = (style | WS_EX_LAYERED | WS_EX_TRANSPARENT) if on else (style & ~WS_EX_TRANSPARENT)
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)

    def _hotkey_unlock(self):
        """Poll F10 (GetAsyncKeyState — read-only, no hook) to unlock click-through."""
        if sys.platform != "win32":
            return
        import ctypes

        def check():
            if ctypes.windll.user32.GetAsyncKeyState(0x79) & 0x8000:  # VK_F10
                self._set_click_through(False)
            self.root.after(150, check)
        self.root.after(150, check)

    def _poll(self):
        try:
            self._poll_inner()
        except Exception:
            import traceback; traceback.print_exc()   # never let a draw error kill the overlay
        self.root.after(50, self._poll)

    def _poll_inner(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "advice":
                    self.title.config(text=msg[1])
                    self.body.config(text="\n".join(f"• {l}" for l in msg[2]))
                elif msg[0] == "live":
                    self.live.config(text=msg[1], fg=msg[2])
                elif msg[0] == "cue":
                    if msg != getattr(self, "_last_cue", None):
                        self._draw_cue(msg); self._last_cue = msg
                elif msg[0] == "status":
                    self.status.config(text=msg[1])
                elif msg[0] == "cue_clear":
                    self._draw_cue(None); self._last_cue = None
        except queue.Empty:
            pass
        self.root.attributes("-topmost", True)
        self.cue_win.attributes("-topmost", True)
