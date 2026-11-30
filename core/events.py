"""Mirror of what the overlay shows, for the launcher's web UI.

When GCP_EVENTS=1 (set by webui.py), each overlay update is also printed as one line:
  @@GCP {"kind": "advice", ...}
Run from run.bat this stays silent.
"""
import json
import os
import sys
import threading
import time

ON = os.environ.get("GCP_EVENTS") == "1"
_lock = threading.Lock()
_last = {}


def emit(kind, throttle=0.0, **data):
    if not ON:
        return
    with _lock:
        prev = _last.get(kind)
        now = time.monotonic()
        if prev and prev[0] == data and kind != "advice":
            return
        if prev and throttle and now - prev[1] < throttle:
            return
        _last[kind] = (data, now)
        sys.stdout.write("@@GCP " + json.dumps({"kind": kind, **data}) + "\n")
        sys.stdout.flush()


class EventsOnlyOverlay:
    """Stands in for the overlay when it's turned off, so the web UI still gets updates."""

    def show_advice(self, title, lines, forecast=""):
        emit("advice", title=title, lines=list(lines), forecast=forecast)

    def set_live(self, text, color="#ffffff"):
        emit("live", throttle=0.2, text=text, color=color)

    def show_cue(self, shape, color, text, sub=""):
        emit("cue", shape=shape, color=color, text=text, sub=sub)

    def set_status(self, text):
        emit("status", text=text)

    def clear_cue(self):
        emit("cue", shape=None, color=None, text="", sub="")
