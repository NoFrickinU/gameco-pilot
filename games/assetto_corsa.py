"""Assetto Corsa / Assetto Corsa Competizione co-pilot.

Reads the official shared-memory telemetry the game publishes for dashboards (acpmf_physics /
acpmf_graphics / acpmf_static — the same feed SimHub, Crew Chief etc. use). Read-only: no injection,
no hooks, no screen capture. Only the struct prefix shared by AC and ACC is used.

Coaching is computed from your own laps (no guessing): live delta to your best lap, upcoming brake
markers from your best lap, and an end-of-lap report on brake points, minimum corner speeds,
lockups, wheelspin, coasting, tyres and fuel. The LLM only phrases/prioritises those facts.
"""
import asyncio
import ctypes
import json
import mmap
import re
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel

from core.models import CoachAdvice, FrameContext
from games.base import BaseGamePlugin

console = Console()
MEM_DIR = Path(__file__).resolve().parent.parent / "state" / "assetto_corsa"
F4 = ctypes.c_float * 4


class Physics(ctypes.Structure):
    _pack_ = 4
    _fields_ = [("packetId", ctypes.c_int), ("gas", ctypes.c_float), ("brake", ctypes.c_float),
                ("fuel", ctypes.c_float), ("gear", ctypes.c_int), ("rpms", ctypes.c_int),
                ("steerAngle", ctypes.c_float), ("speedKmh", ctypes.c_float),
                ("velocity", ctypes.c_float * 3), ("accG", ctypes.c_float * 3),
                ("wheelSlip", F4), ("wheelLoad", F4), ("wheelsPressure", F4), ("wheelAngularSpeed", F4),
                ("tyreWear", F4), ("tyreDirtyLevel", F4), ("tyreCoreTemperature", F4), ("camberRAD", F4),
                ("suspensionTravel", F4), ("drs", ctypes.c_float), ("tc", ctypes.c_float),
                ("heading", ctypes.c_float), ("pitch", ctypes.c_float), ("roll", ctypes.c_float),
                ("cgHeight", ctypes.c_float), ("carDamage", ctypes.c_float * 5),
                ("numberOfTyresOut", ctypes.c_int), ("pitLimiterOn", ctypes.c_int), ("abs", ctypes.c_float)]


class Graphics(ctypes.Structure):
    _pack_ = 4
    _fields_ = [("packetId", ctypes.c_int), ("status", ctypes.c_int), ("session", ctypes.c_int),
                ("currentTime", ctypes.c_wchar * 15), ("lastTime", ctypes.c_wchar * 15),
                ("bestTime", ctypes.c_wchar * 15), ("split", ctypes.c_wchar * 15),
                ("completedLaps", ctypes.c_int), ("position", ctypes.c_int), ("iCurrentTime", ctypes.c_int),
                ("iLastTime", ctypes.c_int), ("iBestTime", ctypes.c_int), ("sessionTimeLeft", ctypes.c_float),
                ("distanceTraveled", ctypes.c_float), ("isInPit", ctypes.c_int),
                ("currentSectorIndex", ctypes.c_int), ("lastSectorTime", ctypes.c_int),
                ("numberOfLaps", ctypes.c_int), ("tyreCompound", ctypes.c_wchar * 33),
                ("replayTimeMultiplier", ctypes.c_float), ("normalizedCarPosition", ctypes.c_float)]


class Static(ctypes.Structure):
    _pack_ = 4
    _fields_ = [("smVersion", ctypes.c_wchar * 15), ("acVersion", ctypes.c_wchar * 15),
                ("numberOfSessions", ctypes.c_int), ("numCars", ctypes.c_int),
                ("carModel", ctypes.c_wchar * 33), ("track", ctypes.c_wchar * 33)]


class SharedMemoryReader:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("Assetto Corsa shared memory is only available on Windows.")
        self._maps = {n: mmap.mmap(-1, ctypes.sizeof(s), tagname=f"Local\\acpmf_{n}")
                      for n, s in (("physics", Physics), ("graphics", Graphics), ("static", Static))}

    def _read(self, name, struct):
        m = self._maps[name]
        m.seek(0)
        return struct.from_buffer_copy(m.read(ctypes.sizeof(struct)))

    def read(self):
        return self._read("physics", Physics), self._read("graphics", Graphics), self._read("static", Static)


# ----------------------------------------------------------------------------- analysis
class Lap:
    def __init__(self):
        self.pos: List[float] = []; self.t: List[float] = []; self.speed: List[float] = []
        self.gas: List[float] = []; self.brake: List[float] = []; self.gear: List[int] = []
        self.lock_pos: List[float] = []; self.spin_pos: List[float] = []; self.off_pos: List[float] = []
        self.coast_s = 0.0; self.tyres_out_max = 0; self.in_pit = False
        self.fuel_start: Optional[float] = None; self.fuel_end = 0.0
        self.temps: List[List[float]] = []; self.press: List[List[float]] = []
        self._lock_on = self._spin_on = self._off_on = False
        self.time_ms = 0; self.length_m = 0.0; self.zones: List[dict] = []

    def to_json(self) -> dict:
        return {k: getattr(self, k) for k in ("pos", "t", "speed", "gear", "zones", "time_ms")}

    @classmethod
    def from_json(cls, d: dict) -> "Lap":
        L = cls()
        for k, v in d.items():
            setattr(L, k, v)
        return L


# Cue kinds -> how the overlay draws them
CUE_STYLE = {
    "later":    ("up",   "#3cff6e"),   # braked too early  -> green forward arrow
    "earlier":  ("down", "#ff4040"),   # braked too late   -> red backward arrow
    "speed":    ("up2",  "#40d0ff"),   # brake point fine but slow through the corner
    "ease":     ("warn", "#ffa030"),   # locked a wheel here
    "throttle": ("warn", "#ffe040"),   # wheelspin on exit here
    "gear":     ("text", "#ffffff"),   # best lap used a different gear here
}


class LapCoach:
    BRAKE_ON = 0.10

    def __init__(self, cfg: Optional[dict] = None):
        c = cfg or {}
        self.min_coverage = 0.9
        self.strict = bool(c.get("strict_valid_laps", False))   # False: brief off-tracks don't void a baseline
        self.max_offs = int(c.get("max_off_tracks_for_baseline", 3))
        self.margin_m = float(c.get("brake_margin_m", 8))        # brake-point difference that counts
        self.loss_s = float(c.get("corner_loss_s", 0.05))        # time lost in a corner that counts
        self.cue_dist = float(c.get("cue_distance_m", 250))      # show cue this far before the corner
        self.mem_path: Optional[Path] = None
        self.reset()

    def reset(self):
        self.lap = Lap(); self.best: Optional[Lap] = None; self.last_laps_done: Optional[int] = None
        self.track_len: Optional[float] = None
        self.corners: dict = {}      # corner id -> remembered issue (cue)
        self.corner_map: List[dict] = []  # corners: brake pos, apex pos, ref = your best pass

    # ---------- persistence: one file per car@track ----------
    def load(self, car: str, track: str) -> bool:
        self.reset()
        name = re.sub(r"[^\w.-]+", "_", f"{car}@{track}")
        self.mem_path = MEM_DIR / f"{name}.json"
        try:
            d = json.loads(self.mem_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        self.track_len = d.get("track_len")
        self.best = Lap.from_json(d["best"]) if d.get("best") else None
        if d.get("version") != 2:          # old format (bad distances) -> start fresh
            self.reset(); return False
        self.corners = d.get("corners", {})
        self.corner_map = d.get("corner_map", [])
        return bool(self.corner_map)

    def save(self):
        if not self.mem_path:
            return
        MEM_DIR.mkdir(parents=True, exist_ok=True)
        self.mem_path.write_text(json.dumps({
            "track_len": self.track_len, "best": self.best.to_json() if self.best else None,
            "corners": self.corners, "corner_map": self.corner_map, "version": 2}), encoding="utf-8")

    # ---------- per-sample ----------
    def feed(self, s: dict) -> Optional[dict]:
        report = None
        if self.last_laps_done is None:
            self.last_laps_done = s["laps"]
        elif s["laps"] > self.last_laps_done:
            report = self._finish(s)
            self.last_laps_done = s["laps"]
            self.lap = Lap()
        elif s["laps"] < self.last_laps_done:
            self.last_laps_done = s["laps"]; self.lap = Lap()

        L, dt = self.lap, s["dt"]
        if L.fuel_start is None:
            L.fuel_start = s["fuel"]
        L.fuel_end = s["fuel"]
        L.pos.append(s["pos"]); L.t.append(s["t_ms"]); L.speed.append(s["speed"])
        L.gas.append(s["gas"]); L.brake.append(s["brake"]); L.gear.append(int(s.get("gear", 0)))
        L.length_m += s["speed"] / 3.6 * dt
        L.tyres_out_max = max(L.tyres_out_max, s["tyres_out"]); L.in_pit |= bool(s["in_pit"])
        if len(L.pos) % 20 == 0:
            L.temps.append(s["temps"]); L.press.append(s["press"])

        w = np.asarray(s["wheel_w"], dtype=float)
        if s["speed"] > 30 and w.max() > 1:
            med = float(np.median(w))
            lock = s["brake"] > 0.3 and w.min() < 0.5 * med
            spin = s["gas"] > 0.5 and w.max() > 1.3 * med and s["brake"] < 0.05
            if lock and not L._lock_on: L.lock_pos.append(s["pos"])
            if spin and not L._spin_on: L.spin_pos.append(s["pos"])
            L._lock_on, L._spin_on = lock, spin
        off = s["tyres_out"] > 2
        if off and not L._off_on: L.off_pos.append(s["pos"])
        L._off_on = off
        if s["speed"] > 50 and s["gas"] < 0.05 and s["brake"] < 0.05:
            L.coast_s += dt
        return report

    @staticmethod
    def _zones(L: Lap) -> List[dict]:
        zones, b = [], np.asarray(L.brake); g = np.asarray(L.gas); v = np.asarray(L.speed)
        i, n = 1, len(b)
        while i < n:
            if b[i] >= LapCoach.BRAKE_ON > b[i - 1]:
                j = i
                while j < n - 1 and not (g[j] > 0.5 and b[j] < 0.05):
                    j += 1
                k = i + int(np.argmin(v[i:j + 1]))
                zones.append({"pos": L.pos[i], "entry_kmh": float(v[i]), "min_kmh": float(v[k]),
                              "apex_pos": L.pos[k], "apex_gear": L.gear[k] - 1 if L.gear else 0})
                i = j
            i += 1
        return zones

    @staticmethod
    def _t_at(L: Lap, pos: float) -> float:
        p = np.asarray(L.pos); o = np.argsort(p)
        return float(np.interp(pos, p[o], np.asarray(L.t)[o]))

    # ---------- per-corner references (best pass ever through each corner) ----------
    def _match_corner(self, pos: float) -> Optional[dict]:
        TL = self.track_len or 1
        best = min(self.corner_map, key=lambda c: abs(c["pos"] - pos), default=None)
        return best if best and abs(best["pos"] - pos) * TL <= 60 else None

    def _judge_corners(self, L: Lap) -> List[dict]:
        """Compare each braking zone with YOUR best-ever pass through that corner; update notes + refs."""
        out, TL = [], self.track_len
        near = lambda ps, a, b: any(a <= p <= b for p in ps)
        for z in L.zones:
            c = self._match_corner(z["pos"])
            if c is None:                       # new corner -> add to map, nothing to compare yet
                self.corner_map.append({"id": str(len(self.corner_map)), "pos": z["pos"], "apex_pos": z["apex_pos"]})
                c = self.corner_map[-1]
            s0 = max(0.0, c["pos"] - 100 / TL); s1 = min(1.0, c["apex_pos"] + 150 / TL)
            seg = (self._t_at(L, s1) - self._t_at(L, s0)) / 1000
            locked = near(L.lock_pos, z["pos"], z["apex_pos"] + 20 / TL)
            spun = near(L.spin_pos, z["apex_pos"], z["apex_pos"] + 150 / TL)
            off = near(L.off_pos, z["pos"] - 20 / TL, z["apex_pos"] + 100 / TL)
            clean = not (locked or off)
            ref = c.get("ref")
            if ref is None:
                if clean:
                    c["ref"] = {"seg": seg, "brake_pos": z["pos"], "min_kmh": z["min_kmh"], "gear": z["apex_gear"]}
                elif off:
                    self.corners[c["id"]] = {"kind": "earlier", "text": "BRAKE EARLIER  (ran wide last time)", "count": 1}
                elif locked:
                    self.corners[c["id"]] = {"kind": "ease", "text": "EASE THE BRAKE — locked here", "count": 1}
                continue
            loss = seg - ref["seg"]
            db = (z["pos"] - ref["brake_pos"]) * TL          # + = braked later than your best pass
            dv = z["min_kmh"] - ref["min_kmh"]
            cue = None
            if off:
                cue = ("earlier", f"BRAKE EARLIER  ~{max(5, round(db) + 5)} m  (ran wide)")
            elif locked and db > -self.margin_m:
                cue = ("earlier" if db > self.margin_m else "ease",
                       f"BRAKE EARLIER  ~{round(db)} m" if db > self.margin_m else "EASE THE BRAKE — locked here")
            elif db < -self.margin_m and loss > self.loss_s:
                cue = ("later", f"BRAKE LATER  ~{round(-db)} m")
            elif db > self.margin_m and loss > self.loss_s:
                cue = ("earlier", f"BRAKE EARLIER  ~{round(db)} m")
            elif dv <= -4 and loss > self.loss_s:
                cue = ("speed", f"CARRY MORE SPEED  {round(ref['min_kmh'])} km/h")
            elif spun and loss > 0:
                cue = ("throttle", "SMOOTH THROTTLE ON EXIT")
            elif z["apex_gear"] != ref["gear"] and loss > self.loss_s and ref["gear"] > 0:
                cue = ("gear", f"USE GEAR {ref['gear']} HERE")
            if cue:
                prev = self.corners.get(c["id"], {})
                self.corners[c["id"]] = {"kind": cue[0], "text": cue[1], "loss_s": round(loss, 2),
                                         "count": prev.get("count", 0) + 1 if prev.get("kind") == cue[0] else 1}
            elif loss <= self.loss_s / 2:
                self.corners.pop(c["id"], None)          # drove it well -> forget the note
            if clean and seg < ref["seg"]:                # new personal best through this corner
                c["ref"] = {"seg": seg, "brake_pos": z["pos"], "min_kmh": z["min_kmh"], "gear": z["apex_gear"]}
            out.append({"at_m": round(c["pos"] * TL), "brake_vs_best_m": round(db), "min_kmh": round(z["min_kmh"]),
                        "best_min_kmh": round(ref["min_kmh"]), "loss_s": round(loss, 2), "cue": cue[1] if cue else None})
        return out

    def _finish(self, s: dict) -> dict:
        L = self.lap
        L.time_ms = s["last_ms"]
        coverage = (max(L.pos) - min(L.pos)) if L.pos else 0
        full = coverage >= self.min_coverage and L.time_ms > 0
        offs = len(L.off_pos)
        valid = full and not L.in_pit and (offs == 0 if self.strict else offs <= self.max_offs)
        why = []
        if coverage < self.min_coverage: why.append(f"only {coverage:.0%} of the lap recorded (joined mid-lap / out-lap)")
        if L.in_pit: why.append("pit lane")
        if offs and not valid: why.append(f"{offs} off-track moment(s)")
        L.zones = self._zones(L)
        if valid:
            self.track_len = L.length_m if self.track_len is None else 0.7 * self.track_len + 0.3 * L.length_m
        rep = {"time_ms": L.time_ms, "valid": valid, "lockups": len(L.lock_pos), "wheelspin": len(L.spin_pos),
               "coast_s": round(L.coast_s, 1), "fuel_used": round((L.fuel_start or 0) - L.fuel_end, 2),
               "fuel_left": round(L.fuel_end, 1), "corners": [], "why_invalid": why if not valid else [],
               "off_tracks": offs,
               "best_ms": self.best.time_ms if self.best else None}
        if L.temps:
            rep["tyre_temp"] = [int(round(float(x))) for x in np.mean(L.temps, axis=0)]
            rep["tyre_psi"] = [round(float(x), 1) for x in np.mean(L.press, axis=0)]
        if full and self.track_len is None:
            self.track_len = L.length_m
        if full and self.track_len:                      # judge every full lap, even ones with off-tracks
            rep["corners"] = self._judge_corners(L)
        if valid and (self.best is None or L.time_ms < self.best.time_ms):
            self.best = L
            rep["new_best"] = True
        self.save()
        return rep

    # ---------- live ----------
    def live(self, pos: float, t_ms: float) -> Optional[tuple]:
        B = self.best
        if not B or not self.track_len or len(B.pos) < 50:
            return None
        delta = (t_ms - self._t_at(B, pos)) / 1000
        return f"{delta:+.2f}s", ("#5cff7a" if delta <= 0 else "#ff6b6b")

    def upcoming_cue(self, pos: float) -> Optional[tuple]:
        """(kind, text, metres_to_brake_point) for the next corner with a note, within cue distance."""
        if not self.track_len or not self.corners:
            return None
        best = None
        for c in self.corner_map:
            if c["id"] not in self.corners:
                continue
            d = ((c["pos"] - pos) % 1.0) * self.track_len
            if d > self.track_len - 30:          # just passed it: keep the cue up for 30 m
                d -= self.track_len
            if -30 <= d <= self.cue_dist and (best is None or d < best[0]):
                best = (d, c)
        if not best:
            return None
        m = self.corners[best[1]["id"]]
        return m["kind"], m["text"], best[0]

    def status(self, pos: float) -> str:
        if not self.track_len:
            return "Learning track — finish one full lap"
        nxt = [((c["pos"] - pos) % 1.0) * self.track_len for c in self.corner_map if c["id"] in self.corners]
        s = f"{len(self.corner_map)} corners mapped · {len(self.corners)} with tips"
        return s + (f" · next tip in {min(nxt):.0f} m" if nxt else "")


def fmt_ms(ms: Optional[int]) -> str:
    if not ms:
        return "--"
    return f"{ms // 60000}:{ms % 60000 / 1000:06.3f}"


def report_lines(r: dict) -> List[str]:
    out = []
    head = f"Lap {fmt_ms(r['time_ms'])}" + ("" if r["valid"] else " (not used as baseline: " + ", ".join(r.get("why_invalid") or ["?"]) + ")")
    if r.get("best_ms"):
        head += f"  vs best {fmt_ms(r['best_ms'])} ({(r['time_ms'] - r['best_ms']) / 1000:+.2f}s)"
    if r.get("new_best"):
        head += "  NEW BEST"
    out.append(head)
    for c in sorted([c for c in r["corners"] if c["cue"]], key=lambda c: -c["loss_s"])[:3]:
        out.append(f"Corner @{c['at_m']} m (lost {c['loss_s']:.2f}s): {c['cue'].lower()} — "
                   f"braked {abs(c['brake_vs_best_m'])} m {'later' if c['brake_vs_best_m'] > 0 else 'earlier'}, "
                   f"min {c['min_kmh']} vs {c['best_min_kmh']} km/h")
    if r.get("off_tracks"): out.append(f"{r['off_tracks']} off-track moment(s) (3+ wheels over the line)")
    if r["lockups"]: out.append(f"{r['lockups']} lockup(s) this lap")
    if r["wheelspin"]: out.append(f"{r['wheelspin']} wheelspin moment(s) this lap")
    if r["coast_s"] >= 1.0: out.append(f"{r['coast_s']} s coasting (no throttle or brake)")
    if r["fuel_used"] > 0:
        out.append(f"Fuel {r['fuel_used']} L/lap → ~{r['fuel_left'] / r['fuel_used']:.1f} laps left")
    if "tyre_temp" in r:
        t = r["tyre_temp"]; out.append(f"Tyre core °C FL{t[0]} FR{t[1]} RL{t[2]} RR{t[3]} | psi {r['tyre_psi']}")
    return out


class ACAdvice(BaseModel):
    headline: str
    recommended_actions: List[str]


# ----------------------------------------------------------------------------- plugin
class AssettoCorsaPlugin(BaseGamePlugin):
    name = "Assetto Corsa"
    telemetry = True  # engine calls run_telemetry() instead of the screen loop

    def __init__(self):
        self.coach = LapCoach()

    def reset_state(self) -> None:
        self.coach.reset()

    async def analyze_frame(self, frame: FrameContext, router, cfg: dict) -> Optional[CoachAdvice]:
        return None

    async def run_telemetry(self, router, cfg: dict, overlay=None) -> None:
        self.coach = LapCoach(cfg)
        reader = SharedMemoryReader()
        period = 1.0 / float(cfg.get("sample_hz", 20))
        import time
        t_prev = time.perf_counter()
        if overlay and cfg.get("cue_self_test", True):
            for kind in ("later", "earlier"):
                shape, color = CUE_STYLE[kind]
                overlay.show_cue(shape, color, "TEST: " + ("BRAKE LATER" if kind == "later" else "BRAKE EARLIER"), "arrows work")
                await asyncio.sleep(2)
            overlay.clear_cue()
        session = None
        last_cue = None
        console.print("[dim]Reading Assetto Corsa shared memory... start driving.[/]")
        while True:
            await asyncio.sleep(period)
            now = time.perf_counter(); dt = min(0.5, now - t_prev); t_prev = now   # real elapsed time
            ph, gr, st = reader.read()
            if gr.status != 2:           # 2 = live (not off/replay/paused)
                continue
            if (st.carModel, st.track) != session:
                session = (st.carModel, st.track)
                had = self.coach.load(st.carModel, st.track)
                msg = (f"Loaded {len(self.coach.corner_map)} corners and {len(self.coach.corners)} tip(s) for this track."
                       if had else "Drive a clean lap to set a baseline.")
                console.print(f"[green]Session:[/] {st.carModel} @ {st.track} — {msg}")
                if overlay: overlay.show_advice(f"{st.carModel} @ {st.track}", [msg])
            pos = gr.normalizedCarPosition
            rep = self.coach.feed({
                "dt": dt, "laps": gr.completedLaps, "pos": pos, "t_ms": gr.iCurrentTime,
                "last_ms": gr.iLastTime, "speed": ph.speedKmh, "gas": ph.gas, "brake": ph.brake, "gear": ph.gear,
                "fuel": ph.fuel, "wheel_w": list(ph.wheelAngularSpeed), "tyres_out": ph.numberOfTyresOut,
                "in_pit": gr.isInPit, "temps": list(ph.tyreCoreTemperature), "press": list(ph.wheelsPressure)})
            if overlay:
                live = self.coach.live(pos, gr.iCurrentTime)
                if live: overlay.set_live(*live)
                self._n = getattr(self, "_n", 0) + 1
                if self._n % 10 == 0: overlay.set_status(self.coach.status(pos))
                cue = self.coach.upcoming_cue(pos)
                if cue:
                    shape, color = CUE_STYLE[cue[0]]
                    overlay.show_cue(shape, color, cue[1], f"{max(0, cue[2]):.0f} m")
                elif last_cue:
                    overlay.clear_cue()
                last_cue = cue
            if rep:
                asyncio.create_task(self._report(rep, router, cfg, overlay))

    async def _report(self, rep: dict, router, cfg: dict, overlay) -> None:
        lines = report_lines(rep)
        title, items = lines[0], lines[1:] or ["Clean lap — keep it consistent."]
        if cfg.get("llm_lap_summary", True) and len(items) > 1:
            try:
                txt = await router.generate_text(
                    model=cfg["strategy_model"],
                    system_prompt=("You are a sim-racing driving coach. Use ONLY the measured lap facts given. "
                                   "Reply with 2-3 lines, each one short imperative tip, nothing else. "
                                   "Do not invent corners, numbers or car setup values."),
                    user_prompt="Lap facts:\n- " + "\n- ".join(lines),
                    temperature=0.2, options={"num_predict": 160, "repeat_penalty": 1.2})
                tips = [l.strip(" -•*0123456789.").strip() for l in txt.splitlines() if len(l.strip()) > 8]
                items = tips[:3] or items
            except Exception as exc:
                console.print(f"[yellow]LLM summary skipped:[/] {exc}")
        console.print(Panel("\n".join(lines), title="Assetto Corsa lap report", border_style="bright_blue"))
        if overlay:
            overlay.show_advice(title, items)
