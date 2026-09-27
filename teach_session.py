#!/usr/bin/env python3
"""
Teach and verify sessions, driven from the HMI.

The operator stands at the machine, not at a terminal, so every prompt and every
result belongs on the panel. This module is the state machine behind that: it
pulls frames, runs the software trigger, and exposes one JSON blob the page can
poll. No decisions live in the page.

    empty  -> keep the field clear, learn the background
    collect-> pass good product; every trigger adds a sample
    teaching-> build the golden and save the recipe
    done   -> show what was learned

    verify -> pass anything; every trigger produces a verdict

Teaching happens through the same trigger path as inspection, deliberately. A
golden taught from hand-picked frames describes a delivery path that never
happens on the line, and then every real pack fails.
"""

import threading
import time
import traceback

import cv2
import numpy as np

import inspect_core
from inspect_core import Roi, grade, save, teach
from trigger import Gate, SoftwareTrigger

EMPTY_SECONDS = 8.0            # long enough to average out belt texture
COLLECT_TIMEOUT = 180.0        # give up waiting for product rather than hang
MIN_EMPTY_FRAMES = 6


class Session(threading.Thread):
    """One teach or verify run. Poll `state()` for everything the page needs."""

    def __init__(self, get_frame, mode="teach", product="", recipe="",
                 expected="", samples=8, golden=None, roi=None, gate=None):
        super().__init__(daemon=True)
        self.get_frame = get_frame
        self.mode = mode
        self.product = product
        self.recipe = recipe
        self.expected = expected
        self.want = max(inspect_core.MIN_SAMPLES, int(samples))
        self.golden = golden
        self.roi = roi or Roi()
        self.trig = SoftwareTrigger(gate=gate or Gate())

        self.lock = threading.Lock()
        self.phase = "starting"
        self.message = "Starting"
        self.hint = ""
        self.progress = 0.0
        self.samples = []
        self.stop_flag = False
        self.error = ""
        self.result = None
        self.verdicts = []
        self.counts = {"pass": 0, "fail": 0}
        self.started = time.time()

    # ------------------------------------------------------------------ state
    def _set(self, phase, message, hint="", progress=0.0):
        with self.lock:
            self.phase = phase
            self.message = message
            self.hint = hint
            self.progress = round(min(max(progress, 0.0), 1.0), 3)

    def state(self):
        with self.lock:
            d = {
                "mode": self.mode, "phase": self.phase, "message": self.message,
                "hint": self.hint, "progress": self.progress,
                "samples": len(self.samples), "want": self.want,
                "error": self.error, "counts": dict(self.counts),
                "elapsed": round(time.time() - self.started, 1),
                "product": self.product, "recipe": self.recipe,
                "expected": self.expected,
                "verdicts": self.verdicts[-8:],
            }
        t = self.trig
        d["trigger"] = {"armed": t.armed, "presence": round(t.score, 4),
                        "centring": round(t.centring, 4),
                        "enter": t.enter, "fires": t.count}
        if self.result:
            d["result"] = self.result
        return d

    def stop(self):
        self.stop_flag = True

    # ------------------------------------------------------------------- frames
    def _frame(self, timeout=4.0):
        """Newest frame as BGR, or None. Never raises - a dropped camera is normal."""
        deadline = time.time() + timeout
        while time.time() < deadline and not self.stop_flag:
            raw = self.get_frame()
            if raw:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            time.sleep(0.05)
        return None

    # --------------------------------------------------------------------- run
    def run(self):
        try:
            if self.mode == "verify":
                self._verify()
            else:
                self._teach()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            self._set("error", "Something went wrong", self.error)

    def _learn_empty(self):
        self._set("empty", "Keep the belt clear",
                  "Learning the empty field - do not pass anything yet", 0.0)
        frames, t0 = [], time.time()
        while time.time() - t0 < EMPTY_SECONDS and not self.stop_flag:
            f = self._frame()
            if f is not None:
                frames.append(f)
            self._set("empty", "Keep the belt clear",
                      "Learning the empty field - do not pass anything yet",
                      (time.time() - t0) / EMPTY_SECONDS)
            time.sleep(0.12)
        if len(frames) < MIN_EMPTY_FRAMES:
            raise RuntimeError(f"only {len(frames)} frames from the camera - is it connected?")
        # Keep the last few: the earliest can catch the operator's hand leaving.
        self.trig.learn_empty(frames[-12:])

    def _collect(self, on_fire, phase, message, hint):
        t0 = time.time()
        while not self.stop_flag and time.time() - t0 < COLLECT_TIMEOUT:
            f = self._frame()
            if f is None:
                self._set(phase, "Waiting for the camera", "No frames arriving", 0.0)
                continue
            shot = self.trig.feed(f)
            if shot:
                if on_fire(shot) is False:
                    return
            self._set(phase, message, hint, self._progress())
        if not self.stop_flag:
            raise RuntimeError("timed out waiting for product")

    def _progress(self):
        return len(self.samples) / self.want if self.want else 0.0

    def _teach(self):
        self._learn_empty()

        def got(shot):
            self.samples.append(shot["frame"])
            return len(self.samples) < self.want

        self._set("collect", f"Pass the good product",
                  f"0 of {self.want} captured", 0.0)
        self._collect(got, "collect", "Pass the good product",
                      f"Pass one at a time - {self.want} samples needed")
        if self.stop_flag:
            self._set("stopped", "Stopped", "", 0.0)
            return

        self._set("teaching", "Learning", "Building the reference", 0.98)
        g = teach(self.samples, roi=self.roi, product=self.product or "product",
                  recipe=self.recipe or "recipe", expected=self.expected)
        path = save(g)
        self.golden = g
        self.result = {
            "saved": path.name, "samples": g.samples,
            "expected": g.expected, "max_offset": g.max_offset,
            "limits": {k: v for k, v in g.limits.items()},
            "mean": {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in g.mean.items()},
        }
        self._set("done", "Taught", f"Saved as {path.name}", 1.0)

    def _verify(self):
        if self.golden is None:
            raise RuntimeError("verify needs a taught recipe")
        self._learn_empty()

        def got(shot):
            v = grade(shot["frame"], self.golden)
            key = "pass" if v.ok else "fail"
            self.counts[key] += 1
            with self.lock:
                self.verdicts.append({
                    "n": shot["index"], "ok": v.ok,
                    "reasons": v.reasons[:3], "ms": v.ms,
                    "match": round(v.measured.get("match", 0), 4),
                    "at": time.strftime("%H:%M:%S"),
                })
            return True

        self._set("verify", "Pass any product", "Good product passes, wrong batch fails", 0.0)
        try:
            self._collect(got, "verify", "Pass any product",
                          "Good product passes, wrong batch fails")
        except RuntimeError:
            self._set("verify", "Pass any product", "Idle - still watching", 0.0)
