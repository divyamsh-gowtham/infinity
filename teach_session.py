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

import pathlib
import shutil
import threading
import time
import traceback

import cv2
import numpy as np

import inspect_core
from inspect_core import Roi, TeachError, grade, metrics, save, teach, to_gray
from trigger import Gate, SoftwareTrigger

# Every frame the machine actually learned from is written here. Without this
# there was no way to answer "what did it see?" after a bad teach - the samples
# lived only in memory and the operator was left with eight rejects and no
# explanation.
SAMPLES = pathlib.Path(__file__).resolve().parent / "debug" / "samples"

EMPTY_SECONDS = 8.0            # long enough to average out belt texture
COLLECT_TIMEOUT = 180.0        # teaching gives up waiting for product; verify never does
PREFLIGHT_WAIT = 45.0          # how long teach waits for product to appear in the window
MIN_EMPTY_FRAMES = 6

# The learned empty field, kept across sessions and restarts. See
# SoftwareTrigger.load_reference for why it is not relearned every time.
EMPTY_REF = pathlib.Path(__file__).resolve().parent / "config" / "empty_ref.png"


class Session(threading.Thread):
    """One teach or verify run. Poll `state()` for everything the page needs."""

    def __init__(self, get_frame, mode="teach", product="", recipe="",
                 expected="", samples=8, golden=None, roi=None, gate=None,
                 rotate=0, relearn=False, ocr_min_ratio=None):
        super().__init__(daemon=True)
        self.get_frame = get_frame
        self.mode = mode
        self.product = product
        self.recipe = recipe
        self.expected = expected
        self.want = max(inspect_core.MIN_SAMPLES, int(samples))
        self.golden = golden
        self.roi = roi or Roi()
        self.rotate = int(rotate)
        self.relearn = bool(relearn)
        self.ocr_min_ratio = ocr_min_ratio
        self.trig = SoftwareTrigger(gate=gate or Gate())

        self.lock = threading.Lock()
        self.phase = "starting"
        self.message = "Starting"
        self.hint = ""
        self.progress = 0.0
        self.samples = []
        self.stop_flag = False
        self.error = ""
        self.detail = {}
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
                "detail": dict(self.detail),
                "product": self.product, "recipe": self.recipe,
                "expected": self.golden.expected if self.golden else self.expected,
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
            elif self.mode == "learn":
                self._learn_empty()
                self._set("done", "Empty field learned",
                          "The belt background is saved and will be reused", 1.0)
            else:
                self._teach()
        except TeachError as exc:
            # Expected, actionable refusal - not a crash. The operator gets the
            # reason and what to do, not a traceback.
            self.error = exc.message
            self.detail = exc.detail
            self._set("refused", exc.message, exc.advice, 0.0)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            self._set("error", "Something went wrong", self.error)

    def _learn_empty(self):
        if not self.relearn and self.trig.load_reference(EMPTY_REF):
            return                                  # learned before; reuse it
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
        self.trig.save_reference(EMPTY_REF)

    def _collect(self, on_fire, phase, message, hint, timeout=COLLECT_TIMEOUT):
        """
        Feed frames to the trigger until told to stop.

        `timeout=None` runs until Stop. Verify MUST use that: with the teaching
        timeout it quietly exited after three minutes without product and left
        the panel saying "still watching" while inspecting nothing - on a demo
        stand, one quiet spell and the machine is dead with no indication.
        """
        t0 = time.time()
        while not self.stop_flag and (timeout is None or time.time() - t0 < timeout):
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

    def _preflight(self):
        """
        Wait for readable product in the window before teaching from it.

        This is the check whose absence cost eight samples: the window held
        blank bench, every threshold came out of sensor noise, and the machine
        then rejected the very product it had been taught on.

        It WAITS rather than sampling one instant. On a running belt a single
        frame is empty most of the time, and a teach that refused because the
        operator pressed the button between two packs would be maddening.
        """
        t0, last = time.time(), {}
        while not self.stop_flag and time.time() - t0 < PREFLIGHT_WAIT:
            f = self._frame()
            if f is None:
                raise RuntimeError("no frames from the camera")
            win = self.roi.crop(to_gray(f))
            m = metrics(win)
            last = {"edge_pct": round(m["edge_pct"], 3), "std": round(float(win.std()), 1)}
            if (m["edge_pct"] >= inspect_core.MIN_EDGE_PCT
                    and float(win.std()) >= inspect_core.MIN_TEMPLATE_STD):
                return
            self._set("preflight", "Put the product in view",
                      "Waiting to see the printed code in the read window",
                      (time.time() - t0) / PREFLIGHT_WAIT)
            time.sleep(0.15)
        if self.stop_flag:
            return
        raise TeachError(
            "Nothing readable in the window",
            "Point the read window at the printed code, focus the lens and "
            "add light, then try again.", last)

    def _save_samples(self):
        """Keep the frames that were taught from, so a bad teach is explainable."""
        try:
            if SAMPLES.exists():
                shutil.rmtree(SAMPLES)
            SAMPLES.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(self.samples):
                cv2.imwrite(str(SAMPLES / f"sample{i:02d}.jpg"), f)
                cv2.imwrite(str(SAMPLES / f"window{i:02d}.png"),
                            self.roi.crop(to_gray(f)))
        except Exception as exc:                       # never fail a teach on this
            print(f"[teach] could not save samples: {exc}", flush=True)

    def _teach(self):
        # Empty field first, product second - the reverse asked the operator to
        # put product in view and then, seconds later, to clear the belt.
        self._learn_empty()
        if self.stop_flag:
            self._set("stopped", "Stopped", "", 0.0)
            return
        self._preflight()
        if self.stop_flag:
            self._set("stopped", "Stopped", "", 0.0)
            return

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
        self._save_samples()
        g = teach(self.samples, roi=self.roi, product=self.product or "product",
                  recipe=self.recipe or "recipe", expected=self.expected,
                  rotate=self.rotate, search_margin=0.15,
                  ocr_min_ratio=self.ocr_min_ratio)
        path = save(g)
        self.golden = g
        self.result = {
            "saved": path.name, "samples": g.samples,
            "expected": g.expected, "max_offset": g.max_offset,
            "ocr_conf": g.ocr_conf, "ocr_agreement": g.ocr_agreement,
            "rotate": g.rotate,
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
                o = v.ocr or {}
                self.verdicts.append({
                    "n": shot["index"], "ok": v.ok,
                    "reasons": v.reasons[:3], "ms": v.ms,
                    "match": round(v.measured.get("match", 0), 4),
                    "read": o.get("read", o.get("text", "")),
                    "ocr_ratio": o.get("ratio"), "ocr_conf": o.get("conf"),
                    # The batch check's OWN verdict. The page must not rederive
                    # it from the ratio: that ignored the per-token test and
                    # showed a green card next to a FAIL row.
                    "ocr_ok": o.get("ok") if o.get("checked") else None,
                    "ocr_worst": o.get("worst_token"), "ocr_field": o.get("worst_field", ""),
                    "fields": o.get("fields", {}),
                    "found": v.found or {},
                    "at": time.strftime("%H:%M:%S"),
                })
            return True

        self._set("verify", "Inspecting", "Good product passes, wrong batch fails", 0.0)
        self._collect(got, "verify", "Inspecting",
                      "Good product passes, wrong batch fails", timeout=None)
        self._set("stopped", "Stopped", "Inspection ended", 0.0)
