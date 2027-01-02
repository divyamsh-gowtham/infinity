#!/usr/bin/env python3
"""
ProInspect counter service.

Watches the belt camera, counts every product that passes the gate, reads the
batch code printed on it, and serves the live view plus one JSON status the
run screen polls. Camera-only counting remains the default; an optional GPIO
proximity trigger can authorize each inspection without changing the dashboard.

    /status                        everything the run screen shows, one JSON
    /stream.mjpg                   live MJPEG - UVC frames passed through untouched
    /snapshot.jpg                  single frame
    /run/start?product=&recipe=    begin a run, counting from zero (idempotent
                                   for the same job, so a page reload keeps the count);
                                   &conveyor=1 also asks the conveyor to start
                                   (/run/start, /run/stop, /motor/clear_fault: this machine
                                   only, Host 127.0.0.1/localhost, header X-ProInspect-Panel: 1;
                                   start/stop answer with the drive's reply under "motor")
    /run/stop                      end the run; the count stays readable
    /run/reset                     zero the count of the current run
    /gate/set?x=&y=&w=&h=          where to watch, normalised 0..1 (tap-to-place)
    /belt/learn                    re-learn the empty belt over the next half second
    /config?enter=&leave=          detection thresholds (presence 0..1)
    /ocr/last.jpg?n=               the code patch that was read for pack n
    /ocr/frame.jpg                 the full frame of the last read, boxes drawn

The UVC camera already produces MJPEG, so the stream is a passthrough and costs
almost nothing. Detection decodes each frame at 1/4 size in grey (about 2 ms).
Only the one frame chosen per pack is decoded at full size, for the reader.
"""

import atexit
import collections
import concurrent.futures
import json
import math
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import unquote_plus

import cv2
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ocr
import barcode
import count as piece_count
try:
    import motor_control
except Exception as _motor_exc:    # the counter must come up without it
    motor_control = None
    print("[counter] motor control unavailable: %s" % _motor_exc, flush=True)

try:
    import Jetson.GPIO as GPIO
except Exception as _gpio_exc:
    GPIO = None
    print("[counter] Jetson.GPIO unavailable: proximity input disabled: %s" % _gpio_exc, flush=True)

try:                                           # USB3 Vision (Hikrobot) cameras
    import gi
    gi.require_version("Aravis", "0.8")
    from gi.repository import Aravis
except Exception as _aravis_exc:
    Aravis = None
    print("[counter] Aravis unavailable: industrial USB3 cameras disabled: %s" % _aravis_exc, flush=True)

try:
    import ppocr
except Exception as _exc:                      # tensorrt missing: CPU reader only
    ppocr = None
    print("[counter] GPU OCR unavailable: %s" % _exc, flush=True)

try:
    import gpuimg                              # frames and OCR preprocessing on the GPU (NPP)
    if not gpuimg.available():
        raise RuntimeError("NPP/CUDA not usable")
except Exception as _exc:
    gpuimg = None
    print("[counter] GPU image path unavailable: %s" % _exc, flush=True)

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = HERE / "config"
GATE_FILE = CONFIG / "gate.json"
BELT_FILE = CONFIG / "belt.png"
RUN_FILE = CONFIG / "run.json"
THRESH_FILE = CONFIG / "counter.json"
CATALOGUE = HERE / "ui" / "data" / "products.json"
CAMERA_FILE = CONFIG / "camera.json"
CODEWIN_FILE = CONFIG / "code_window.json"   # per product: where the code sits on the pack
MOTOR_FILE = CONFIG / "motor.json"           # conveyor drive settings, see motor_control.py
DEBUG_DIR = HERE / "debug" / "packs"
DEBUG_PACKS = 6                    # ring of recent pack frames kept on disk
DEBUG_ON = os.environ.get("PROINSPECT_DEBUG", "1") != "0"

PORT = int(os.environ.get("PROINSPECT_PORT", "8080"))
BY_PATH = "/dev/v4l/by-path"
BY_ID = "/dev/v4l/by-id"

# Full sensor resolution, because the reader needs pixels: at 1280x720 the
# batch code on the real pouch was ~10 px tall and unreadable; at 2592x1944 it
# is ~27 px. The camera delivers it at 30 fps over USB 2 (measured 155 KB/frame).
CAM_W, CAM_H = [int(v) for v in os.environ.get("PROINSPECT_CAM", "2592x1944").lower().split("x")]
# The presence test works on a ~320 px wide grey decode whatever the camera size.
WORK_REDUCE = 8 if CAM_W >= 2400 else 4 if CAM_W >= 1200 else 2
# Above this width the panel is sent a 1/4-size re-encode instead of the raw
# UVC frame: WebKit would spend ~80 ms decoding each 2592x1944 JPEG.
TRANSCODE_ABOVE = 1600
TRANSCODE = CAM_W > TRANSCODE_ABOVE
SERVE_W, SERVE_H = (CAM_W // 4, CAM_H // 4) if TRANSCODE else (CAM_W, CAM_H)
STREAM_QUALITY = 72

# Every frame is analysed; the panel is only sent this many. WebKit 2.48 here
# composites on the GPU (measured 2026-10-23), so a 648x486 frame costs it a
# few ms; 8 fps looked choppy, 15 (every 2nd camera frame) reads as live.
STREAM_FPS = 15 if TRANSCODE else 12
# Capture path: "gst" runs the UVC MJPEG stream through the NVJPG decoder and
# the VIC scaler in hardware and hands the service a ready grey work image and
# a ready panel JPEG - the CPU never touches a pixel. "v4l2ctl" is the plain
# CPU path it falls back to if the hardware pipeline will not start.
CAPTURE = os.environ.get("PROINSPECT_CAPTURE", "gst")
GST_PIPELINE = (
    "v4l2src device={node} io-mode=2 ! image/jpeg,width={w},height={h},framerate=30/1 ! "
    "tee name=raw "
    "raw. ! queue max-size-buffers=3 leaky=downstream ! appsink name=rawsink sync=false max-buffers=3 drop=true "
    "raw. ! queue max-size-buffers=3 leaky=downstream ! jpegparse ! nvv4l2decoder mjpeg=1 ! tee name=dec "
    "dec. ! queue max-size-buffers=2 leaky=downstream ! nvvidconv ! "
    "video/x-raw,format=GRAY8,width={ww},height={wh} ! appsink name=worksink sync=false max-buffers=2 drop=true "
    "dec. ! queue max-size-buffers=2 leaky=downstream ! nvvidconv ! "
    "video/x-raw(memory:NVMM),width={sw},height={sh} ! nvjpegenc quality={q} ! "
    "appsink name=panelsink sync=false max-buffers=2 drop=true "
    # the decoded full-size frame itself (NV12, system memory) for the reader:
    # no JPEG is ever decoded on the CPU, the frame goes straight to the GPU.
    # Getting it out of NVMM costs nvvidconv a 7.5 MB copy per frame, so the
    # valve only opens while a pack is in (or approaching) the gate.
    "dec. ! queue max-size-buffers=2 leaky=downstream ! valve name=fullvalve drop=true ! nvvidconv ! "
    # async=false: a sink behind a closed valve must not hold up preroll
    "video/x-raw,format=NV12 ! appsink name=fullsink sync=false async=false max-buffers=2 drop=true"
)


def _nv12_of(sample):
    """(bytes, width, height) of a GStreamer NV12 sample, or None."""
    if sample is None:
        return None
    try:
        buf = sample.get_buffer()
        st = sample.get_caps().get_structure(0)
        return buf.extract_dup(0, buf.get_size()), int(st.get_value("width")), int(st.get_value("height"))
    except Exception:
        return None
WORK_W, WORK_H = CAM_W // WORK_REDUCE, CAM_H // WORK_REDUCE
# Fixed focus: continuous autofocus parked the lens at 1023 (its far end) over
# a featureless belt, and every pack came through blurred. The belt plane
# measured near 140; /camera/focus sweeps for the exact value with a pack in view.
FOCUS_DEFAULT = 140
CONTROL_ALLOWLIST = ("focus_absolute", "focus_automatic_continuous", "auto_exposure",
                     "exposure_time_absolute", "exposure_dynamic_framerate", "brightness",
                     "contrast", "gamma", "sharpness", "backlight_compensation",
                     "power_line_frequency", "white_balance_automatic",
                     "gain_db", "light_adapt", "ae_target", "ae_gain_max_db", "frame_rotate")   # industrial cameras only
GENICAM_ONLY = ("gain_db", "light_adapt", "ae_target", "ae_gain_max_db", "frame_rotate")   # not V4L2: never sent to a UVC camera

# Room-light adaptation (industrial camera). The belt, with nothing on it, is
# held at ae_target grey levels. The exposure the operator chose is the longest
# allowed (it sets the motion blur), so the camera first changes gain, goes to
# a shorter exposure when the room gets brighter than gain 0 can absorb, and
# stops at ae_gain_max_db when the room gets too dark.
AE_TARGET = 70.0
AE_GAIN_MAX_DB = 18.0
AE_FRAMES = 20                     # belt-only frames averaged per decision (~0.33 s at 60 fps)
AE_DEADBAND = 0.08                 # leave the camera alone within 8% of target
AE_SETTLE_FRAMES = 8               # frames to wait after a change before measuring again
WATCHDOG_SECONDS = 6.0             # no frame for this long -> capture child killed
STALE_SECONDS = 3.0                # no frame for this long -> reported offline
RESCAN_SECONDS = 2.0

# proximity sensor
# Optional industrial trigger input. It is deliberately OFF by default so the
# original camera-only counter remains unchanged until the electrical interface
# and the Jetson header pin have been verified on the actual machine.
PROXIMITY_TRIGGER = os.environ.get("PROINSPECT_PROXIMITY_TRIGGER", "0") == "1"
PROXIMITY_PIN = int(os.environ.get("PROINSPECT_PROXIMITY_PIN", "15"))
PROXIMITY_ACTIVE_LOW = os.environ.get("PROINSPECT_PROXIMITY_ACTIVE_LOW", "0") == "1"
# How long an entry signal waits for the camera to see that pouch. Set it a
# little above the travel time from the entry sensor to the camera view.
PROXIMITY_PENDING_SECONDS = float(os.environ.get("PROINSPECT_PROXIMITY_PENDING_SECONDS", "3.0"))
# Second sensor, after the camera: its OFF edge means the pouch has left. It has
# its own switch, so the entry sensor can be used before this one is proven.
EXIT_TRIGGER = os.environ.get("PROINSPECT_EXIT_TRIGGER", "0") == "1"
EXIT_PIN = int(os.environ.get("PROINSPECT_EXIT_PIN", "7"))
EXIT_ACTIVE_LOW = os.environ.get("PROINSPECT_EXIT_ACTIVE_LOW",
                                 os.environ.get("PROINSPECT_PROXIMITY_ACTIVE_LOW", "0")) == "1"
ZONE_SECONDS = float(os.environ.get("PROINSPECT_ZONE_SECONDS", "15"))   # entry to exit takes at most this long
SENSOR_POLL_SECONDS = 0.005
SENSOR_DEBOUNCE_SAMPLES = 3        # a level must hold this many polls (~15 ms) to count
SENSOR_STUCK_SECONDS = 20.0        # "pouch present" longer than this is reported as a warning
SENSOR_LATE_SECONDS = 0.3          # an entry signal this soon after the camera saw the pouch is the same pouch
SENSOR_MISSES = 3                  # consecutive misses before a sensor is reported as faulty


class ProximitySensor:
    """
    One optional GPIO pouch sensor (BOARD pin numbers, input only).

    A small thread polls the pin, so a short gap between pouches is not lost
    between two camera frames. update() returns every edge since the last call.
    """

    def __init__(self, pin=PROXIMITY_PIN, active_low=PROXIMITY_ACTIVE_LOW, enabled=PROXIMITY_TRIGGER, name="entry"):
        self.pin = pin
        self.name = name
        self.active_low = active_low
        self.enabled = bool(enabled)
        self.available = False
        self.detected = False
        self.since = time.time()
        self.last_error = ""
        self._raw = None             # level being debounced; None = nothing read yet
        self._same = 0
        self._started = False        # False until the first stable level: that one is not an edge
        self._events = collections.deque(maxlen=256)
        self._stop = threading.Event()
        self._thread = None
        if not self.enabled:
            return
        if GPIO is None:
            self.last_error = "Jetson.GPIO is not installed"
            print("[proximity] %s: trigger requested but Jetson.GPIO is unavailable" % name, flush=True)
            return
        try:
            GPIO.setmode(GPIO.BOARD)
            GPIO.setup(self.pin, GPIO.IN)
            self.available = True
            print("[proximity] %s enabled: BOARD pin %d, active_%s" %
                  (name, self.pin, "low" if self.active_low else "high"), flush=True)
        except Exception as exc:
            self.last_error = str(exc)
            print("[proximity] %s: GPIO setup failed: %s" % (name, exc), flush=True)
            return
        self._thread = threading.Thread(target=self._poll, daemon=True, name="sensor-" + name)
        self._thread.start()

    def _poll(self):
        while not self._stop.wait(SENSOR_POLL_SECONDS):
            try:
                value = GPIO.input(self.pin)
            except Exception as exc:
                if str(exc) != self.last_error:
                    print("[proximity] %s: read failed: %s" % (self.name, exc), flush=True)
                self.last_error = str(exc)
                self._stop.wait(0.5)
                continue
            self.last_error = ""
            self.sample((value == GPIO.LOW) if self.active_low else (value == GPIO.HIGH), time.time())

    def sample(self, present, now):
        """One reading. An edge is recorded once the new level has held."""
        if present != self._raw:
            self._raw, self._same = present, 1
        else:
            self._same += 1
        if self._same != SENSOR_DEBOUNCE_SAMPLES:
            return
        if not self._started:
            self._started = True
            self.detected, self.since = present, now
        elif present != self.detected:
            self.detected, self.since = present, now
            self._events.append((now, present))

    def update(self):
        """{"detected", "events"}: events are (time, True = pouch arrived / False = pouch gone)."""
        events = []
        while self._events:
            events.append(self._events.popleft())
        return {"detected": self.detected, "events": events}

    def status(self):
        return {
            "enabled": self.enabled,
            "available": self.available,
            "pin": self.pin,
            "active_low": self.active_low,
            "detected": self.detected,
            "since": round(time.time() - self.since, 1),
            "last_error": self.last_error,
        }

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if GPIO is not None and self.available:
            self.available = False
            try:
                GPIO.cleanup(self.pin)
            except Exception:
                pass


class PouchZone:
    """
    The pouches between the entry and the exit sensor, oldest first.

    The entry sensor adds a pouch, the camera gives it its number, the exit
    sensor removes the oldest one. The camera stays the safety net: a pouch it
    sees without an entry signal is still inspected, and is counted as a miss
    of the sensor. So a dead or unplugged sensor never lets a pouch through
    uninspected, it only raises a warning.
    """

    def __init__(self, has_exit=False):
        self.has_exit = has_exit
        self.lock = threading.Lock()
        self.items = []              # {"at": entry time or None, "n": pack number or None, "seen_at"}
        self.entry_missed = self.exit_missed = self.not_seen = self.uninspected = 0      # totals of this run
        self._entry_run = self._exit_run = 0                          # consecutive misses

    def enter(self, t):
        with self.lock:
            last = self.items[-1] if self.items else None
            if last and last["at"] is None and 0 <= t - last["seen_at"] <= SENSOR_LATE_SECONDS:
                last["at"] = t       # the camera was a moment earlier than the sensor
                self.entry_missed -= 1
                self._entry_run = 0
                return
            self.items.append({"at": t, "n": None, "seen_at": None, "late": False})

    def waiting(self):
        """Pouches announced by the entry sensor that the camera has not seen yet."""
        with self.lock:
            return sum(1 for i in self.items if i["n"] is None and not i["late"])

    def confirm(self, n, now):
        """The camera sees pack n. True when the entry sensor had announced it."""
        with self.lock:
            for i in self.items:
                if i["n"] is None and not i["late"]:
                    i["n"], i["seen_at"] = n, now
                    self._entry_run = 0
                    return True
            self.items.append({"at": None, "n": n, "seen_at": now, "late": False})
            self.entry_missed += 1
            self._entry_run += 1
            return False

    def leave(self):
        """The exit sensor cleared: the oldest pouch has left. Returns it, or None."""
        with self.lock:
            self._exit_run = 0
            gone = self.items.pop(0) if self.items else None
            if gone is not None and gone["n"] is None:
                self.uninspected += 1
            return gone

    def done(self, n):
        """Inspection of pack n is over. Without an exit sensor it also leaves the zone here."""
        if self.has_exit:
            return
        with self.lock:
            self.items = [i for i in self.items if i["n"] != n]

    def expire(self, now):
        with self.lock:
            keep = []
            for i in self.items:
                if i["n"] is None and not i["late"] and now - i["at"] > PROXIMITY_PENDING_SECONDS:
                    i["late"] = True
                    self.not_seen += 1
                    print("[proximity] entry signal, but the camera saw no pouch within %.1f s" %
                          PROXIMITY_PENDING_SECONDS, flush=True)
                    if not self.has_exit:
                        continue
                if now - (i["at"] if i["at"] is not None else i["seen_at"]) > ZONE_SECONDS:
                    if self.has_exit and i["n"] is not None:
                        self.exit_missed += 1
                        self._exit_run += 1
                        print("[proximity] pack %d never reached the exit sensor" % i["n"], flush=True)
                    continue
                keep.append(i)
            self.items = keep

    def status(self):
        with self.lock:
            return {"inside": len(self.items), "entry_missed": self.entry_missed,
                    "exit_missed": self.exit_missed, "not_seen_by_camera": self.not_seen,
                    "uninspected": self.uninspected,
                    "entry_faulty": self._entry_run >= SENSOR_MISSES,
                    "exit_faulty": self._exit_run >= SENSOR_MISSES}


# Presence is measured on the reduced grey decode (~320 px wide).
LEARN_FRAMES = 15                  # ~half a second of clear belt
BLOB_MIN_AREA = 0.004              # of the frame, before a moving region is boxed
BLOB_LEVELS = 25                   # grey levels a pixel must differ to count
BLOB_UNION_FRACTION = 0.10         # a changed region this big (vs the largest) is part of the pack
EDGE_BAND = 0.03                   # border strip (fraction of the frame) that must stay clear of the pack
EDGE_FILL = 0.05                   # share of a strip that may change before the pack counts as cut off
SHIFT_CLAMP = 40.0                 # max global brightness drift compensated

# Reading: fire as soon as the pack has been wholly in view for this many
# frames, so the read lands while the pack is still under the camera.
INSIDE_FRAMES = 2
TRANSIT_MAX_SECONDS = 10.0         # a pack parked this long is read with what we have
# With the GPU reader a read costs ~100 ms, so several frames of one transit
# are read and the best result kept: motion blur on one frame is not the end
# of the pack. Tesseract gets two attempts at most.
GPU_ATTEMPTS = 6
# Orientations the GPU reader tries on a code window / the whole pack. Each line
# is already read both ways up (no 180-degree classifier engine), so 270 is the
# 90 pass turned over; PROINSPECT_READ_ROTATIONS=0,90 drops it (see bench/).
READ_ROTATIONS = tuple(int(x) for x in os.environ.get("PROINSPECT_READ_ROTATIONS", "0,90,270").split(",") if x.strip())
# Stop reading as soon as every label field the recipe lists has been found in
# this look (the extra rotations and tiles only re-read the same words). A look
# that stopped early and does not end in a clean PASS is redone in full, so a
# FAIL is never decided on a shortened look.  PROINSPECT_EARLY_STOP=0 turns it off.
EARLY_STOP = os.environ.get("PROINSPECT_EARLY_STOP", "1") != "0"
# While a newer pack is already waiting, a look starts no further OCR pass after
# this long and is judged on what it has read: a missing field is a FAIL, never
# a PASS. With nothing waiting a look takes the time it needs. 0 = no limit.
LOOK_SECONDS = float(os.environ.get("PROINSPECT_LOOK_SECONDS", "0.7"))
GPU_ATTEMPT_GAP = 0.1              # seconds between reads of the same pack
BARCODE_PACK_BUDGET_MS = 1200      # barcode search on the pack box
BARCODE_FRAME_BUDGET_MS = 400      # then the whole frame, only if the box found none
# The first read waits until the pack's centre is in this middle band of the
# view (fraction of the frame), so the label is whole and the pack is steady.
# A pack that never gets there is still read when the gate clears.
CENTRE_BAND = (0.30, 0.70)
OVERSIZE_AREA = 0.25               # a cut-off pack covering this much of the view is read as it passes
OVERSIZE_BAND = (0.15, 0.85)       # ... with its visible part this near the middle
MIN_PACK_AREA = 0.10               # smaller than this is not a pack: never chosen as the frame to read
# A further look at a pack is only queued while the reader has nothing
# waiting: a look that would sit behind other looks reads a stale frame late,
# and delays the next pack's first result. The first look of every pack and
# the final look when the gate clears are always queued.
READER_QUEUE = 4                   # looks waiting at most; the reader never holds more
SHARP_FRACTION = 0.8               # a look is only worth firing on a frame near the sharpest seen
PACK_PAD = 0.05                    # grow the pack box before locating print
DISPLAY_GAMMA = 0.8                # <1 lifts the shadows of the pack picture shown on screen
LEGIBLE_CONF = 35.0                # below this and not code-shaped: nothing legible


def enhance_for_display(img, max_w=0):
    """
    The pack picture as the operator should see it: levels stretched so a dark
    exposure shows its whole range, plus a little gamma lift. Display only; the
    reader always works on the original frame.
    """
    if img is None or img.size == 0:
        return img
    if max_w and img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, int(img.shape[0] * max_w / img.shape[1])), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lo, hi = np.percentile(g[::3, ::3], (1.0, 99.7))
    hi = max(hi, lo + 40.0)                         # never blow up a flat, empty frame
    x = np.arange(256, dtype=np.float32)
    lut = np.clip((x - lo) / (hi - lo), 0.0, 1.0) ** DISPLAY_GAMMA * 255.0
    return cv2.LUT(img, lut.astype(np.uint8))


# ------------------------------------------------------------------ discovery
def list_cameras(pinned=True):
    """Capture nodes that emit MJPEG, in stable by-path order."""
    usb_names = {}
    try:
        for n in os.listdir(BY_ID):
            usb_names[os.path.realpath(os.path.join(BY_ID, n))] = n
    except OSError:
        pass
    try:
        names = sorted(os.listdir(BY_PATH))
    except OSError:
        names = []
    nodes = [(usb_names.get(os.path.realpath(os.path.join(BY_PATH, n)), n),
              os.path.realpath(os.path.join(BY_PATH, n))) for n in names]
    if not nodes:
        nodes = [("", "/dev/video%d" % i) for i in range(16)
                 if os.path.exists("/dev/video%d" % i)]
    found, seen = [], set()
    for name, node in nodes:
        if node in seen or not os.path.exists(node):
            continue
        seen.add(node)
        try:
            out = subprocess.run(["v4l2-ctl", "-d", node, "--list-formats"],
                                 capture_output=True, text=True, timeout=6).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        if "MJPG" not in out:
            continue                       # metadata node, or a raw-only sensor
        try:
            info = subprocess.run(["v4l2-ctl", "-d", node, "--info"],
                                  capture_output=True, text=True, timeout=6).stdout
            card = [l.split(":", 1)[1].strip() for l in info.splitlines()
                    if "Card type" in l][0]
        except Exception:
            card = name or node
        found.append({"node": node, "id": name, "name": card})
    found = list_aravis_cameras() + found      # the industrial camera is the default
    want = os.environ.get("PROINSPECT_CAMERA", "").strip().lower()
    if want and pinned:
        hit = [c for c in found if want in (c["id"] + " " + c["name"]).lower()]
        if hit:
            return hit
    return found


def list_aravis_cameras():
    """USB3 Vision / GigE Vision industrial cameras (Hikrobot etc.) seen by Aravis."""
    if Aravis is None or os.environ.get("PROINSPECT_ARAVIS", "1") == "0":
        return []
    try:
        Aravis.update_device_list()
        found = []
        for i in range(Aravis.get_n_devices()):
            dev_id = Aravis.get_device_id(i)
            model = Aravis.get_device_model(i) or dev_id
            vendor = Aravis.get_device_vendor(i) or ""
            found.append({"node": "aravis:" + dev_id, "id": dev_id, "backend": "aravis",
                          "name": ("%s %s" % (vendor, model)).strip()})
        return found
    except Exception as exc:
        print("[counter] aravis scan failed: %s" % exc, flush=True)
        return []


def _placeholder(title, msg):
    """A labelled frame beats a broken <img> on a factory panel."""
    img = np.full((SERVE_H, SERVE_W, 3), 24, np.uint8)
    cv2.rectangle(img, (2, 2), (SERVE_W - 3, SERVE_H - 3), (60, 70, 78), 1)
    cv2.putText(img, title, (40, SERVE_H // 2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 170, 185), 2, cv2.LINE_AA)
    cv2.putText(img, msg[:70], (40, SERVE_H // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 128, 142), 1, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpg.tobytes() if ok else b""


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ------------------------------------------------------------------- counting
class ProductCounter:
    """
    Counts products crossing a gate, from frames alone.

    A reference image of the empty belt is learned (median of a few frames, so
    a hand or a pack caught during learning is rejected). Presence is how much
    the gate differs from that reference. Two thresholds with a settle count
    give hysteresis: one threshold chatters when a pack sits right on it and
    would count it several times.

        IDLE --- presence >= enter for `settle` frames ---> COUNT (+1, disarm)
          ^                                                    |
          '------ presence < leave for `clear` frames ---------'  (re-arm, adapt)

    The count goes up the moment the pack ARRIVES, which is what an operator
    watching the panel expects. Re-arming needs the gate to empty again, so a
    pack that stops in the gate and moves on is still one pack.

    Global brightness drift (auto-exposure, a shadow across the whole belt) is
    removed before the test, estimated from the part of the frame outside the
    gate so a pack in the gate does not cancel itself out.
    """

    def __init__(self, gate, enter=0.055, leave=0.030, settle=2, clear=3, adapt=0.02):
        self.gate = dict(gate)
        self.enter, self.leave = enter, leave
        self.settle, self.clear, self.adapt = settle, clear, adapt
        self.learn_frames = LEARN_FRAMES
        self._base = (settle, clear, adapt)
        self.lock = threading.Lock()
        self.ref = None
        self.learn_buf = None
        self.above = self.below = 0
        self.armed = True
        self.presence = 0.0
        self.shift = 0.0
        self.in_gate = False
        self.track = None            # normalised bbox of the moving region
        self.frames = 0
        self.count_seq = 0           # how many packs this counter has seen
        self.events = collections.deque(maxlen=200)   # per-pack enter/exit frame numbers, for belt timing
        self._ev = None
        self.on_count = None         # callback(now)
        self.last_work_shape = None

    # -- geometry ----------------------------------------------------------
    def _gate_px(self, shape):
        h, w = shape[:2]
        g = self.gate
        x0, y0 = int(g["x"] * w), int(g["y"] * h)
        x1, y1 = int((g["x"] + g["w"]) * w), int((g["y"] + g["h"]) * h)
        x1, y1 = max(x1, x0 + 4), max(y1, y0 + 4)
        return x0, y0, min(x1, w), min(y1, h)

    def set_gate(self, gate):
        with self.lock:
            self.gate = dict(gate)
            self.above = self.below = 0

    def scale_frame_rate(self, ratio):
        """
        The settle/clear/adapt/learn counts are frames, tuned at ~30 fps. At a
        different frame rate keep the same durations: ratio = fps / 30.
        """
        ratio = max(1.0, float(ratio))
        settle, clear, adapt = self._base
        with self.lock:
            self.settle = max(settle, int(round(settle * ratio)))
            self.clear = max(clear, int(round(clear * ratio)))
            self.adapt = adapt / ratio
            self.learn_frames = max(LEARN_FRAMES, int(round(LEARN_FRAMES * ratio)))
            self.above = self.below = 0

    # -- learning ----------------------------------------------------------
    def start_learning(self):
        with self.lock:
            self.learn_buf = []

    def learning(self):
        return self.learn_buf is not None

    def learn_progress(self):
        return (len(self.learn_buf) / self.learn_frames) if self.learn_buf is not None else 1.0

    def load_reference(self, path):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False
        with self.lock:
            self.ref = img.astype(np.float32)
        return True

    def save_reference(self, path):
        with self.lock:
            ref = None if self.ref is None else np.clip(self.ref, 0, 255).astype(np.uint8)
        if ref is None:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), ref))

    # -- per frame ---------------------------------------------------------
    _REDUCED_GRAY = {2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
                     8: cv2.IMREAD_REDUCED_GRAYSCALE_8}

    @staticmethod
    def work_from_jpeg(jpg, reduce=None):
        """Grey, reduced size, straight out of the JPEG decoder."""
        flag = ProductCounter._REDUCED_GRAY[reduce or WORK_REDUCE]
        return cv2.imdecode(np.frombuffer(jpg, np.uint8), flag)

    def feed(self, work, now=None):
        """Offer one work frame. Returns True when a product was just counted."""
        if work is None:
            return False
        now = time.time() if now is None else now
        with self.lock:
            self.frames += 1
            self.last_work_shape = work.shape
            if self.learn_buf is not None:
                self.learn_buf.append(work)
                if len(self.learn_buf) >= self.learn_frames:
                    self.ref = np.median(np.stack(self.learn_buf), axis=0).astype(np.float32)
                    self.learn_buf = None
                    self.above = self.below = 0
                    self.armed = True
                return False
            if self.ref is None or self.ref.shape != work.shape:
                # No reference yet (or a resolution change): learn from what we see.
                self.learn_buf = [work]
                return False

            d = work.astype(np.float32) - self.ref
            x0, y0, x1, y1 = self._gate_px(work.shape)
            outside = np.ones(work.shape, bool)
            outside[y0:y1, x0:x1] = False
            if not outside.any():
                # The gate fills the frame, so there is no "outside" to meter
                # the lighting drift on (flicker, light-level changes) and it
                # read as a product on an empty belt. Use the frame's edge ring.
                hh, ww = work.shape[:2]
                m = max(2, int(0.06 * min(hh, ww)))
                outside[:m, :] = True; outside[-m:, :] = True
                outside[:, :m] = True; outside[:, -m:] = True
            # Brightness drift is a whole-frame quantity: the median of every
            # 4th pixel each way agrees with the full median to 0.03 grey
            # levels (measured) and costs an eighth of the time, every frame.
            ds, os_ = d[::4, ::4], outside[::4, ::4]
            shift = float(np.median(ds[os_])) if os_.any() else 0.0
            shift = max(-SHIFT_CLAMP, min(SHIFT_CLAMP, shift))
            d -= shift
            self.shift = shift
            ad = np.abs(d)
            score = float(ad[y0:y1, x0:x1].mean() / 255.0)
            self.presence = score

            # Where is the moving thing? Largest blob of strong difference,
            # anywhere in the frame, so the panel can box it as it approaches.
            mask = (ad > BLOB_LEVELS).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            self.track = self._largest_box(mask)

            counted = False
            if score >= self.enter:
                self.below = 0
                self.above += 1
                self.in_gate = self.above >= self.settle
                if self.armed and self.above >= self.settle:
                    self.armed = False
                    self.count_seq += 1
                    counted = True
                    self._ev = {"seq": self.count_seq, "enter_frame": self.frames - self.above + 1,
                                "enter_t": now, "path": []}
            else:
                self.above = 0
                if score < self.leave:
                    self.below += 1
                    if self.below >= self.clear:
                        self.in_gate = False
                        self.armed = True
                        if self._ev is not None:
                            self._ev["exit_frame"] = self.frames - self.below + 1
                            self._ev["exit_t"] = now
                            self.events.append(self._ev)
                            self._ev = None
                        # Only an unambiguous clear updates the reference:
                        # adapting with a pack in the gate would teach the pack
                        # into the belt and hide the next one.
                        self.ref = (1 - self.adapt) * self.ref + self.adapt * work.astype(np.float32)
            if self._ev is not None and self.track is not None and len(self._ev["path"]) < 600:
                t = self.track
                self._ev["path"].append((self.frames, now, t["x"] + t["w"] / 2.0, t["y"] + t["h"] / 2.0, t["w"], t["h"]))
            cb = self.on_count if counted else None
        if cb:
            cb(now)
        return counted

    @staticmethod
    def _largest_box(mask):
        """
        Box of the product: the union of every sizeable changed region, not just
        the largest. A pale label on a pale belt leaves the pack in pieces, and
        the biggest piece alone under-sizes the pack. `edge` says the changed
        area touches the frame border, i.e. the pack is not wholly in view.
        """
        h, w = mask.shape
        n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        big = float(areas.max())
        if big < BLOB_MIN_AREA * w * h:
            return None
        keep = [i + 1 for i, a in enumerate(areas) if a >= max(BLOB_MIN_AREA * w * h, BLOB_UNION_FRACTION * big)]
        x0 = min(int(stats[i, cv2.CC_STAT_LEFT]) for i in keep)
        y0 = min(int(stats[i, cv2.CC_STAT_TOP]) for i in keep)
        x1 = max(int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) for i in keep)
        y1 = max(int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) for i in keep)
        t = max(2, int(EDGE_BAND * min(h, w)))
        strips = (mask[:t, :], mask[-t:, :], mask[:, :t], mask[:, -t:])
        edge = any(int(np.count_nonzero(sx)) >= EDGE_FILL * sx.size for sx in strips)
        return {"x": round(x0 / w, 4), "y": round(y0 / h, 4),
                "w": round((x1 - x0) / w, 4), "h": round((y1 - y0) / h, 4), "edge": edge}

    def snapshot(self):
        with self.lock:
            return self.in_gate, self.armed, self.track, self.count_seq

    def status(self):
        with self.lock:
            return {
                "presence": round(self.presence, 4),
                "shift": round(self.shift, 1),
                "in_gate": self.in_gate,
                "armed": self.armed,
                "track": self.track,
                "learning": self.learn_buf is not None,
                "learn_progress": round(self.learn_progress(), 2),
                "has_reference": self.ref is not None,
                "enter": self.enter, "leave": self.leave,
                "frames": self.frames,
            }


# ----------------------------------------------------------------------- run
class _MotorUnavailable:
    """Stands in for the drive controller when motor_control cannot be used."""

    def __init__(self, why):
        self.why = why

    def _no(self):
        return {"accepted": False, "reason": "motor control unavailable: " + self.why, "state": "UNAVAILABLE"}

    request_start = request_stop = _no

    def clear_fault(self):
        return {"ok": False, "state": "UNAVAILABLE", "cleared": False}

    def status(self):
        return {"mode": "unavailable", "hardware_enabled": False, "simulated": False, "available": False,
                "state": "UNAVAILABLE", "label": "Motor control unavailable", "connected": False,
                "stale": False, "fault": self.why, "last_error": "", "errors": 0, "last_ok_at": None,
                "request": {"kind": "none"}, "drive": None, "config_problems": [], "port": None}

    def close(self):
        pass


class RunState:
    """The job being counted, persisted so a service restart keeps the tally."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.active = False
        self.product = self.recipe = ""
        self.expected = ""           # the code this batch should carry
        self.rotate = 0              # orientation hint for the reader
        self.started_at = 0.0
        self.count = 0
        self.last_count_at = 0.0
        self.recent = []             # timestamps of recent counts, for the rate
        self._load()

    def _load(self):
        try:
            d = json.loads(self.path.read_text())
            self.active = bool(d.get("active"))
            self.product = str(d.get("product", ""))
            self.recipe = str(d.get("recipe", ""))
            self.expected = str(d.get("expected", ""))
            self.rotate = int(d.get("rotate", 0))
            self.started_at = float(d.get("started_at", 0.0))
            self.count = int(d.get("count", 0))
            self.last_count_at = float(d.get("last_count_at", 0.0))
        except (OSError, ValueError, TypeError):
            pass

    def _save_locked(self):
        d = {"active": self.active, "product": self.product, "recipe": self.recipe,
             "expected": self.expected, "rotate": self.rotate,
             "started_at": self.started_at, "count": self.count,
             "last_count_at": self.last_count_at}
        try:
            _atomic_write(self.path, json.dumps(d, indent=1))
        except OSError as exc:
            print("[counter] could not persist run: %s" % exc, flush=True)

    def start(self, product, recipe, expected="", rotate=0):
        """Returns (snapshot, is_new_job)."""
        with self.lock:
            same = self.active and product == self.product and recipe == self.recipe
            if not same:
                self.active = True
                self.product, self.recipe = product, recipe
                self.started_at = time.time()
                self.count = 0
                self.last_count_at = 0.0
                self.recent = []
            self.expected, self.rotate = expected, int(rotate or 0)
            self._save_locked()
            return self._snapshot_locked(), not same

    def stop(self):
        with self.lock:
            self.active = False
            self._save_locked()
            return self._snapshot_locked()

    def reset(self):
        with self.lock:
            self.count = 0
            self.last_count_at = 0.0
            self.recent = []
            self.started_at = time.time() if self.active else self.started_at
            self._save_locked()
            return self._snapshot_locked()

    def bump(self, now):
        with self.lock:
            if not self.active:
                return
            self.count += 1
            self.last_count_at = now
            self.recent.append(now)
            self.recent = [t for t in self.recent if now - t <= 60.0]
            self._save_locked()

    def _snapshot_locked(self):
        now = time.time()
        recent = [t for t in self.recent if now - t <= 60.0]
        return {
            "active": self.active, "product": self.product, "recipe": self.recipe,
            "expected": self.expected, "rotate": self.rotate,
            "started_at": self.started_at,
            "elapsed": round(now - self.started_at, 1) if self.active and self.started_at else 0.0,
            "count": self.count,
            "last_count_at": self.last_count_at,
            "since_last": round(now - self.last_count_at, 1) if self.last_count_at else None,
            "per_min": len(recent),
        }

    def snapshot(self):
        with self.lock:
            return self._snapshot_locked()


# -------------------------------------------------------------------- camera
class Camera(threading.Thread):
    """One capture thread: v4l2-ctl streams MJPEG, we split it on SOI/EOI."""

    def __init__(self, info, on_frame, controls=None):
        super().__init__(daemon=True)
        self.info = info
        self.node = info["node"]
        self.name = info["name"]
        self.on_frame = on_frame
        self.controls = dict(controls or {})
        self.cond = threading.Condition()
        self.jpg = None              # what the panel is served
        self.raw = None              # the latest full-size UVC frame
        self.seq = 0
        self.fps = 0.0
        self.online = False
        self.error = "starting"
        self.stamp = 0.0
        self.stop_flag = False
        self.proc = None

    def _publish(self, jpg, online, error="", fps=0.0):
        with self.cond:
            self.jpg = jpg
            self.seq += 1
            self.online = online
            self.error = error
            self.fps = fps
            self.stamp = time.time()
            self.cond.notify_all()

    def status(self):
        with self.cond:
            age = (time.time() - self.stamp) if self.stamp else None
            stale = self.online and age is not None and age > STALE_SECONDS
            return {"name": self.name, "node": self.node, "id": self.info.get("id", ""),
                    "online": self.online and not stale,
                    "fps": 0.0 if stale else round(self.fps, 1),
                    "error": ("stalled - no frame for %.0fs" % age) if stale else self.error}

    def wait_frame(self, seq, timeout=1.0):
        with self.cond:
            while self.seq == seq or self.jpg is None:
                if not self.cond.wait(timeout=timeout):
                    return None
            return self.jpg, self.seq

    def apply_controls(self, controls=None):
        """Push V4L2 controls to the device; also remembered for the next reopen."""
        if controls:
            self.controls.update(controls)
        if not self.controls:
            return True
        arg = ",".join("%s=%s" % (k, v) for k, v in self.controls.items() if k not in GENICAM_ONLY)
        if not arg:
            return True
        try:
            p = subprocess.run(["v4l2-ctl", "-d", self.node, "--set-ctrl=" + arg],
                               capture_output=True, text=True, timeout=6)
            if p.returncode != 0 or p.stderr.strip():
                print("[counter] controls %s: %s" % (arg, (p.stderr or p.stdout).strip()[:120]), flush=True)
            return p.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("[counter] controls failed: %s" % exc, flush=True)
            return False

    @staticmethod
    def _for_panel(frame):
        """The frame as the panel should get it: raw when small, 1/4 re-encode when not."""
        if not TRANSCODE:
            return frame
        img = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if img is None:
            return frame
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
        return enc.tobytes() if ok else frame

    def _stream(self, proc):
        buf = bytearray()
        # A hair under the period: frames arrive every 33.3 ms and a strict
        # 66.7 ms test skipped every third one, serving 10 fps instead of 15.
        min_dt = 1.0 / STREAM_FPS - 0.004
        last_pub, tick, count = 0.0, time.time(), 0
        got = False
        while not self.stop_flag:
            chunk = proc.stdout.read(65536)
            if not chunk:
                return got
            buf += chunk
            while True:
                i = buf.find(b"\xff\xd8")
                if i < 0:
                    del buf[:-1]
                    break
                j = buf.find(b"\xff\xd9", i + 2)
                if j < 0:
                    if i:
                        del buf[:i]
                    break
                frame = bytes(buf[i:j + 2])
                del buf[:j + 2]
                got = True
                now = time.time()
                count += 1
                self.raw = frame
                if now - tick >= 2.0:
                    self.fps = count / (now - tick)
                    tick, count = now, 0
                try:
                    self.on_frame(frame, now)
                except Exception as exc:          # a bad frame must not stop capture
                    print("[counter] frame error: %s" % exc, flush=True)
                if now - last_pub >= min_dt:
                    last_pub = now
                    self._publish(self._for_panel(frame), True, "", self.fps)
                else:
                    with self.cond:
                        self.stamp = now       # still alive, just not served
        return got

    def run(self):
        while not self.stop_flag:
            if not os.path.exists(self.node):
                self._publish(_placeholder("NO SIGNAL", "%s went away" % self.node),
                              False, "device removed")
                return
            print("[counter] opening %s (%s) %dx%d MJPG" % (self.name, self.node, CAM_W, CAM_H),
                  flush=True)
            self.apply_controls()
            proc = subprocess.Popen(
                ["v4l2-ctl", "-d", self.node,
                 "--set-fmt-video=width=%d,height=%d,pixelformat=MJPG" % (CAM_W, CAM_H),
                 "--stream-mmap", "--stream-to=-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            self.proc = proc
            # v4l2-ctl writes a progress byte per frame to stderr; an undrained
            # pipe fills, blocks, and silently stops the video.
            tail = []

            def drain(pipe, sink):
                try:
                    for line in iter(pipe.readline, b""):
                        t = line.decode(errors="replace").strip()
                        if t and not set(t) <= set("<>"):
                            sink.append(t)
                            del sink[:-5]
                except Exception:
                    pass
            threading.Thread(target=drain, args=(proc.stderr, tail), daemon=True).start()
            got = False
            try:
                got = self._stream(proc)
            finally:
                try:
                    proc.kill()
                except Exception:
                    pass
                self.proc = None
                err = tail[-1] if tail else ""
                if not got:
                    self._publish(_placeholder("NO SIGNAL", err or "no frames"),
                                  False, err or "no frames")
            time.sleep(1.5)


# ---------------------------------------------------------- aravis camera
ARAVIS_FPS = float(os.environ.get("PROINSPECT_ARAVIS_FPS", "60"))
RAW_QUALITY = 92                   # the reader gets this JPEG: keep the print crisp
# GenICam "BayerRG" (first pixel red) is OpenCV's BG code; the env flips it if
# a coloured object comes out with red and blue swapped.
_BAYER_SWAP = os.environ.get("PROINSPECT_BAYER_SWAP", "0") == "1"
_BAYER_CODES = {"BayerRG8": cv2.COLOR_BayerBG2BGR, "BayerBG8": cv2.COLOR_BayerRG2BGR,
                "BayerGR8": cv2.COLOR_BayerGB2BGR, "BayerGB8": cv2.COLOR_BayerGR2BGR}
_BAYER_FLIP = {cv2.COLOR_BayerBG2BGR: cv2.COLOR_BayerRG2BGR, cv2.COLOR_BayerRG2BGR: cv2.COLOR_BayerBG2BGR,
               cv2.COLOR_BayerGB2BGR: cv2.COLOR_BayerGR2BGR, cv2.COLOR_BayerGR2BGR: cv2.COLOR_BayerGB2BGR}


def _debayer(arr, fmt):
    """A GenICam 8-bit frame as BGR, or None for a pixel format we do not handle."""
    if fmt in _BAYER_CODES:
        code = _BAYER_CODES[fmt]
        return cv2.cvtColor(arr, _BAYER_FLIP[code] if _BAYER_SWAP else code)
    if fmt == "Mono8":
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return None


DEFLICKER = os.environ.get("PROINSPECT_DEFLICKER", "1") != "0"


class Deflicker:
    """
    Cancels mains-light flicker in a fast camera stream.

    A 50 Hz supply makes the belt light pulse at 100 Hz. Frames at 60 fps (or
    30) catch it 2/3 of a cycle (1/3) further along each time, so brightness
    repeats every 3 frames: any 3 consecutive frames sample the pulse at evenly
    spaced phases and their average is steady. A frame's flicker gain is
    therefore its own brightness over the average of the last three; dividing
    it out leaves the scene. Real changes (a pack entering) are slow against
    three frames, so they pass almost untouched. Without flicker the gain is 1.
    """

    def __init__(self, window=3, max_gap=0.05, limit=(0.15, 3.0)):
        self.window, self.max_gap, self.limit = window, max_gap, limit
        self.hist = collections.deque(maxlen=window)
        self.last = 0.0                   # time of the newest frame
        self.swing = 0.0                  # smoothed |gain - 1|, for status

    def gain(self, level, now):
        """level: the frame's mean brightness. Returns this frame's flicker gain."""
        if self.hist and now - self.last > self.max_gap:
            self.hist.clear()             # frames were dropped: the pattern is lost
        self.last = now
        self.hist.append(level)
        if len(self.hist) < self.window or level <= 1.0:
            return 1.0
        g = level / (sum(self.hist) / len(self.hist))
        g = max(self.limit[0], min(self.limit[1], g))
        self.swing += 0.05 * (abs(g - 1.0) - self.swing)
        return g


# The print runs sideways in the camera frame (top of the letters to the right),
# so the picture shown on the panel is turned this many degrees clockwise to
# read upright. It follows the camera mount, not the OCR's trial rotation.
THUMB_UPRIGHT_CW = int(os.environ.get("PROINSPECT_THUMB_ROTATE", "270"))


def _upright(img):
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(THUMB_UPRIGHT_CW % 360)
    return img if code is None else cv2.rotate(img, code)


def rotate_frame(img, deg):
    """Rotate a frame counter-clockwise by 0/90/180/270 degrees."""
    deg = int(deg or 0) % 360
    code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}.get(deg)
    return img if code is None else cv2.rotate(img, code)


class LazyJpeg:
    """
    One camera frame whose full-size JPEG is only made if somebody asks.

    At 60 fps there is no time to encode 5 MP per frame (~70 ms), and almost no
    frame is ever read: the counter works on a small grey image, and only the
    few frames kept for the reader are encoded - by the reader thread, on call.
    """

    def __init__(self, mosaic, fmt, scale=1.0, rot=0):
        self.rot = rot
        self._mosaic, self._fmt, self.scale = mosaic, fmt, scale   # scale > 1: a dark phase of the light, boosted
        self._jpg = None
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            if self._jpg is None:
                bgr = _debayer(self._mosaic, self._fmt)
                if abs(self.scale - 1.0) > 0.004:
                    bgr = cv2.convertScaleAbs(bgr, alpha=self.scale)     # undo this frame's flicker
                bgr = rotate_frame(bgr, self.rot)
                ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, RAW_QUALITY])
                if not ok:
                    raise ValueError("JPEG encode failed")
                self._jpg = enc.tobytes()
                self._mosaic = None            # the 5 MB mosaic is no longer needed
            return self._jpg


def work_from_mosaic(mosaic):
    """
    The counter's grey work image straight from the sensor mosaic: averaging
    each WORK_REDUCE block of a Bayer frame averages R, G and B equally, so no
    demosaic is needed (3 ms instead of ~25 ms).
    """
    return cv2.resize(mosaic, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)


class AravisCamera(threading.Thread):
    """
    Capture from a USB3 Vision industrial camera through Aravis at its own
    frame rate (ARAVIS_FPS, 60 on the MV-CS050). Per frame: one 5 MB copy out
    of the stream buffer and the small grey image for the counter, handed to
    on_work(work, LazyJpeg, now). The full-size JPEG is made only for frames the
    reader asks for; a panel-sized JPEG is published about STREAM_FPS times a
    second.
    """

    def __init__(self, info, on_work, controls=None):
        super().__init__(daemon=True)
        self.info = info
        self.node = info["node"]
        self.name = info["name"]
        self.dev_id = info["id"]
        self.on_work = on_work
        self.controls = dict(controls or {})
        self.cond = threading.Condition()
        self.jpg = None
        self._latest = None          # LazyJpeg of the newest frame
        self.seq = 0
        self.fps = 0.0
        self.online = False
        self.error = "starting"
        self.stamp = 0.0
        self.stop_flag = False
        self.proc = None             # kept for the supervisor's interface
        self.size = (0, 0)
        self._cam = None
        self._ctl_lock = threading.Lock()
        self.deflicker = Deflicker() if DEFLICKER else None
        self.ae_hold = False         # set by the service while a pack is in view: do not meter it
        self._ae_acc, self._ae_skip = [], 0
        self.ae = {"on": False, "level": 0.0, "target": 0.0, "exposure_us": 0.0, "gain_db": 0.0, "limit": ""}

    @property
    def raw(self):
        """The newest full-size frame as a JPEG (encoded on demand)."""
        lazy = self._latest
        return lazy() if lazy is not None else None

    def _publish(self, jpg, online, error="", fps=0.0):
        with self.cond:
            self.jpg = jpg
            self.seq += 1
            self.online = online
            self.error = error
            self.fps = fps
            self.stamp = time.time()
            self.cond.notify_all()

    def status(self):
        with self.cond:
            age = (time.time() - self.stamp) if self.stamp else None
            stale = self.online and age is not None and age > STALE_SECONDS
            return {"name": self.name, "node": self.node, "id": self.info.get("id", ""),
                    "online": self.online and not stale,
                    "fps": 0.0 if stale else round(self.fps, 1),
                    "error": ("stalled - no frame for %.0fs" % age) if stale else self.error,
                    "path": "aravis", "frame": list(self.size),
                    "flicker_pct": round(100.0 * self.deflicker.swing, 1) if self.deflicker else None,
                    "light": dict(self.ae)}

    def wait_frame(self, seq, timeout=1.0):
        with self.cond:
            while self.seq == seq or self.jpg is None:
                if not self.cond.wait(timeout=timeout):
                    return None
            return self.jpg, self.seq

    def apply_controls(self, controls=None):
        """Map the V4L2-style control names the UI and products use onto GenICam."""
        if controls:
            self.controls.update(controls)
        cam = self._cam
        if cam is None:
            return True                 # applied when the camera opens
        ok = True
        with self._ctl_lock:
            try:
                if "auto_exposure" in self.controls:
                    # UVC: 1 = manual, 3 = automatic
                    manual = int(self.controls["auto_exposure"]) == 1
                    cam.set_exposure_time_auto(Aravis.Auto.OFF if manual else Aravis.Auto.CONTINUOUS)
                if "exposure_time_absolute" in self.controls and \
                        int(self.controls.get("auto_exposure", 1)) == 1:
                    us = max(30.0, float(self.controls["exposure_time_absolute"]) * 100.0)  # 100 us units
                    # a frame can never be exposed longer than its period
                    cam.set_exposure_time(min(us, 0.95e6 / max(1.0, ARAVIS_FPS)))
                if "gain_db" in self.controls:
                    lo, hi = cam.get_gain_bounds()
                    cam.set_gain_auto(Aravis.Auto.OFF)
                    cam.set_gain(max(lo, min(hi, float(self.controls["gain_db"]))))
            except Exception as exc:
                print("[counter] aravis controls: %s" % exc, flush=True)
                ok = False
        return ok

    def _panel(self, mosaic, fmt, scale=1.0, rot=0):
        bgr = _debayer(mosaic, fmt)
        small = cv2.resize(bgr, (SERVE_W, SERVE_H), interpolation=cv2.INTER_AREA)
        if abs(scale - 1.0) > 0.004:
            small = cv2.convertScaleAbs(small, alpha=scale)
        small = rotate_frame(small, rot)
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
        return enc.tobytes() if ok else None

    def _ae_cap_us(self):
        """The longest exposure allowed: the operator's choice, never over a frame period."""
        chosen = float(self.controls.get("exposure_time_absolute", 15)) * 100.0
        return max(50.0, min(chosen, 0.95e6 / max(1.0, ARAVIS_FPS)))

    def _ae_step(self, cam, level):
        """Feed one frame's belt level; now and then nudge exposure/gain toward the target."""
        on = int(self.controls.get("light_adapt", 1)) != 0 and int(self.controls.get("auto_exposure", 1)) == 1
        self.ae["on"] = on
        if not on or self.ae_hold:
            self._ae_acc.clear()
            return
        if self._ae_skip > 0:
            self._ae_skip -= 1
            return
        self._ae_acc.append(level)
        if len(self._ae_acc) < AE_FRAMES:
            return
        lvl = sum(self._ae_acc) / len(self._ae_acc)
        self._ae_acc.clear()
        target = float(self.controls.get("ae_target", AE_TARGET))
        self.ae.update({"level": round(lvl, 1), "target": target})
        ratio = target / max(lvl, 1.0)
        if abs(ratio - 1.0) < AE_DEADBAND:
            self.ae["limit"] = ""
            return
        exp_us, gain_db = cam.get_exposure_time(), cam.get_gain()
        lo, hi = cam.get_gain_bounds()
        gmax = min(hi, float(self.controls.get("ae_gain_max_db", AE_GAIN_MAX_DB)))
        # exposure x gain is the light the sensor gets: move it a damped step
        step = max(0.7, min(1.4, ratio ** 0.6))
        power = exp_us * (10.0 ** (gain_db / 20.0)) * step
        cap = self._ae_cap_us()
        e = max(50.0, min(cap, power))
        g = max(1.0, power / e)
        limit = ""
        if 20.0 * math.log10(g) > gmax:
            g, limit = 10.0 ** (gmax / 20.0), "too dark: at maximum gain"
        elif e <= 50.0 and power < 50.0:
            limit = "too bright: at minimum exposure"
        new_db = max(lo, min(gmax, 20.0 * math.log10(g)))
        if abs(e - exp_us) > 1.0:
            cam.set_exposure_time(e)
        if abs(new_db - gain_db) > 0.05:
            cam.set_gain_auto(Aravis.Auto.OFF)
            cam.set_gain(new_db)
        self.ae.update({"exposure_us": round(e), "gain_db": round(new_db, 1), "limit": limit})
        self._ae_skip = AE_SETTLE_FRAMES

    def _session(self):
        cam = Aravis.Camera.new(self.dev_id)
        self._cam = cam
        stream = None
        try:
            try:
                cam.set_pixel_format_from_string("BayerRG8")
            except Exception:
                pass
            try:
                cam.set_frame_rate(ARAVIS_FPS)
            except Exception as exc:
                print("[counter] aravis frame rate: %s" % exc, flush=True)
            self.apply_controls()
            stream = cam.create_stream(None, None)
            payload = cam.get_payload()
            for _ in range(12):
                stream.push_buffer(Aravis.Buffer.new_allocate(payload))
            fmt = cam.get_pixel_format_as_string()
            if fmt not in _BAYER_CODES and fmt != "Mono8":
                raise RuntimeError("unsupported pixel format %s" % fmt)
            cam.start_acquisition()
            self.ae.update({"exposure_us": round(cam.get_exposure_time()), "gain_db": round(cam.get_gain(), 1),
                            "target": float(self.controls.get("ae_target", AE_TARGET))})
            print("[counter] opened %s %dx%d %s at %.0f fps" % (self.name, cam.get_sensor_size().width,
                  cam.get_sensor_size().height, fmt, cam.get_frame_rate()), flush=True)
            min_dt = 1.0 / STREAM_FPS - 0.004
            last_pub, tick, count, bad = 0.0, time.time(), 0, 0
            panel_cv, panel_job, panel_stop = threading.Condition(), [None], [False]

            def panel_worker():
                while True:
                    with panel_cv:
                        while panel_job[0] is None and not panel_stop[0]:
                            panel_cv.wait(0.5)
                        if panel_stop[0]:
                            return
                        job, panel_job[0] = panel_job[0], None      # newest only
                    try:
                        penc = self._panel(*job)
                        if penc:
                            self._publish(penc, True, "", self.fps)
                    except Exception as exc:
                        print("[counter] panel frame: %s" % exc, flush=True)
            threading.Thread(target=panel_worker, daemon=True, name="panel").start()
            while not self.stop_flag:
                buf = stream.timeout_pop_buffer(1000000)
                if buf is None:
                    bad += 1
                    if bad >= 5:
                        raise RuntimeError("no frame for 5 s")
                    continue
                try:
                    if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                        continue
                    bad = 0
                    w, h = buf.get_image_width(), buf.get_image_height()
                    mosaic = np.frombuffer(buf.get_data(), np.uint8)[:w * h].reshape(h, w).copy()
                finally:
                    stream.push_buffer(buf)       # the stream may refill it from here on
                self.size = (w, h)
                now = time.time()
                count += 1
                if now - tick >= 2.0:
                    self.fps = count / (now - tick)
                    tick, count = now, 0
                rot = int(self.controls.get("frame_rotate", 0))
                work = rotate_frame(work_from_mosaic(mosaic), rot)
                scale = 1.0
                if self.deflicker is not None:
                    scale = 1.0 / self.deflicker.gain(float(cv2.mean(work)[0]), now)
                    if abs(scale - 1.0) > 0.004:
                        work = cv2.convertScaleAbs(work, alpha=scale)
                try:
                    self._ae_step(cam, float(np.median(work[::2, ::2])))   # median: glare patches must not set the exposure
                except Exception as exc:
                    print("[counter] light adaptation: %s" % exc, flush=True)
                lazy = LazyJpeg(mosaic, fmt, scale, rot)
                self._latest = lazy
                try:
                    self.on_work(work, lazy, now)
                except Exception as exc:              # a bad frame must not stop capture
                    print("[counter] frame error: %s" % exc, flush=True)
                if now - last_pub >= min_dt:
                    last_pub = now
                    # the panel image (debayer, resize, encode: ~10 ms) is made
                    # off this thread so a frame is never held past its 16.7 ms
                    with panel_cv:
                        panel_job[0] = (mosaic, fmt, scale, rot)
                        panel_cv.notify()
                else:
                    with self.cond:
                        self.stamp = now
        finally:
            try:
                with panel_cv:
                    panel_stop[0] = True
                    panel_cv.notify()
            except NameError:
                pass                              # failed before the loop was set up
            try:
                cam.stop_acquisition()
            except Exception:
                pass
            self._cam = None
            del stream, cam

    def run(self):
        if Aravis is None:
            self._publish(_placeholder("NO SIGNAL", "Aravis not installed"), False, "Aravis not installed")
            return
        while not self.stop_flag:
            err = ""
            try:
                self._session()
            except Exception as exc:
                err = str(exc) or exc.__class__.__name__
                print("[counter] %s: %s" % (self.name, err), flush=True)
            if self.stop_flag:
                return
            self._publish(_placeholder("NO SIGNAL", err or "camera stopped"), False, err or "stopped")
            time.sleep(1.5)
            if not any(c["id"] == self.dev_id for c in list_aravis_cameras()):
                self._publish(_placeholder("NO SIGNAL", "%s went away" % self.name), False, "device removed")
                return


# ------------------------------------------------------------ gst camera
class GstCamera(threading.Thread):
    """
    Hardware capture. One GStreamer pipeline: the UVC MJPEG frames are tee'd
    raw (kept for the reader, untouched), decoded once by NVJPG, then scaled by
    the VIC into the grey work image for the counter and into the panel-sized
    frame that the hardware JPEG encoder compresses for the stream.

    The three appsinks fire on GStreamer's own threads; the work callback runs
    the counter (about a millisecond) and matches its frame to the raw JPEG by
    presentation timestamp so the reader gets the full-quality original.
    """

    def __init__(self, info, on_work, controls=None):
        super().__init__(daemon=True)
        self.info = info
        self.node = info["node"]
        self.name = info["name"]
        self.on_work = on_work
        self.controls = dict(controls or {})
        self.cond = threading.Condition()
        self.jpg = None              # what the panel is served
        self.raw = None              # the latest full-size UVC frame
        self.seq = 0
        self.fps = 0.0
        self.online = False
        self.error = "starting"
        self.stamp = 0.0
        self.stop_flag = False
        self.proc = None             # kept for the supervisor's interface
        self.failed = False
        self.fail_reason = ""        # why the hardware pipeline gave up (status)
        self._ring = collections.OrderedDict()     # pts -> raw jpeg
        self._full_ring = collections.OrderedDict()   # pts -> decoded NV12 sample (held, not copied)
        self.full = None                          # the latest decoded full-size sample
        self._full_n = 0
        self._valve = None
        self._full_open = False
        self._count = 0
        self._tick = time.time()
        self._panel_n = 0
        self._panel_every = max(1, int(round(30.0 / STREAM_FPS)))

    # same interface as Camera ------------------------------------------------
    def _publish(self, jpg, online, error="", fps=0.0):
        with self.cond:
            self.jpg = jpg
            self.seq += 1
            self.online = online
            self.error = error
            self.fps = fps
            self.stamp = time.time()
            self.cond.notify_all()

    def status(self):
        with self.cond:
            age = (time.time() - self.stamp) if self.stamp else None
            stale = self.online and age is not None and age > STALE_SECONDS
            return {"name": self.name, "node": self.node, "id": self.info.get("id", ""),
                    "online": self.online and not stale,
                    "fps": 0.0 if stale else round(self.fps, 1),
                    "error": ("stalled - no frame for %.0fs" % age) if stale else self.error,
                    "path": "hardware", "full_frames": self._full_n}

    def wait_frame(self, seq, timeout=1.0):
        with self.cond:
            while self.seq == seq or self.jpg is None:
                if not self.cond.wait(timeout=timeout):
                    return None
            return self.jpg, self.seq

    def apply_controls(self, controls=None):
        if controls:
            self.controls.update(controls)
        if not self.controls:
            return True
        arg = ",".join("%s=%s" % (k, v) for k, v in self.controls.items() if k not in GENICAM_ONLY)
        if not arg:
            return True
        try:
            p = subprocess.run(["v4l2-ctl", "-d", self.node, "--set-ctrl=" + arg],
                               capture_output=True, text=True, timeout=6)
            if p.returncode != 0 or p.stderr.strip():
                print("[counter] controls %s: %s" % (arg, (p.stderr or p.stdout).strip()[:120]), flush=True)
            return p.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("[counter] controls failed: %s" % exc, flush=True)
            return False

    # appsink callbacks ---------------------------------------------------------
    def _on_raw(self, sink):
        from gi.repository import Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        data = buf.extract_dup(0, buf.get_size())
        self.raw = data
        self._ring[int(buf.pts)] = data
        while len(self._ring) > 16:
            self._ring.popitem(last=False)
        return Gst.FlowReturn.OK

    def _on_full(self, sink):
        from gi.repository import Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        # Keep a reference to the decoder's buffer, no copy: the bytes are only
        # pulled out for the few frames the reader actually looks at.
        self.full = sample
        self._full_n += 1
        self._full_ring[int(sample.get_buffer().pts)] = sample
        while len(self._full_ring) > 6:
            self._full_ring.popitem(last=False)
        return Gst.FlowReturn.OK

    def want_full(self, flag):
        """Open or close the full-frame branch; cheap to call every frame."""
        flag = bool(flag)
        if flag == self._full_open or self._valve is None:
            return
        self._full_open = flag
        try:
            self._valve.set_property("drop", not flag)
        except Exception as exc:
            print("[counter] full-frame valve: %s" % exc, flush=True)

    def _full_near(self, pts):
        """The decoded frame for this timestamp, or the nearest within 100 ms, or None."""
        sample = self._full_ring.get(pts)
        if sample is not None:
            return sample
        best, best_dt = None, 100 * 1000 * 1000
        for p, smp in self._full_ring.items():
            dt = abs(p - pts)
            if dt < best_dt:
                best, best_dt = smp, dt
        return best

    def gray_full(self):
        """The latest full-size luma plane from the hardware decoder, or None."""
        self.want_full(True)
        nv = _nv12_of(self.full)
        if nv is None:
            return None
        data, w, h = nv
        return np.frombuffer(data, np.uint8)[:w * h].reshape(h, w)

    def _on_work(self, sink):
        from gi.repository import Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        st = sample.get_caps().get_structure(0)
        w, h = st.get_value("width"), st.get_value("height")
        ok, mi = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            arr = np.frombuffer(mi.data, np.uint8)
            stride = mi.size // h
            work = arr[:stride * h].reshape(h, stride)[:, :w].copy()
        finally:
            buf.unmap(mi)
        now = time.time()
        self._count += 1
        if now - self._tick >= 2.0:
            self.fps = self._count / (now - self._tick)
            self._tick, self._count = now, 0
        with self.cond:
            self.stamp = now
            self.online = True
            self.error = ""
        raw = self._ring.get(int(buf.pts)) or self.raw
        full = self._full_near(int(buf.pts))
        try:
            self.on_work(work, raw, now, full)
        except Exception as exc:
            print("[counter] frame error: %s" % exc, flush=True)
        return Gst.FlowReturn.OK

    def _on_panel(self, sink):
        from gi.repository import Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        self._panel_n += 1
        if self._panel_n % self._panel_every == 0:
            buf = sample.get_buffer()
            self._publish(buf.extract_dup(0, buf.get_size()), True, "", self.fps)
        return Gst.FlowReturn.OK

    def run(self):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        while not self.stop_flag:
            if not os.path.exists(self.node):
                self._publish(_placeholder("NO SIGNAL", "%s went away" % self.node),
                              False, "device removed")
                return
            self.apply_controls()
            desc = GST_PIPELINE.format(node=self.node, w=CAM_W, h=CAM_H, ww=WORK_W, wh=WORK_H,
                                       sw=SERVE_W, sh=SERVE_H, q=STREAM_QUALITY)
            print("[counter] opening %s (%s) %dx%d MJPG via NVJPG" % (self.name, self.node, CAM_W, CAM_H),
                  flush=True)
            try:
                pipe = Gst.parse_launch(desc)
            except Exception as exc:
                print("[counter] gst pipeline refused: %s" % exc, flush=True)
                self.failed = True
                self.fail_reason = "pipeline refused: %s" % exc
                self._publish(_placeholder("NO SIGNAL", "hardware pipeline refused"), False, str(exc))
                return
            for name, cb in (("rawsink", self._on_raw), ("worksink", self._on_work),
                             ("panelsink", self._on_panel), ("fullsink", self._on_full)):
                sink = pipe.get_by_name(name)
                sink.set_property("emit-signals", True)
                sink.connect("new-sample", cb)
            self._valve = pipe.get_by_name("fullvalve")
            self._full_open = False
            bus = pipe.get_bus()
            pipe.set_state(Gst.State.PLAYING)
            started = time.time()
            got_any = False
            err = ""
            while not self.stop_flag:
                msg = bus.timed_pop_filtered(500 * Gst.MSECOND, Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        e, dbg = msg.parse_error()
                        err = str(e.message)
                        print("[counter] gst error: %s" % err, flush=True)
                    else:
                        err = "end of stream"
                    break
                if self.stamp > started:
                    got_any = True
                elif time.time() - started > 8.0:
                    err = "no frames from the hardware pipeline"
                    break
                if not os.path.exists(self.node):
                    err = "device removed"
                    break
            pipe.set_state(Gst.State.NULL)
            if not got_any:
                self.failed = True
                self.fail_reason = err or "no frames"
                self._publish(_placeholder("NO SIGNAL", err or "no frames"), False, err or "no frames")
                return                     # supervisor falls back to the CPU path
            self._publish(_placeholder("NO SIGNAL", err or "reopening"), False, err or "reopening")
            time.sleep(1.5)


# -------------------------------------------------------------------- reader
def _sharpness(gray):
    """Variance of the Laplacian normalised by contrast: blur, not brightness."""
    if gray is None or gray.size < 64:
        return 0.0
    denom = max(float(gray.std()), 1.0)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var() / (denom * denom))


_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")
_BATCH_RE = re.compile(r"\b[A-Z]\d{6}\b")
_PRICE_RE = re.compile(r"\b\d{2,4}\.\d{2}\b")
_KINDS = (("date", _DATE_RE), ("batch", _BATCH_RE), ("price", _PRICE_RE))


def _kind_of(value):
    """What sort of value a label keyword is: a date, a batch id, a price, or plain text."""
    v = value.upper().replace("O", "0")
    for kind, rx in _KINDS:
        m = rx.fullmatch(v)
        if m:
            return kind
    return None


def _label_of(raw, sample):
    """The printed label in front of a value ("Date Of Packing"), from the recipe's sample text."""
    for line in (sample or "").split("\n"):
        i = line.upper().find(raw.upper())
        if i >= 0:
            lab = re.sub(r"(?i)[\s:.\-]*(rs\.?)?[\s:.\-]*$", "", line[:i]).strip()
            if lab:
                return lab
    if re.fullmatch(r"(?i)\d+(\.\d+)?\s?(kg|g|gm|ml|l)", raw.strip()):
        return "Net weight"
    return {"date": "Date", "batch": "Batch No", "price": "Price"}.get(_kind_of(raw), "Product")


def inspect_details(batch, hits, texts):
    """
    Every label detail the recipe lists, checked against everything read off the
    pack (all looks so far): "ok" when it was read, "wrong" when a different
    value of the same kind (another date, batch id or price) was read in its
    place, "unread" when nothing of the kind was read. Returned in catalogue
    order as {"label", "expected", "read", "state"}.
    """
    raws = batch.get("kw_raw") or []
    expected_by_kind = {}
    for raw in raws:
        k = _kind_of(raw)
        if k:
            expected_by_kind.setdefault(k, set()).add(raw.upper().replace("O", "0"))
    seen_tokens = {}
    for t in texts:
        up = str(t).upper().replace("O", "0")
        for kind, rx in _KINDS:
            for tok in rx.findall(up):
                seen_tokens.setdefault(kind, collections.Counter())[tok] += 1
    out = []
    for raw in raws:
        sq = ocr.squash(raw)
        f = {"label": _label_of(raw, batch.get("sample", "")), "expected": raw, "read": "", "state": "unread"}
        if sq in hits:
            f["state"], f["read"] = "ok", raw
        else:
            kind = _kind_of(raw)
            others = [tok for tok, _n in (seen_tokens.get(kind) or collections.Counter()).most_common()
                      if tok not in expected_by_kind.get(kind, set())] if kind else []
            if others:
                f["state"], f["read"] = "wrong", others[0]
        out.append(f)
    return out


def judge(v, dstate, fields, bc_text, exp_ean, batch_name=""):
    """
    One verdict from the two inspections, the barcode and the label details.
    PASS needs every inspection that applies to pass; anything else is FAIL and
    says which one(s) and why.

        barcode      details      result
        ok           ok           PASS
        ok           wrong        FAIL  WRONG DETAILS
        ok           not read     FAIL  DETAILS NOT READ
        wrong        ok           FAIL  WRONG BARCODE
        wrong        wrong        FAIL  WRONG BARCODE . WRONG DETAILS
        wrong        not read     FAIL  WRONG BARCODE . DETAILS NOT READ
        none read    ok           FAIL  NO BARCODE READ
        none read    wrong/unread FAIL  both reasons
        (no EAN set) ok           PASS  (details only)
        (no EAN set) wrong/unread FAIL
        ok           (none taught) PASS (barcode only)
    """
    bstate = "none"
    if exp_ean:
        bstate = "ok" if bc_text == exp_ean else ("wrong" if bc_text else "missing")
    if dstate == "none" and bstate == "none":
        return v, {"barcode": {"state": bstate}, "details": {"state": dstate, "fields": fields}}
    reasons, why = [], []
    if bstate == "wrong":
        reasons.append("WRONG BARCODE")
        why.append("barcode %s, expected %s" % (bc_text, exp_ean))
    elif bstate == "missing":
        reasons.append("NO BARCODE READ")
        why.append("no barcode read, expected %s" % exp_ean)
    if dstate == "wrong":
        reasons.append("WRONG DETAILS")
    elif dstate == "incomplete":
        reasons.append("DETAILS NOT READ")
    for f in fields:
        if f["state"] == "wrong":
            why.append("%s read %s, expected %s" % (f["label"], f["read"], f["expected"]))
        elif f["state"] == "unread" and dstate != "ok":
            why.append("%s not read" % f["label"])
    ok = not reasons
    out = {"state": "pass" if ok else "fail",
           "batch": batch_name if (ok or dstate in ("ok", "wrong")) else "",
           "id": v.get("id", ""), "text": v.get("text") or exp_ean,
           "evidence": "; ".join(why) if why else ("barcode " + exp_ean if exp_ean else v.get("evidence", "")),
           "headline": (" \u00b7 ".join(reasons) if reasons else
                        " \u00b7 ".join(x for x in ("BARCODE OK" if bstate == "ok" else "",
                                                    "DETAILS OK" if dstate == "ok" else "") if x)),
           "barcode_state": bstate, "details_state": dstate}
    if bstate in ("wrong", "missing"):
        out["barcode_fail"] = "wrong" if bstate == "wrong" else "missing"
    return out, {"barcode": {"state": bstate, "read": bc_text, "expected": exp_ean},
                 "details": {"state": dstate, "fields": fields}}


def catalogue_ean(product, recipe):
    """
    The EAN-13 this product must carry, from the catalogue: a recipe's "ean"
    overrides the product's. "" when none is set or it is not a valid EAN-13
    (a typo in the catalogue must not silently fail every pack, so it is
    reported once in the log and the check is skipped).
    """
    try:
        cat = json.loads(CATALOGUE.read_text())
    except (OSError, ValueError):
        return ""
    for p in cat.get("products", []):
        if p.get("id") != product:
            continue
        ean = str(p.get("ean", "") or "")
        for r in p.get("recipes", []):
            if r.get("id") == recipe and r.get("ean"):
                ean = str(r["ean"])
        ean = re.sub(r"[\s-]", "", ean)
        if ean and not barcode.check_digit_ok(ean):
            if ean not in _BAD_EAN_LOGGED:
                _BAD_EAN_LOGGED.add(ean)
                print("[reader] catalogue EAN %r for %s is not a valid EAN-13: barcode check skipped"
                      % (ean, product), flush=True)
            return ""
        return ean
    return ""


_BAD_EAN_LOGGED = set()


class Reader(threading.Thread):
    """
    Reads the code on each counted pack, off the capture thread.

    The capture thread hands over the JPEG it judged best for a pack (pack
    wholly in view, sharpest) and carries on; this thread decodes it at full
    size, locates the print and runs Tesseract. A second, later frame for the
    same pack only replaces the result if it reads better.
    """

    def __init__(self, runstate):
        super().__init__(daemon=True)
        # Not `self.run`: that is the Thread method start() calls.
        self.runstate = runstate
        self._passes = 0             # OCR passes in the look being read (log)
        # Looks waiting to be read, in pack order. A deque (not queue.Queue)
        # so stale extra looks can be discarded when a newer pack arrives.
        self.q = collections.deque()
        self.q_cond = threading.Condition()
        self.dropped = 0             # extra looks discarded because the reader was behind
        self._bc_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="barcode")
        self.busy = False            # a look is being read right now
        self.work_lock = threading.Lock()   # held while a look is read; close() waits on it
        self.lock = threading.Lock()
        self.on_accepted_result = None
        self.report_error = ""
        self._reported = collections.OrderedDict()   # pack number -> rank of the result in the report
        self._look_t0 = 0.0
        self.current = {"state": "idle", "n": 0}
        self.log = collections.deque(maxlen=6)
        self.thumbs = collections.OrderedDict()      # n -> jpeg bytes
        self.frame_jpg = None                        # last annotated full frame
        self.last_pack = None                        # {"jpg": clean frame, "pack": (px,py,pw,ph), "n"}
        self.seen = {"n": 0, "lot": set(), "dates": set(), "time": set(), "bn": set(), "kw": {}}   # read so far on this pack
        self.batches = []            # every known batch of the product: {"id","name","expected","fields"}
        self.gain = 1.0              # crop brightness gain for this product (dark packs)
        self.count_spec = None       # {"expected": N, ...} when the recipe counts pieces
        self.rotate_hint = 0
        self.pending = 0
        self.gpu = None              # a ppocr.PPOCR when the engines are built
        self.engine_name = "tesseract"
        self.frame_path = ""         # how the last frame reached the reader (status)
        self.fallback = ""           # last reason a GPU step fell back to the CPU (status)
        self.code_window = None      # {"x","y","w","h"} as fractions of the pack box

    def clear(self):
        with self.lock:
            self.current = {"state": "idle", "n": 0}
            self.log.clear()
            self.thumbs.clear()
            self.frame_jpg = None
            self._reported.clear()
            # Pack numbers restart at 1 with each run; what was read on the
            # old pack 1 (barcode, batch words) must not count for the new one.
            self.seen = {"n": 0, "lot": set(), "dates": set(), "time": set(), "bn": set(), "kw": {}}

    def submit(self, n, attempt, jpg, track, sharp, nv12=None):
        """
        Queue one frame for pack n: the camera's JPEG and, from the hardware
        path, the decoded frame (bytes, w, h).

        The first look at a pack is what the operator is waiting for, so it is
        never discarded. Extra looks (attempt > 1) only improve a result that
        already exists: when a newer pack arrives they are dropped from the
        queue, and when the queue is full the oldest extra look goes first.
        Every drop is counted (status: ocr_dropped), never silent.
        """
        job = {"n": n, "attempt": attempt, "jpg": jpg, "nv12": nv12, "track": track, "sharp": sharp,
               "at": time.time()}
        dropped = 0
        lost = []
        with self.q_cond:
            if attempt == 1:
                keep = [j for j in self.q if j["n"] >= n or j["attempt"] == 1]
                dropped += len(self.q) - len(keep)
                self.q = collections.deque(keep)
            while len(self.q) >= READER_QUEUE:
                extra = [j for j in self.q if j["attempt"] > 1]
                victim = extra[0] if extra else self.q[0]
                self.q.remove(victim)
                dropped += 1
                if victim["attempt"] == 1:
                    lost.append(victim)
            self.q.append(job)
            self.q_cond.notify()
            waiting = len(self.q)
        with self.lock:
            self.dropped += dropped
            self.pending = waiting
            # the panel follows the newest pack; a straggler look at an older
            # one is read but never takes the panel back
            if n >= (self.current.get("n") or 0) and (self.current.get("n") != n or self.current.get("state") != "done"):
                self.current = {"state": "reading", "n": n, "attempt": attempt}
        for j in lost:
            self.report_unread(j["n"], "not read: the reader was too far behind", j["at"])

    def _first_report(self, n, rank):
        """True when this result belongs in the report: the first for pack n, or better than the one there. Call with self.lock held."""
        if n in self._reported and not rank > self._reported[n]:
            return False
        self._reported[n] = rank
        while len(self._reported) > 200:
            self._reported.popitem(last=False)
        return True

    def report_unread(self, n, reason, at=None):
        """A pack that could not be read goes into the report as a FAIL, never as a gap."""
        if not self.batches and not self.count_spec:
            return                     # nothing is judged for this product
        with self.lock:
            if not self._first_report(n, (-1,)):
                return
        print("[reader] pack %d: %s" % (n, reason), flush=True)
        self._report_accepted({"n": n, "text": "", "fields": {}, "conf": 0.0, "ms": 0, "engine": "",
                               "verdict": {"state": "fail", "evidence": reason}},
                              self.runstate.snapshot(), at if at is not None else time.time())

    def _log_entry(self, entry):
        """Keep the log in pack order, one line per pack. Call with self.lock held."""
        items = [e for e in self.log if e["n"] != entry["n"]] + [entry]
        items.sort(key=lambda e: e["n"])
        self.log = collections.deque(items[-self.log.maxlen:], maxlen=self.log.maxlen)

    def _out_of_time(self, n):
        """A newer pack is waiting and this look has used its time."""
        if LOOK_SECONDS <= 0 or time.time() - self._look_t0 < LOOK_SECONDS:
            return False
        with self.q_cond:
            return any(j["n"] > n for j in self.q)

    def backlog(self):
        """Looks waiting in the queue (not counting the one being read)."""
        with self.q_cond:
            return len(self.q)

    def _next(self):
        with self.q_cond:
            while not self.q:
                self.q_cond.wait()
            job = self.q.popleft()
            waiting = len(self.q)
        with self.lock:
            self.pending = waiting
        return job

    def run(self):
        while True:
            job = self._next()
            with self.lock:
                self.busy = True
            try:
                with self.work_lock:
                    self._process(job)
            except Exception as exc:
                print("[reader] pack %d failed: %s" % (job["n"], exc), flush=True)
                self.report_unread(job["n"], "not read: %s" % exc, job["at"])
                with self.lock:
                    if self.current.get("n", 0) <= job["n"]:
                        self.current = {"state": "done", "n": job["n"], "attempt": job["attempt"],
                                        "text": "", "lines": [], "fields": {}, "conf": 0.0,
                                        "error": str(exc), "ms": 0, "match": ocr.compare("", "")}
            finally:
                waiting = self.backlog()
                with self.lock:
                    self.pending = waiting
                    self.busy = False

    def close(self):
        """
        Release the GPU engines (device and mapped host memory), after the
        look being read has finished: freeing buffers under a running
        inference would crash the exit. A look that does not finish in time
        leaves the buffers to the OS, which reclaims them with the process.
        """
        eng, self.gpu = self.gpu, None
        if eng is None:
            return
        if not self.work_lock.acquire(timeout=5.0):
            print("[reader] close: a read is still running, leaving its buffers to the OS", flush=True)
            return
        try:
            eng.close()
        except Exception:
            pass
        finally:
            self.work_lock.release()

    def _frame_of(self, job):
        """
        The pack frame as (DevImage on the GPU, numpy frame). On the hardware
        path the decoder's NV12 frame is uploaded and converted on the GPU and
        no JPEG is decoded at all; the CPU fallback decodes the JPEG and uploads
        it. Without a GPU only the numpy frame is returned.
        """
        nv = job.get("nv12")
        if self.gpu is not None and gpuimg is not None and nv is not None:
            data, w, h = nv
            try:
                self.frame_path = "decoder->gpu"
                return gpuimg.DevImage.from_nv12(data, w, h), None
            except Exception as exc:
                self.fallback = "NV12 upload failed: %s" % exc
                print("[reader] NV12 upload failed, decoding JPEG: %s" % exc, flush=True)
        frame = cv2.imdecode(np.frombuffer(job["jpg"], np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("undecodable frame")
        if self.gpu is not None and gpuimg is not None:
            try:
                self.frame_path = "jpeg->gpu"
                return gpuimg.DevImage.upload(frame), frame
            except Exception as exc:
                self.fallback = "GPU upload failed: %s" % exc
                print("[reader] GPU upload failed: %s" % exc, flush=True)
        self.frame_path = "cpu"
        return None, frame

    @staticmethod
    def _crop(dev, frame, x0, y0, x1, y1):
        """A numpy BGR crop, pulled from the GPU image when that is all there is."""
        W, H = (dev.w, dev.h) if dev is not None else (frame.shape[1], frame.shape[0])
        x0, y0 = max(0, min(int(x0), W - 1)), max(0, min(int(y0), H - 1))   # stay inside the frame
        x1, y1 = max(x0 + 1, min(int(x1), W)), max(y0 + 1, min(int(y1), H))
        if dev is not None:
            return dev.roi(x0, y0, x1 - x0, y1 - y0).download()
        return frame[y0:y1, x0:x1]

    def _read_pass(self, *args, **kw):
        """One GPU OCR pass; counted so the log shows what a look really cost."""
        self._passes += 1
        r = ocr.read_pack_gpu(*args, **kw)
        self._look_lines.extend(r.get("all_lines") or [])
        return r

    def _start_barcode(self, dev, frame, job, box, W, H, run):
        """
        Begin the EAN-13 search for this pack on worker threads, so it runs while
        the OCR passes run instead of after them. The pack area (with a margin)
        when it is a fraction of the frame; for a pack bigger than the view (the
        box is nearly the whole frame) overlapping tiles of it, because a 5 MP
        whole-frame search misses a small code that a crop of the label reads.
        The whole frame is also searched, as the last resort. Returns the
        futures, or [] when there is nothing to search for.
        """
        if not barcode.available():
            return []
        with self.lock:
            if self.seen["n"] == job["n"] and self.seen.get("bc"):
                return []                       # already read on an earlier look of this pack
        exp_ean = catalogue_ean(run.get("product", ""), run.get("recipe", ""))
        px, py, pw, ph = box
        crops = []
        try:
            if pw * ph < 0.8 * W * H:
                mx, my = int(0.35 * pw), int(0.35 * ph)
                crops.append((self._crop(dev, frame, max(0, px - mx), max(0, py - my),
                                         min(W, px + pw + mx), min(H, py + ph + my)), BARCODE_PACK_BUDGET_MS))
            else:
                for fx0, fy0, fx1, fy1 in ((0.38, 0.38, 1.0, 1.0), (0.0, 0.38, 0.62, 1.0),
                                           (0.38, 0.0, 1.0, 0.62), (0.0, 0.0, 0.62, 0.62)):
                    crops.append((self._crop(dev, frame, px + int(fx0 * pw), py + int(fy0 * ph),
                                             min(W, px + int(fx1 * pw)), min(H, py + int(fy1 * ph))),
                                  BARCODE_PACK_BUDGET_MS))
            crops.append((self._crop(dev, frame, 0, 0, W, H), BARCODE_FRAME_BUDGET_MS))
        except Exception as exc:
            print("[reader] barcode crop failed: %s" % exc, flush=True)
            return []
        t0 = time.time()

        def one(img, budget):
            try:
                r = barcode.read_ean13(img, expect=exp_ean, budget_ms=budget)
            except Exception as exc:          # a bad crop must cost one search, not the read
                print("[reader] barcode search skipped: %s" % exc, flush=True)
                r = {"text": "", "rotate": 0, "ms": 0}
            r["t0"] = t0
            return r
        return [self._bc_pool.submit(one, img, b) for img, b in crops]

    @staticmethod
    def _collect_barcode(futs, wait_s, give_up=None):
        """The first valid barcode any search found, else an empty result."""
        t0 = time.time()
        pending = set(futs)
        while pending and time.time() - t0 < wait_s:
            done = {f for f in pending if f.done()}
            for f in done:
                pending.discard(f)
                try:
                    r = f.result()
                except Exception as exc:
                    print("[reader] barcode read failed: %s" % exc, flush=True)
                    continue
                if r.get("text"):
                    r["ms"] = int((time.time() - r.get("t0", t0)) * 1000)
                    return r
            if give_up is not None and pending and give_up():
                break
            time.sleep(0.003)
        return {"text": "", "rotate": 0, "ms": int((time.time() - t0) * 1000)}

    def _fields_complete(self, run, n):
        """True when every label field of the running recipe is already read in this look."""
        b = next((x for x in self.batches if x["id"] == run.get("recipe")), None)
        if b is None or not b.get("keywords"):
            return False
        texts = [l["text"] for l in self._look_lines]
        with self.lock:
            same = self.seen["n"] == n
            hits = set(self.seen["kw"].get(b["id"], ())) if same else set()
            prior = set(self.seen.get("txt", ())) if same else set()
        for k in b["keywords"]:
            if k and ocr.keyword_hit(k, texts):
                hits.add(k)
        fields = inspect_details(b, hits, prior | set(texts))
        return bool(fields) and all(f["state"] == "ok" for f in fields)

    def _process(self, job, full_look=False):
        t_look = time.time()
        if not full_look:
            self._look_t0 = t_look         # a repeat in full shares the first look's time
        if callable(job["jpg"]):                # a LazyJpeg: encoded here, off the capture thread
            job["jpg"] = job["jpg"]()
        self._passes = 0
        self._look_lines = []
        self._stopped = ""
        early = EARLY_STOP and not full_look
        dev, frame = self._frame_of(job)
        H, W = (dev.h, dev.w) if dev is not None else frame.shape[:2]
        t = job["track"] or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
        px = int(max(0.0, t["x"] - PACK_PAD) * W)
        py = int(max(0.0, t["y"] - PACK_PAD) * H)
        pw = int(min(1.0, t["w"] + 2 * PACK_PAD) * W)
        ph = int(min(1.0, t["h"] + 2 * PACK_PAD) * H)
        run = self.runstate.snapshot()
        with self.lock:
            self.last_pack = {"jpg": job["jpg"], "pack": (px, py, pw, ph), "n": job["n"],
                              "size": (W, H)}
        if self.count_spec:
            return self._process_count(job, dev if dev is not None else frame, (px, py, pw, ph), run)
        bc_futs = self._start_barcode(dev, frame, job, (px, py, pw, ph), W, H, run)
        r = None
        win_r = None
        if self.gpu is not None and dev is not None:
            cw = self.code_window
            if cw:
                # The operator showed where the code is on the pack: look there
                # first (with a margin), then the mirror image of that spot (a
                # pack laid the other way round), the whole pack only if both
                # find nothing.
                m = 0.12
                # A pack longer than the view is cut off by the frame, so its tracked
                # box is only the part in view and means nothing for a position on the
                # label: the window is then measured against the whole frame.
                if (job["track"] or {}).get("edge"):
                    bx, by, bw, bh = 0, 0, W, H
                else:
                    bx, by, bw, bh = px, py, pw, ph
                rot_first = [self.rotate_hint] + [x for x in READ_ROTATIONS if x != self.rotate_hint]
                for win in (cw, {"x": 1.0 - cw["x"] - cw["w"], "y": cw["y"], "w": cw["w"], "h": cw["h"]}):
                    wx = int(bx + max(0.0, win["x"] - m) * bw); wy = int(by + max(0.0, win["y"] - m) * bh)
                    ww = int(min(1.0 - max(0.0, win["x"] - m), win["w"] + 2 * m) * bw)
                    wh = int(min(1.0 - max(0.0, win["y"] - m), win["h"] + 2 * m) * bh)
                    for rot in rot_first:
                        r = self._read_pass(self.gpu, dev, (wx, wy, ww, wh), expected=run.get("expected", ""),
                                              gain=self.gain, rotate=rot)
                        if r["text"]:
                            self.rotate_hint = rot       # next pack: this orientation first
                            break
                        if win_r is None:
                            win_r = r
                        r = None
                        if self._out_of_time(job["n"]):
                            break
                    if r is not None or self._out_of_time(job["n"]):
                        break
            # The whole pack, in every orientation: a carton lying sideways
            # prints its big words vertically and the detector only finds them
            # once the crop is turned. All words from all turns are pooled.
            best_rot = {"rot": self.rotate_hint, "n": -1}

            def read_box(box, rots=None):
                pooled, best = [], None
                for rot in (rots if rots is not None else [self.rotate_hint] + [x for x in READ_ROTATIONS if x != self.rotate_hint]):
                    rr = self._read_pass(self.gpu, dev, box, expected=run.get("expected", ""),
                                           gain=self.gain, rotate=rot)
                    got = rr.get("all_lines") or []
                    if len(got) > best_rot["n"]:
                        best_rot.update({"rot": rot, "n": len(got)})
                    for l in got:
                        if l not in pooled:
                            pooled.append(l)
                    if best is None or (rr["text"] and not best["text"]) or (
                            rr["text"] and (rr.get("code_score", 0), rr.get("conf", 0)) > (best.get("code_score", 0), best.get("conf", 0))):
                        best = rr
                    if early and self._fields_complete(run, job["n"]):
                        self._stopped = self._stopped or "all fields read"
                        break                  # the other rotations would re-read the same words
                    if self._out_of_time(job["n"]):
                        break
                best["all_lines"] = pooled
                return best
            if early and r is not None and self._fields_complete(run, job["n"]):
                full = r                       # the code window already read everything
                self._stopped = "all fields read in the code window"
            else:
                full = read_box((px, py, pw, ph))
            if max(pw, ph) > 1300 and not (early and self._stopped) and not self._out_of_time(job["n"]):
                # A big pack box (or a bloated one) is downscaled so far that the
                # words vanish: read it again in four overlapping tiles, in the
                # orientation the whole-pack pass read best (a pack lies one
                # way; measured on the real cartons the other two turns of the
                # tiles added no words and cost 8 of the 30 detector passes).
                tiles = []
                for ix in (0, 1):
                    for iy in (0, 1):
                        if (early and self._stopped) or self._out_of_time(job["n"]):
                            break
                        tx = px + int(ix * pw * 0.42); ty = py + int(iy * ph * 0.42)
                        tiles.append(read_box((tx, ty, int(pw * 0.58), int(ph * 0.58)), rots=[best_rot["rot"]]))
                        if early and self._fields_complete(run, job["n"]):
                            self._stopped = "all fields read"
                if self.gain and self.gain > 1.0 and not (early and self._stopped):
                    # Dark cartons carry their product words in small print:
                    # a finer 3x3 pass, upscaled, in the orientation that read
                    # best, so 20 px words become 40 px words for the detector.
                    for ix in range(3):
                        for iy in range(3):
                            if (early and self._stopped) or self._out_of_time(job["n"]):
                                break
                            tx = px + int(ix * pw * 0.30); ty = py + int(iy * ph * 0.30)
                            tiles.append(read_box((tx, ty, int(pw * 0.40), int(ph * 0.40)), rots=[best_rot["rot"]]))
                            if early and self._fields_complete(run, job["n"]):
                                self._stopped = "all fields read"
                extra = [l for t in tiles for l in (t.get("all_lines") or [])]
                full["all_lines"] = list(full.get("all_lines") or []) + [l for l in extra if l not in (full.get("all_lines") or [])]
                if not full["text"] and tiles:
                    best = max(tiles, key=lambda t: (t.get("code_score", 0), t.get("conf", 0)))
                    if best["text"]:
                        full = dict(best, all_lines=full["all_lines"])
            if r is None:
                r = full
                if not r["text"] and win_r is not None:
                    # nothing anywhere: show the operator the area they chose,
                    # not the whole bag, so a wrong window is obvious
                    r = win_r
                    r["box"] = {"x": round(wx / W, 4), "y": round(wy / H, 4),
                                "w": round(ww / W, 4), "h": round(wh / H, 4)}
            # the whole-pack words join the window's lines for keyword scoring
            r["all_lines"] = list(r.get("all_lines") or []) + [l for l in (full.get("all_lines") or [])
                                                             if l not in (r.get("all_lines") or [])]
            if r["error"].startswith("gpu ocr failed"):
                self.fallback = r["error"]
                print("[reader] %s - falling back to tesseract for this pack" % r["error"], flush=True)
                r = None
        if r is None:
            if frame is None:
                frame = dev.download()          # tesseract wants the pixels on the CPU
            hint = self.rotate_hint if self.rotate_hint else run.get("rotate", 0)
            rotations = [hint] + [x for x in (0, 90, 180, 270) if x != hint]
            r = ocr.read_pack(frame, (px, py, pw, ph), rotations=rotations,
                              expected=run.get("expected", ""))
            if r.get("code_score", 0) > 0:
                self.rotate_hint = r["rotate"]

        # Artwork and foil texture come back as low-confidence gibberish. Show
        # that as "nothing legible" rather than as a code; keep the raw read
        # for tuning. A real code with an unusual shape still has high
        # confidence, so this does not hide it.
        text = r["text"]
        error = r["error"]
        if text.strip() and r["code_score"] == 0 and r["conf"] < LEGIBLE_CONF:
            error = error or ("nothing legible on the pack (conf %.0f)" % r["conf"])
            text = ""

        result = {
            "state": "done", "n": job["n"], "attempt": job["attempt"],
            "text": text, "raw_text": r["text"], "lines": r["lines"], "fields": r["fields"],
            "conf": r["conf"], "rotate": r["rotate"], "box": r["box"],
            "via": r["via"], "code_score": r["code_score"], "reads": r["reads"],
            "char_px": r.get("char_px"), "upscale": r.get("upscale"),
            "all_lines": r.get("all_lines"), "timing": r.get("timing"),
            "engine": "gpu" if r.get("via", "").startswith("gpu") else "tesseract",
            "error": error, "ms": r["ms"],
            "match": r["match"] if text else ocr.compare("", run.get("expected", "")),
            "sharp": round(job["sharp"], 3),
            "at": time.strftime("%H:%M:%S", time.localtime(job["at"])),
            "latency_ms": int((time.time() - job["at"]) * 1000),
        }

        # EAN-13 barcode on the same pack, searched in the whole frame: the
        # tracked pack box can miss the label (it missed it on a real run) and
        # nothing else on the belt carries a barcode. Several looks at one
        # pack: once a valid one has been read it is kept and not searched for again.
        with self.lock:
            bc_known = self.seen.get("bc", "") if self.seen["n"] == job["n"] else ""
        bc = {"text": bc_known, "rotate": 0, "ms": 0}
        exp_ean = catalogue_ean(run.get("product", ""), run.get("recipe", ""))
        if bc_futs:
            wait_s = (BARCODE_PACK_BUDGET_MS + BARCODE_FRAME_BUDGET_MS + 300) / 1000.0
            bc = self._collect_barcode(bc_futs, wait_s, lambda: self._out_of_time(job["n"]))
        result["barcode"] = {"text": bc["text"], "format": "EAN-13" if bc["text"] else "",
                             "ms": bc["ms"]}

        # Thumbnail of what was read, for the panel.
        thumb = None
        b = r["box"]
        if b:
            m = 0.06
            x0 = int(max(0.0, b["x"] - m * b["w"]) * W); y0 = int(max(0.0, b["y"] - m * b["h"]) * H)
            x1 = int(min(1.0, b["x"] + b["w"] * (1 + m)) * W); y1 = int(min(1.0, b["y"] + b["h"] * (1 + m)) * H)
            crop = self._crop(dev, frame, x0, y0, x1, y1)
            if crop.size:
                crop = _upright(crop)
                ok, enc = cv2.imencode(".jpg", enhance_for_display(crop, 1100), [cv2.IMWRITE_JPEG_QUALITY, 85])
                thumb = enc.tobytes() if ok else None
        else:
            crop = self._crop(dev, frame, px, py, px + pw, py + ph)
            if crop.size:
                crop = _upright(crop)
                ok, enc = cv2.imencode(".jpg", enhance_for_display(crop, 1100), [cv2.IMWRITE_JPEG_QUALITY, 80])
                thumb = enc.tobytes() if ok else None

        # Several looks at one pack: a field read correctly on any of them
        # counts. A wrong batch never reads as the right one by accident, so
        # this only removes misreads, it cannot pass a wrong pack.
        expected = run.get("expected", "")
        with self.lock:
            saved_seen = None
            if self.seen["n"] > job["n"]:
                # a late look at an earlier pack: judged on its own, it must
                # not reset what has been seen of the pack now on the line
                saved_seen = self.seen
                self.seen = {"n": job["n"], "lot": set(), "dates": set(), "time": set(), "bn": set(), "kw": {}}
            if self.seen["n"] != job["n"]:
                self.seen = {"n": job["n"], "lot": set(), "dates": set(), "time": set(), "bn": set(), "kw": {}}
            f = result.get("fields") or {}
            self.seen["bn"].update(f.get("bns") or [])
            # Every word the detector found anywhere on the pack, this look and
            # earlier ones, matched against each batch's keyword list.
            # Per detected line only: matching against everything joined lets
            # a short keyword land inside an unrelated number on a busy pack.
            texts = [l["text"] for l in (result.get("all_lines") or [])]
            self.seen.setdefault("txt", set()).update(texts)
            for b in self.batches:
                hits = self.seen["kw"].setdefault(b["id"], set())
                for k in b.get("keywords", []):
                    if k and ocr.keyword_hit(k, texts):
                        hits.add(k)
            self.seen["lot"].update(f.get("lots") or ([f["lot"]] if f.get("lot") else []))
            if f.get("time"):
                self.seen["time"].add(f["time"])
            self.seen["dates"].update(f.get("dates") or [])
            seen = self.seen
            if result["barcode"]["text"]:
                seen["bc"] = result["barcode"]["text"]
            elif seen.get("bc"):
                result["barcode"] = {"text": seen["bc"], "format": "EAN-13", "ms": 0}
            if saved_seen is not None:
                self.seen = saved_seen
        if expected:
            ef = ocr.find_codes(expected)
            bad = []
            if ef["lot"] and ef["lot"] not in seen["lot"]:
                bad.append("lot")
            if ef.get("bn") and ef["bn"] not in seen["bn"]:
                bad.append("batch")
            if ef["time"] and ef["time"] not in seen["time"]:
                bad.append("time")
            if ef["dates"] and not all(d in seen["dates"] for d in ef["dates"]):
                bad.append("dates")
            if ef["lot"] or ef["time"] or ef["dates"] or ef.get("bn"):
                m = dict(result.get("match") or {})
                m.update({"checked": True, "ok": not bad, "bad_fields": bad, "looks": job["attempt"]})
                result["match"] = m
        # Which known batch is this? The running one -> PASS; any other known
        # batch -> FAIL (wrong batch on the line); nothing recognisable -> FAIL.
        hit = None
        evidence = ""
        scored = []
        for b in self.batches:
            bf = b["fields"]
            score = 0.0
            if bf.get("bn") and bf["bn"] in seen["bn"]:
                score += 3.0                            # the batch id is strong evidence
            kw = seen["kw"].get(b["id"], set())
            # Strong words (five+ characters with letters, or an id) identify a
            # product; short numbers like 50G or 53.00 only support them.
            # A word printed on more than one batch of this product (same dates,
            # same price) cannot identify a batch: it only supports.
            shared = set()
            for other in self.batches:
                if other["id"] != b["id"]:
                    shared.update(set(other.get("keywords", [])) & set(b.get("keywords", [])))
            strong = [k for k in kw if k not in shared and sum(ch.isalnum() for ch in k) >= 4 and any(ch.isalpha() for ch in k)]
            weak = [k for k in kw if k not in strong]
            if strong or len(weak) >= 3:
                score += 3.0 * len(strong) + len(weak)
            if not b.get("keywords") and not bf.get("bn"):
                # No keywords and no batch id (Nestle): lot + time + dates, exactly.
                if ((not bf["lot"] or bf["lot"] in seen["lot"]) and (not bf["time"] or bf["time"] in seen["time"])
                        and all(d in seen["dates"] for d in bf["dates"]) and (bf["lot"] or bf["time"] or bf["dates"])):
                    score += 10.0
            scored.append((score, b, kw))
        scored.sort(key=lambda x: -x[0])
        if scored and scored[0][0] >= 1.0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
            hit = scored[0][1]
            evidence = ", ".join(sorted(scored[0][2])) if scored[0][2] else ("BN " + hit["fields"].get("bn", ""))
        if hit is not None:
            state = "pass" if hit["id"] == run.get("recipe") else "fail"
            result["verdict"] = {"state": state, "batch": hit["name"], "id": hit["id"], "text": hit["expected"],
                                 "evidence": evidence}
        elif self.batches:
            result["verdict"] = {"state": "fail", "batch": "", "id": "", "text": ""}
        else:
            # New product, no batch codes taught yet: show what was read, judge nothing.
            result["verdict"] = {"state": "none", "batch": "", "id": "", "text": ""}
        # Two inspections, both must pass: the barcode against the catalogue's
        # EAN-13, and every label detail the recipe lists (batch no, dates,
        # MRP ...) against what was read off the pack over all looks.
        bc = result["barcode"]
        if exp_ean:
            bc["expected"] = exp_ean
            bc["ok"] = bc["text"] == exp_ean
        b_run = next((b for b in self.batches if b["id"] == run.get("recipe")), None)
        v = result["verdict"]
        fields = []
        if b_run is None:
            dstate = "none"
        else:
            fields = inspect_details(b_run, seen["kw"].get(b_run["id"], set()), seen.get("txt", set()))
            if v.get("state") == "fail" and v.get("batch"):
                dstate = "wrong"                 # the pack is a different known batch
                fields.insert(0, {"label": "Batch", "expected": b_run["name"], "read": v["batch"], "state": "wrong"})
            elif any(f["state"] == "wrong" for f in fields):
                dstate = "wrong"
            elif v.get("state") == "pass" and all(f["state"] == "ok" for f in fields):
                dstate = "ok"
            else:
                dstate = "incomplete"
        result["verdict"], result["checks"] = judge(
            v, dstate, fields, bc["text"], exp_ean, b_run["name"] if b_run else "")
        if self._stopped and not full_look and result["checks"]["details"]["state"] != "ok" \
                and not self._out_of_time(job["n"]):
            # Stopped early but the label details did not come out clean: never
            # decide a FAIL on a shortened look - read the pack in full instead.
            print("[reader] pack %d: stopped early (%s) but details %s - reading in full" % (
                job["n"], self._stopped, result["checks"]["details"]["state"]), flush=True)
            return self._process(job, full_look=True)
        with self.lock:
            cur = self.current
            same_pack = cur.get("n") == job["n"] and cur.get("state") == "done"

            def rank(x):
                m = x.get("match") or {}
                v = x.get("verdict") or {}
                okf = sum(1 for f in ((x.get("checks") or {}).get("details") or {}).get("fields", [])
                          if f.get("state") == "ok")
                return (1 if v.get("state") == "pass" else 0, okf, 1 if v.get("batch") else 0,
                        1 if (m.get("checked") and m.get("ok")) else 0,
                        x.get("code_score", 0) or 0, x.get("conf", 0) or 0)
            # A look at an earlier pack that lands after a newer pack has been
            # published never displaces the newer pack on the panel.
            stale = (cur.get("n") or 0) > job["n"]
            better = (not stale) and ((not same_pack) or rank(result) > rank(cur))
            if better:
                self.current = result
                if thumb is not None:
                    self.thumbs[job["n"]] = thumb
                    while len(self.thumbs) > 3:
                        self.thumbs.popitem(last=False)
            reported = self._first_report(job["n"], rank(result))
            if reported:
                v = result.get("verdict") or {}
                entry = {"n": job["n"], "text": (v.get("text") or text).replace("\n", "  ") if (v.get("text") or text) else "",
                         "ok": (v.get("state") == "pass") if v else ((result["match"]["ok"] if result["match"]["checked"] else None) if text else False),
                         "batch": v.get("batch", ""),
                         "conf": r["conf"], "at": result["at"]}
                self._log_entry(entry)
            publish = better
        if reported:
            # also for a pack that is no longer the newest: it takes no panel
            # space, but its result must not be missing from the report
            self._report_accepted(result, run, job["at"])

        if DEBUG_ON and publish:
            self._debug_save(job["n"], dev if dev is not None else frame, (px, py, pw, ph), r, thumb, raw=job["jpg"])

        # "in N ms" is the pass that produced the result (unchanged); the
        # bracket is the whole look: every pass, the verdict and the thumbnail.
        if result["barcode"]["text"]:
            print("[reader] pack %d barcode EAN-13 %s (%d ms)" % (
                job["n"], result["barcode"]["text"], result["barcode"]["ms"]), flush=True)
        print("[reader] pack %d attempt %d: %r conf %.0f rot %d in %d ms (%d reads)%s [look %d ms, %d passes, rec %s]" % (
            job["n"], job["attempt"], r["text"].replace("\n", " | "), r["conf"], r["rotate"],
            r["ms"], r["reads"], (" " + r["error"]) if r["error"] else "",
            int((time.time() - t_look) * 1000), self._passes,
            (getattr(self.gpu, "rec_mode", "-") if self.gpu is not None else "cpu")
            + ((", stopped: " + self._stopped) if self._stopped else "")
            + (", full look" if full_look else "")), flush=True)

    def _process_count(self, job, frame, pack, run):
        """Piece counting instead of reading: how many gums are in the strip."""
        t0 = time.time()
        spec = self.count_spec
        expected = int(spec.get("expected", 0))
        px, py, pw, ph = pack
        if gpuimg is not None and isinstance(frame, gpuimg.DevImage):
            # only the pack's own pixels leave the GPU
            origin = (px, py, frame.w, frame.h)
            crop = frame.roi(px, py, pw, ph).download()
            local = (0, 0, crop.shape[1], crop.shape[0])
        else:
            origin, crop, local = None, frame, pack
        r = piece_count.count_pieces(crop, local, expected, spec.get("params"), origin=origin)
        ok = r["count"] == expected and not r["error"]
        text = ("%d of %d pieces" % (r["count"], expected)) + (
            "" if ok else ("  ·  missing %d" % r["missing"] if r["missing"] else "  ·  %d extra" % r["extra"]))
        if r["error"]:
            text = r["error"]
        result = {
            "state": "done", "n": job["n"], "attempt": job["attempt"],
            "text": text, "raw_text": text, "lines": [text], "fields": {},
            "conf": 100.0 if not r["error"] else 0.0, "rotate": 0, "box": r.get("box"),
            "via": "count", "code_score": 0.0, "reads": 1, "error": r["error"],
            "ms": int((time.time() - t0) * 1000), "match": ocr.compare("", ""),
            "engine": "gpu" if False else "count", "count": {k: v for k, v in r.items() if k != "blobs"},
            "blobs": r["blobs"], "sharp": round(job["sharp"], 3),
            "at": time.strftime("%H:%M:%S", time.localtime(job["at"])),
            "latency_ms": int((time.time() - job["at"]) * 1000),
            "verdict": {"state": "pass" if ok else "fail", "batch": "%d pieces" % r["count"],
                        "id": run.get("recipe", ""), "text": text,
                        "evidence": ("missing %d" % r["missing"]) if r["missing"] else ("%d extra" % r["extra"]) if r["extra"] else "complete"},
        }
        vis = piece_count.draw(crop, r, origin=origin)
        thumb = None
        if vis is not None:
            okj, enc = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])
            thumb = enc.tobytes() if okj else None
        with self.lock:
            cur = self.current
            same_pack = cur.get("n") == job["n"] and cur.get("state") == "done"
            # several looks: keep the look that segmented the most pockets and,
            # among those, the one with the fewest gums - glare on torn foil
            # invents a gum, nothing ever hides a real one.
            prev = cur.get("count") or {}
            stale = (cur.get("n") or 0) > job["n"]
            reported = self._first_report(job["n"], (r["pockets"], -r["count"]))
            better = (not stale) and ((not same_pack) or (r["pockets"], -r["count"]) > (prev.get("pockets", -1), -prev.get("count", 99)))
            if better:
                self.current = result
                if thumb is not None:
                    self.thumbs[job["n"]] = thumb
                    while len(self.thumbs) > 3:
                        self.thumbs.popitem(last=False)
            if reported:
                self._log_entry({"n": job["n"], "text": text, "ok": ok, "batch": "%d pieces" % r["count"],
                                 "conf": result["conf"], "at": result["at"]})
        if reported:
            self._report_accepted(result, run, job["at"])
        if DEBUG_ON and better:
            self._debug_save(job["n"], frame, pack, {"box": r.get("box"), "text": text}, thumb, raw=job["jpg"])
        print("[reader] pack %d count: %s (%d ms)" % (job["n"], text, result["ms"]), flush=True)

    def _debug_save(self, n, frame, pack, r, thumb, raw=None):
        """
        debug/packs/pack_N.jpg is the camera's own full-size JPEG, untouched
        (free to keep, and what offline OCR tuning needs); pack_N_vis.jpg is the
        annotated frame at quarter size, drawn from the GPU copy.
        """
        try:
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            if gpuimg is not None and isinstance(frame, gpuimg.DevImage):
                FW, FH = frame.w, frame.h
                vis = frame.resize(FW // 4, FH // 4).download()
            else:
                FH, FW = frame.shape[:2]
                vis = cv2.resize(frame, (FW // 4, FH // 4), interpolation=cv2.INTER_AREA)
            H, W = vis.shape[:2]
            sc = W / float(FW)
            px, py, pw, ph = [int(v * sc) for v in pack]
            cv2.rectangle(vis, (px, py), (px + pw, py + ph), (0, 200, 255), 1)
            if r["box"]:
                b = r["box"]
                cv2.rectangle(vis, (int(b["x"] * W), int(b["y"] * H)),
                              (int((b["x"] + b["w"]) * W), int((b["y"] + b["h"]) * H)), (0, 180, 0), 2)
            cv2.putText(vis, ("#%d %s" % (n, r["text"].replace("\n", " | ")))[:80], (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            ok, enc = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                slot = n % DEBUG_PACKS
                (DEBUG_DIR / ("pack_%d_vis.jpg" % slot)).write_bytes(enc.tobytes())
                if raw:
                    (DEBUG_DIR / ("pack_%d.jpg" % slot)).write_bytes(raw)
                if thumb is not None:
                    (DEBUG_DIR / ("pack_%d_patch.jpg" % slot)).write_bytes(thumb)
                with self.lock:
                    self.frame_jpg = enc.tobytes()
        except Exception as exc:
            print("[reader] debug save failed: %s" % exc, flush=True)

    def _report_accepted(self, result, run, inspected_at):
        callback = self.on_accepted_result
        if callback is None:
            return
        payload = dict(result)
        payload["_report_inspected_at"] = float(inspected_at)
        try:
            callback(payload, dict(run))
        except Exception as exc:
            self.report_error = str(exc)
            print("[reports] callback error: %s" % exc, flush=True)

    def status(self):
        with self.lock:
            cur = dict(self.current)
            gpu = self.gpu
            return {"ocr": cur, "ocr_log": list(self.log), "ocr_pending": self.pending,
                    "ocr_dropped": self.dropped, "ocr_busy": self.busy,
                    "rotate_hint": self.rotate_hint, "ocr_engine": self.engine_name,
                    "frame_path": self.frame_path,
                    # how the engines' outputs reach the CPU, and the last
                    # reason a GPU step fell back to the CPU ("" when none)
                    "gpu_io": (getattr(gpu, "io_mode", "") if gpu is not None else ""),
                    # single-line or batched recogniser, and why not batched
                    "rec_mode": (getattr(gpu, "rec_mode", "") if gpu is not None else ""),
                    "rec_batch_reason": (getattr(gpu, "rec_batch_reason", "") if gpu is not None else ""),
                    "ocr_fallback": self.fallback}

    def thumb(self, n=None):
        with self.lock:
            if not self.thumbs:
                return None
            if n is None or n not in self.thumbs:
                return next(reversed(self.thumbs.values()))
            return self.thumbs[n]


# ------------------------------------------------------------------- service
class Service:
    exit_sensor = None
    zone = None
    view_free = True                   # the view was empty since the last pack, or that pack has left
    claimed = None                     # the pack last started, until the view is free again
    inside_frames = INSIDE_FRAMES      # raised for a faster camera (see _supervise)

    def __init__(self):
        self.gate = self._load_gate()
        th = self._load_thresholds()
        self.counter = ProductCounter(self.gate, enter=th["enter"], leave=th["leave"])
        self.run = RunState(RUN_FILE)
        self.proximity = ProximitySensor()
        self.exit_sensor = ProximitySensor(pin=EXIT_PIN, active_low=EXIT_ACTIVE_LOW,
                                           enabled=PROXIMITY_TRIGGER and EXIT_TRIGGER, name="exit")
        self.zone = PouchZone(self.exit_sensor.available)
        # Sensor mode: the entry sensor announces a pouch, the camera confirms
        # it and reads it, the exit sensor says it has left. Camera-only
        # counting stays the default, and is used when the entry pin fails.
        self.sensor_trigger_enabled = self.proximity.enabled and self.proximity.available
        self.counter.on_count = None if self.sensor_trigger_enabled else self.run.bump
        self.reader = Reader(self.run)
        self.motor = self._load_motor()
        self.motor_last_request = None
        from reports_integration import ReportsIntegration
        self.reports = ReportsIntegration("/mnt/proinspect-data/proinspect.db")
        self._reports_initialized = False
        self.reports_error = ""
        self.reports_queue = queue.Queue(maxsize=1000)
        self._reports_run_key = None
        self._reports_switching = False
        self.reader.on_accepted_result = self._queue_report_result
        threading.Thread(target=self._reports_worker, daemon=True).start()
        self._ensure_reports_batch(self.run.snapshot())
        self._load_gpu_ocr()
        self.reader.start()
        snap0 = self.run.snapshot()
        self._load_code_window(snap0.get("product", ""))
        self._load_batches(snap0.get("product", ""))
        threading.Timer(4.0, lambda: self._product_camera(snap0.get("product", ""))).start()
        if snap0["active"]:
            expected, rotate = self.catalogue_lookup(snap0["product"], snap0["recipe"])
            if expected and expected != snap0["expected"]:
                self.run.start(snap0["product"], snap0["recipe"], expected=expected, rotate=rotate)
        self.transit = None          # the pack currently being watched for a read
        self.inside_frames = INSIDE_FRAMES
        self.gst_failed = False
        self.gst_reason = ""         # why capture is on the CPU path (status), "" when it is not
        if self.counter.load_reference(BELT_FILE):
            print("[counter] loaded belt reference %s" % BELT_FILE, flush=True)
        else:
            self.counter.start_learning()
        self.cam = None
        self.cam_lock = threading.Lock()
        self.camera_controls = self._load_camera()
        # Which camera the running product asks for ("" = the machine default).
        # A product's code can live on a surface one camera sees far better
        # than another - a curved PET bottle wants the high-res OPENAICAM, a
        # flat pouch is fine on the ordinary one - so the choice is per product.
        self.want_camera = self._catalogue_camera(snap0.get("product", ""))
        self._camera_warned = ""
        self.focusing = False
        self.focus_progress = 0.0
        self.closing = False
        threading.Thread(target=self._supervise, daemon=True).start()

    def close(self):
        """Release the GPU engines and the GPIO line; safe to call twice."""
        if getattr(self, "closing", False):
            return
        # Stop the supervisor respawning a camera while we tear down.
        self.closing = True
        with self.cam_lock:
            cam = self.cam
        if cam is not None:
            # Aravis's C++ stream thread (and GStreamer / cv2 threads) abort the
            # process if still alive at interpreter exit: stop and join first.
            cam.stop_flag = True
            try:
                if cam.proc is not None:
                    cam.proc.kill()
            except Exception:
                pass
            cam.join(timeout=4.0)
        self.reader.close()
        self.proximity.close()
        if self.exit_sensor is not None:
            self.exit_sensor.close()
        try:
            self.motor.close()
        except Exception as exc:
            print("[motor] close: %s" % exc, flush=True)

    def _load_gpu_ocr(self):
        if ppocr is None or not ppocr.available():
            print("[counter] reader: tesseract (no TensorRT engines in models/ - run models/build.sh)",
                  flush=True)
            return
        try:
            t0 = time.time()
            self.reader.gpu = ppocr.PPOCR()
            self.reader.engine_name = "gpu"
            print("[counter] reader: PP-OCRv4 on TensorRT, engines loaded in %.1fs" % (time.time() - t0),
                  flush=True)
        except Exception as exc:
            self.reader.fallback = "GPU OCR failed to load: %s" % exc
            print("[counter] GPU OCR failed to load, using tesseract: %s" % exc, flush=True)
        else:
            if self.reader.gpu.io_mode != "zero-copy":
                print("[counter] reader: engine outputs on the copy path (%s)" % self.reader.gpu.io_reason,
                      flush=True)

    # -- camera controls -----------------------------------------------------
    @staticmethod
    def _load_camera():
        d = {"focus_automatic_continuous": 0, "focus_absolute": FOCUS_DEFAULT}
        try:
            c = json.loads(CAMERA_FILE.read_text())
            for k, v in c.items():
                if k in CONTROL_ALLOWLIST:
                    d[k] = int(v)
        except (OSError, ValueError, TypeError):
            pass
        return d

    def set_camera(self, params):
        """Apply allowed V4L2 controls now, and keep them for every reopen."""
        changed = {}
        for k, v in params.items():
            if k in CONTROL_ALLOWLIST:
                try:
                    changed[k] = int(float(v))
                except ValueError:
                    pass
        if changed:
            self.camera_controls.update(changed)
            cam = self.camera()
            if cam is not None:
                cam.apply_controls(changed)
            try:
                _atomic_write(CAMERA_FILE, json.dumps(self.camera_controls, indent=1))
            except OSError as exc:
                print("[counter] could not save camera controls: %s" % exc, flush=True)
        return dict(self.camera_controls)

    def focus_sweep(self):
        """Find the focus that makes whatever is under the camera sharpest."""
        if self.focusing:
            return False
        self.focusing = True
        self.focus_progress = 0.0
        threading.Thread(target=self._focus_sweep, daemon=True).start()
        return True

    def _focus_sweep(self):
        try:
            cam = self.camera()
            if cam is None:
                return
            cam.apply_controls({"focus_automatic_continuous": 0})

            def measure(val):
                cam.apply_controls({"focus_absolute": int(val)})
                time.sleep(0.45)                       # let the lens settle
                best = 0.0
                for _ in range(3):
                    gray = cam.gray_full() if hasattr(cam, "gray_full") else None
                    if gray is not None:
                        img = np.ascontiguousarray(gray[::2, ::2])   # decoder's own luma, no JPEG decode
                    else:
                        raw = cam.raw
                        img = (cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
                               if raw else None)
                    if img is None:
                        time.sleep(0.1)
                        continue
                    # Sharpness of the most textured part of the frame - the
                    # pack, wherever it lies - so a still pack at the edge counts.
                    # Blocks of 96 px; the top decile of block scores is the pack.
                    lap = cv2.Laplacian(img, cv2.CV_32F)
                    h, w = lap.shape
                    bh, bw = h // 96, w // 96
                    blocks = lap[:bh * 96, :bw * 96].reshape(bh, 96, bw, 96).var(axis=(1, 3))
                    top = np.sort(blocks.ravel())[-max(4, blocks.size // 10):]
                    best = max(best, float(top.mean()))
                    time.sleep(0.1)
                return best

            coarse = list(range(0, 1024, 85)) + [1023]
            scores = {}
            total = len(coarse) + 7
            for i, v in enumerate(coarse):
                scores[v] = measure(v)
                self.focus_progress = (i + 1) / total
            b = max(scores, key=scores.get)
            fine = [v for v in range(max(0, b - 70), min(1023, b + 70) + 1, 20) if v not in scores]
            for i, v in enumerate(fine):
                scores[v] = measure(v)
                self.focus_progress = (len(coarse) + i + 1) / total
            b = max(scores, key=scores.get)
            self.set_camera({"focus_absolute": b, "focus_automatic_continuous": 0})
            print("[counter] focus sweep: best %d (score %.1f); %s" % (
                b, scores[b], " ".join("%d:%.0f" % kv for kv in sorted(scores.items()))), flush=True)
        except Exception as exc:
            print("[counter] focus sweep failed: %s" % exc, flush=True)
        finally:
            self.focus_progress = 1.0
            self.focusing = False

    # -- config --------------------------------------------------------------
    @staticmethod
    def _load_gate():
        d = {"x": 0.30, "y": 0.25, "w": 0.40, "h": 0.50}
        try:
            g = json.loads(GATE_FILE.read_text())
            for k in d:
                d[k] = float(g.get(k, d[k]))
        except (OSError, ValueError, TypeError):
            pass
        return Service._clamp_gate(d)

    @staticmethod
    def _clamp_gate(g):
        g["w"] = min(max(g["w"], 0.08), 1.0)
        g["h"] = min(max(g["h"], 0.08), 1.0)
        g["x"] = min(max(g["x"], 0.0), 1.0 - g["w"])
        g["y"] = min(max(g["y"], 0.0), 1.0 - g["h"])
        return {k: round(v, 4) for k, v in g.items()}

    def set_gate(self, params):
        g = dict(self.gate)
        for k in ("x", "y", "w", "h"):
            v = params.get(k)
            if v is not None:
                try:
                    g[k] = float(v)
                except ValueError:
                    pass
        # cx/cy place the gate by its centre: what a tap on the feed means.
        for ck, k, sk in (("cx", "x", "w"), ("cy", "y", "h")):
            v = params.get(ck)
            if v is not None:
                try:
                    g[k] = float(v) - g[sk] / 2.0
                except ValueError:
                    pass
        self.gate = self._clamp_gate(g)
        self.counter.set_gate(self.gate)
        try:
            _atomic_write(GATE_FILE, json.dumps(self.gate, indent=1))
        except OSError as exc:
            print("[counter] could not save gate: %s" % exc, flush=True)
        return self.gate

    @staticmethod
    def _load_thresholds():
        d = {"enter": 0.055, "leave": 0.030}
        try:
            t = json.loads(THRESH_FILE.read_text())
            for k in d:
                d[k] = float(t.get(k, d[k]))
        except (OSError, ValueError, TypeError):
            pass
        return d

    def set_thresholds(self, params):
        d = {"enter": self.counter.enter, "leave": self.counter.leave}
        for k in d:
            v = params.get(k)
            if v is not None:
                try:
                    d[k] = min(max(float(v), 0.002), 0.9)
                except ValueError:
                    pass
        if d["leave"] >= d["enter"]:
            d["leave"] = d["enter"] * 0.55
        with self.counter.lock:
            self.counter.enter, self.counter.leave = d["enter"], d["leave"]
        try:
            _atomic_write(THRESH_FILE, json.dumps(d, indent=1))
        except OSError as exc:
            print("[counter] could not save thresholds: %s" % exc, flush=True)
        return d

    @staticmethod
    def catalogue_lookup(product, recipe):
        """The code this batch should carry, and how the pack is presented."""
        try:
            cat = json.loads(CATALOGUE.read_text())
        except (OSError, ValueError):
            return "", 0
        for p in cat.get("products", []):
            if p.get("id") != product:
                continue
            for r in p.get("recipes", []):
                if r.get("id") == recipe:
                    sample = str(r.get("sample", "") or "")
                    if sample.strip().startswith("("):        # "(teach to learn)"
                        sample = ""
                    return sample, int(r.get("rotate", 0) or 0)
        return "", 0

    @staticmethod
    def catalogue_has(product, recipe):
        """True only when this product/recipe pair is in the shipped catalogue."""
        if not product or not recipe:
            return False
        try:
            cat = json.loads(CATALOGUE.read_text())
        except (OSError, ValueError):
            return False
        return any(p.get("id") == product and any(r.get("id") == recipe for r in p.get("recipes", []))
                   for p in cat.get("products", []))

    def _load_code_window(self, product):
        try:
            d = json.loads(CODEWIN_FILE.read_text())
            w = d.get(product)
            self.reader.code_window = {k: float(w[k]) for k in ("x", "y", "w", "h")} if w else None
        except (OSError, ValueError, TypeError, KeyError):
            self.reader.code_window = None

    def set_code_window(self, params):
        """A tap on the picture, as fractions of the frame, while a pack is tracked."""
        _, _, track, _ = self.counter.snapshot()
        if params.get("clear") is not None:
            self.reader.code_window = None
        else:
            try:
                fx, fy = float(params.get("fx")), float(params.get("fy"))
            except (TypeError, ValueError):
                return {"ok": False, "error": "fx and fy required"}
            if params.get("from") == "last" or track is None or track["w"] * track["h"] < 0.01:
                with self.reader.lock:
                    lp = self.reader.last_pack
                if lp is None:
                    return {"ok": False, "error": "no pack captured yet - pass one first"}
                W, H = lp["size"]
                px, py, pw, ph = lp["pack"]
                track = {"x": px / W, "y": py / H, "w": pw / W, "h": ph / H}
            if track.get("edge"):           # cut-off pack: measure against the whole frame
                track = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
            rx = (fx - track["x"]) / track["w"]; ry = (fy - track["y"]) / track["h"]
            if not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
                return {"ok": False, "error": "tap on the pack itself"}
            w, h = 0.60, 0.50          # window: 60% x 50% of the pack, around the tap
            self.reader.code_window = {"x": round(min(max(rx - w / 2, 0.0), 1.0 - w), 4),
                                       "y": round(min(max(ry - h / 2, 0.0), 1.0 - h), 4), "w": w, "h": h}
        product = self.run.snapshot().get("product", "")
        try:
            d = {}
            try:
                d = json.loads(CODEWIN_FILE.read_text())
            except (OSError, ValueError):
                pass
            if self.reader.code_window:
                d[product] = self.reader.code_window
            else:
                d.pop(product, None)
            _atomic_write(CODEWIN_FILE, json.dumps(d, indent=1))
        except OSError as exc:
            print("[counter] could not save code window: %s" % exc, flush=True)
        return {"ok": True, "code_window": self.reader.code_window}

    def _load_batches(self, product):
        out = []
        try:
            cat = json.loads(CATALOGUE.read_text())
            for p in cat.get("products", []):
                if p.get("id") != product:
                    continue
                for r in p.get("recipes", []):
                    sample = str(r.get("sample", "") or "")
                    if not sample.strip() or sample.strip().startswith("("):
                        continue
                    out.append({"id": r.get("id", ""), "name": r.get("name", ""), "expected": sample,
                                "fields": ocr.find_codes(sample),
                                "keywords": [ocr.squash(k) for k in (r.get("keywords") or []) if k.strip()],
                                "kw_raw": [k for k in (r.get("keywords") or []) if k.strip()],
                                "sample": sample})
        except (OSError, ValueError):
            pass
        self.reader.batches = out
        self.reader.count_spec = None
        try:
            cat = json.loads(CATALOGUE.read_text())
            prod = [p for p in cat.get("products", []) if p.get("id") == product]
            self.reader.gain = float(prod[0].get("ocr_gain", 1.0)) if prod else 1.0
            recipe = self.run.snapshot().get("recipe", "")
            for r in (prod[0].get("recipes", []) if prod else []):
                if r.get("id") == recipe and r.get("count"):
                    self.reader.count_spec = dict(r["count"])
        except (OSError, ValueError, TypeError):
            self.reader.gain = 1.0

    @staticmethod
    def _catalogue_camera(product):
        """The camera_id a product asks for, "" if it takes the default."""
        try:
            cat = json.loads(CATALOGUE.read_text())
            prod = [p for p in cat.get("products", []) if p.get("id") == product]
            return str((prod[0].get("camera_id") if prod else "") or "").strip()
        except (OSError, ValueError, TypeError):
            return ""

    @staticmethod
    def _camera_matches(info, want):
        """Same rule as PROINSPECT_CAMERA: a substring of the USB id or card name."""
        if not want:
            return True
        return want.lower() in ((info.get("id") or "") + " " + (info.get("name") or "")).lower()

    def _pick_camera(self, found):
        """The camera the product wants if it is attached, else the default."""
        want = self.want_camera
        if want:
            hit = [c for c in found if self._camera_matches(c, want)]
            if not hit:
                hit = [c for c in list_cameras(pinned=False) if self._camera_matches(c, want)]
            if hit:
                return hit[0]
            if self._camera_warned != want:
                self._camera_warned = want
                print("[counter] wanted camera %r is not attached - using %s"
                      % (want, found[0]["name"]), flush=True)
        return found[0]

    def _stop_camera(self, cam):
        """
        Stop a capture thread so the supervisor reopens on the wanted camera.

        Both capture loops poll stop_flag (the GStreamer one every 500 ms, the
        v4l2-ctl one as soon as its child dies), so this is a clean exit. The
        slot is cleared on a helper thread: the caller is the HTTP handler for
        /run/start and must not sit through the teardown.
        """
        cam.stop_flag = True
        try:
            if cam.proc is not None:
                cam.proc.kill()
        except Exception:
            pass

        def clear():
            cam.join(timeout=4.0)
            with self.cam_lock:
                if self.cam is cam:
                    self.cam = None
        threading.Thread(target=clear, daemon=True).start()

    def _relearn_belt_when_clear(self):
        """Relearn the belt as soon as nothing is in the gate."""
        def go():
            deadline = time.time() + 60.0
            time.sleep(1.5)
            while time.time() < deadline:
                _, _, track, _ = self.counter.snapshot()
                if track is None:
                    break
                time.sleep(0.5)
            self.counter.start_learning()
        threading.Thread(target=go, daemon=True).start()

    def _product_camera(self, product):
        """Apply a product's camera choice and control overrides (not persisted)."""
        try:
            cat = json.loads(CATALOGUE.read_text())
            prod = [p for p in cat.get("products", []) if p.get("id") == product]
            over = (prod[0].get("camera") or {}) if prod else {}
            want = str((prod[0].get("camera_id") if prod else "") or "").strip()
        except (OSError, ValueError, TypeError):
            over, want = {}, ""
        ctl = dict(self.camera_controls)
        for k, v in over.items():
            if k in CONTROL_ALLOWLIST:
                try:
                    ctl[k] = int(float(v))
                except ValueError:
                    pass

        # A different camera than the one running: stop it and let the
        # supervisor open the wanted one. The belt reference was learned
        # through the old camera and is meaningless through the new one, so it
        # is relearned once the new camera is up and the gate is clear.
        switched = False
        if want != self.want_camera:
            self.want_camera = want
            self._camera_warned = ""
        cam = self.camera()
        if (cam is not None and not self._camera_matches(cam.info, want)
                and not any(self._camera_matches(c, want) for c in list_cameras(pinned=False))):
            # The wanted camera is not attached: the supervisor would only
            # reopen this same one (a few seconds with no picture, and the
            # product's controls never applied). Keep it running instead.
            if self._camera_warned != want:
                self._camera_warned = want
                print("[counter] %s wants camera %r - not attached, staying on %s (%s)"
                      % (product, want, cam.name, cam.node), flush=True)
        elif cam is not None and not self._camera_matches(cam.info, want):
            print("[counter] %s wants camera %r - switching from %s (%s)"
                  % (product, want or "default", cam.name, cam.node), flush=True)
            self._stop_camera(cam)
            switched = True
        if switched:
            def apply_when_up():
                deadline = time.time() + 25.0
                while time.time() < deadline:
                    c = self.camera()
                    if c is not None and c.is_alive() and self._camera_matches(c.info, want):
                        if ctl != getattr(c, "controls", None):
                            c.apply_controls(ctl)
                        self._relearn_belt_when_clear()
                        print("[counter] camera for %s: %s on %s" % (product, c.name, c.node), flush=True)
                        return
                    time.sleep(0.5)
                print("[counter] camera for %s never came up" % product, flush=True)
            threading.Thread(target=apply_when_up, daemon=True).start()
            return

        if cam is not None and ctl != getattr(cam, "controls", None):
            cam.apply_controls(ctl)
            # Brightness changed: the learned belt is stale. Relearn it as soon
            # as the belt is clear (a carton left on it must not become "belt").
            self._relearn_belt_when_clear()
            print("[counter] camera for %s: %s" % (product, over or "machine defaults"), flush=True)

    def _reports_key(self, snap):
        if not snap or not snap.get("active"):
            return None
        return (
            str(snap.get("product", "")),
            str(snap.get("recipe", "")),
            float(snap.get("started_at") or 0),
        )

    def _ensure_reports_batch(self, snap):
        key = self._reports_key(snap)
        if key is None:
            return
        try:
            if not self._reports_initialized:
                self.reports.initialize()
                self._reports_initialized = True
            self.reports.start_batch(
                product_id=str(snap.get("product", "")),
                recipe_id=str(snap.get("recipe", "")),
                started_at=snap.get("started_at"),
            )
            self._reports_run_key = key
            self.reports_error = ""
        except Exception as exc:
            self.reports_error = str(exc)
            self._reports_run_key = None
            print("[reports] batch initialization failed: %s" % exc, flush=True)

    def _queue_report_result(self, result, snap):
        # Drop late callbacks during run transitions rather than assigning
        # an old inspection to a new product/recipe batch.
        if self._reports_switching or self._reports_run_key is None:
            return
        if not snap.get("active"):
            return
        if self._reports_key(snap) != self._reports_run_key:
            return
        current = self.run.snapshot()
        if not current.get("active"):
            return
        if self._reports_key(current) != self._reports_run_key:
            return
        try:
            self.reports_queue.put_nowait((dict(result), dict(snap)))
        except queue.Full:
            self.reports_error = "Reports queue full; inspection result not recorded"
            print("[reports] " + self.reports_error, flush=True)

    def _reports_worker(self):
        while True:
            item = self.reports_queue.get()
            try:
                if item is None:
                    return
                result, snap = item
                # Batch changes are performed by the run lifecycle only.
                # The lifecycle drains this queue before rotating or closing.
                verdict = result.get("verdict") or {}
                state = str(verdict.get("state", "none")).lower()
                if state not in ("pass", "fail"):
                    continue
                self.reports.record_accepted_result(
                    pack_number=int(result.get("n", 0)),
                    verdict=state,
                    product_id=str(snap.get("product", "")),
                    recipe_id=str(snap.get("recipe", "")),
                    inspected_at=result.get("_report_inspected_at"),
                    expected_fields=snap.get("expected") or {},
                    actual_fields=result.get("fields") or {},
                    ocr_text=str(result.get("text", "")),
                    confidence=result.get("conf"),
                    rejection_reason=str(verdict.get("evidence", "")) if state == "fail" else "",
                    evidence=str(verdict.get("evidence", "")),
                    engine=str(result.get("engine", result.get("via", ""))),
                    duration_ms=result.get("ms"),
                )
                self.reports_error = ""
            except Exception as exc:
                self.reports_error = str(exc)
                print("[reports] write failed: %s" % exc, flush=True)
            finally:
                self.reports_queue.task_done()

    def stop_run(self):
        # Ask the conveyor to stop first. The inspection run is closed whatever
        # the drive answers; the answer is reported, never assumed.
        self._motor_on_run_stop()
        self._reports_switching = True
        try:
            snap = self.run.snapshot()
            self.run.stop()
            if hasattr(self, "reports_queue"):
                self.reports_queue.join()
            if self._reports_initialized:
                self.reports.close_batch()
            self._reports_run_key = None
            return self.run.snapshot()
        finally:
            self._reports_switching = False

    def start_run(self, product, recipe, conveyor=False):
        """
        Begin (or re-attach to) the inspection run. The conveyor is only asked
        to start when `conveyor` is true, which the panel sends once, for the
        operator's own "Load recipe & start" press: reloading or returning to
        the run screen re-attaches to the run and never starts the belt.
        """
        self._reports_switching = True
        try:
            # Drain queued writes before changing the active Reports batch.
            self.reports_queue.join()
            expected, rotate = self.catalogue_lookup(product, recipe)
            prev = self.run.snapshot().get("product", "")
            snap, new = self.run.start(product, recipe, expected=expected, rotate=rotate)
            self._load_code_window(product)
            self._load_batches(product)
            if new or product != prev:
                self._product_camera(product)
            if new:
                self.reader.clear()
                self.reader.rotate_hint = rotate
                self.reset_tracking()
            self._ensure_reports_batch(snap)
            # Conveyor last: a refused or failed start leaves the inspection run
            # exactly as it was before motor control existed. The belt is only
            # asked to move for a product/recipe the catalogue knows.
            if conveyor:
                if self.catalogue_has(product, recipe):
                    self._motor_on_run_start()
                else:
                    self._motor_request("start", refused="no valid recipe loaded (product %r, recipe %r "
                                                         "not in the catalogue); conveyor not started"
                                                         % (product, recipe))
            return snap
        finally:
            self._reports_switching = False

    # -- conveyor drive ------------------------------------------------------
    # Everything the counter knows about the motor goes through these four
    # methods. They never raise: a drive problem is reported in /status, it
    # does not touch counting, reading, recipes or the camera.
    def _load_motor(self):
        if motor_control is None:
            return _MotorUnavailable("motor_control module failed to import")
        try:
            m = motor_control.load_controller(MOTOR_FILE)
            m.start()
            return m
        except Exception as exc:
            print("[motor] controller failed to initialise: %s" % exc, flush=True)
            return _MotorUnavailable(str(exc))

    def _motor_request(self, action, refused=None):
        """Send start/stop to the controller, or record `refused` without sending anything."""
        try:
            if refused:
                r = {"accepted": False, "reason": refused, "state": self.motor.status().get("state", "UNKNOWN")}
            else:
                r = self.motor.request_start() if action == "start" else self.motor.request_stop()
        except Exception as exc:
            r = {"accepted": False, "reason": refused or "motor control error: %s" % exc, "state": "UNKNOWN"}
        r = dict(r)
        r["action"] = action
        r["at"] = time.time()
        self.motor_last_request = r
        if not r.get("accepted"):
            print("[motor] %s not sent: %s" % (action, r.get("reason")), flush=True)
        return r

    def _motor_on_run_start(self):
        return self._motor_request("start")

    def _motor_on_run_stop(self):
        return self._motor_request("stop")

    def _motor_status(self):
        try:
            s = dict(self.motor.status())
        except Exception as exc:
            s = {"mode": "unavailable", "available": False, "state": "UNAVAILABLE",
                 "label": "Motor control unavailable", "connected": False, "stale": False,
                 "fault": "motor control error: %s" % exc, "drive": None, "request": {"kind": "none"},
                 "hardware_enabled": False, "simulated": False}
        s["last_request"] = getattr(self, "motor_last_request", None)
        return s

    # -- pouch sensors -------------------------------------------------------
    def reset_tracking(self):
        """Pack numbers restart: forget the pack being watched and the pouches in the zone."""
        self.transit = None
        self.claimed = None
        self.zone = PouchZone(self.exit_sensor is not None and self.exit_sensor.available)

    def _sensor_events(self, now):
        """Apply every sensor edge since the last frame, in the order they happened."""
        events = [(t, "entry", on) for t, on in self.proximity.update()["events"]]
        if self.exit_sensor is not None:
            events += [(t, "exit", on) for t, on in self.exit_sensor.update()["events"]]
        if not self.run.snapshot()["active"]:
            if self.zone.items:
                self.reset_tracking()
            return
        for t, which, on in sorted(events):
            if which == "entry" and on:
                self.zone.enter(t)
            elif which == "exit" and not on:
                gone = self.zone.leave()
                if gone is None:
                    continue
                if gone["n"] is None:
                    print("[proximity] WARNING: a pouch passed both sensors but the camera never saw it", flush=True)
                elif self.transit is not None and self.transit["n"] == gone["n"]:
                    self.transit["left"] = True
        self.zone.expire(now)

    def _sensor_work(self, jpg, work, now, counted, full):
        """
        Sensor mode, one frame. A pack starts when it reaches the camera gate,
        or as soon as it is in view if the entry sensor announced it and the
        view was free. The end is the same as in camera mode (gate clear), or
        the exit sensor, whichever comes first.
        """
        _in_gate, _armed, track, _seq = self.counter.snapshot()
        if track is None:
            self.view_free, self.claimed = True, None
        tr = self.transit
        if tr is not None and tr.get("left"):
            self._finish_transit(now)
            self.view_free, self.claimed = True, None
            tr = None
        # The gate edge of a pack that was already started when it came into view.
        same = counted and self.claimed is not None and not self.claimed.get("gated")
        start = ((counted and not same)
                 or (tr is None and self.view_free and track is not None and self.zone.waiting() > 0))
        if same:
            self.claimed["gated"] = True
        if start:
            if tr is not None:
                self._finish_transit(now)
            self.run.bump(now)
        self._watch_transit(jpg, work, now, start, full)
        if start and self.run.snapshot()["active"]:
            n = self.run.snapshot()["count"]
            announced = self.zone.confirm(n, now)
            self.view_free = False
            if self.transit is not None and self.transit["n"] == n:
                self.transit["gated"] = bool(counted)
                self.claimed = self.transit
            print("[proximity] pack %d in view, %s" % (
                n, "announced by the entry sensor" if announced else "NO entry signal: inspected on the camera alone"),
                flush=True)

    def _sensor_status(self):
        z = self.zone
        d = z.status() if z is not None else {}
        warn = []
        for s in (self.proximity, self.exit_sensor):
            if s is None or not s.enabled:
                continue
            if not s.available or s.last_error:
                warn.append("%s sensor (pin %d) not working: %s" % (s.name, s.pin, s.last_error or "not available"))
            elif s.detected and time.time() - s.since > SENSOR_STUCK_SECONDS:
                warn.append("%s sensor (pin %d) has seen a pouch for %d s: belt stopped, or check the wiring" % (
                    s.name, s.pin, time.time() - s.since))
            if d.get(s.name + "_faulty"):
                warn.append("%s sensor (pin %d) missed the last pouches: check it" % (s.name, s.pin))
        if d.get("uninspected"):
            warn.append("%d pouches passed both sensors without being inspected (too close together?)" % d["uninspected"])
        d["warnings"] = warn
        return d

    # -- camera --------------------------------------------------------------
    def _on_frame(self, jpg, now):
        """CPU capture path: decode the work image here."""
        self._on_work(ProductCounter.work_from_jpeg(jpg), jpg, now)

    def _on_work(self, work, jpg, now, full=None):
        """
        Both capture paths end here: a grey work image plus the raw JPEG it came
        from and, on the hardware path, the decoder's full-size frame (`full`).

        Every frame is analysed in both modes. With the sensors on, their edges
        are applied first and _sensor_work() decides when a pack starts; the
        camera-only path below is unchanged.
        """
        if self.sensor_trigger_enabled:
            self._sensor_events(now)

        was_learning = self.counter.learning()
        counted = self.counter.feed(work, now)
        if was_learning and not self.counter.learning():
            if self.counter.save_reference(BELT_FILE):
                print("[counter] belt reference learned -> %s" % BELT_FILE, flush=True)

        # Full-size frames are only pulled off the decoder while something is
        # in the gate or a pack is being watched (and during a focus sweep).
        cam = self.cam
        if cam is not None and hasattr(cam, "want_full"):
            cam.want_full(self.counter.snapshot()[0] or self.transit is not None or self.focusing
                          or (self.sensor_trigger_enabled and self.zone.waiting() > 0))
        if cam is not None and hasattr(cam, "ae_hold"):
            # light adaptation meters the empty belt only, never a pack
            snap = self.counter.snapshot()
            # A whole-frame brightness change (shift pinned at its limit) is the
            # light moving, not a pack: keep adapting or the exposure can never
            # recover and the "pack" never leaves the gate.
            lighting = abs(self.counter.shift) >= 0.9 * SHIFT_CLAMP
            cam.ae_hold = bool((snap[0] or snap[2] is not None or self.transit is not None or self.focusing)
                               and not lighting)

        if work is None or jpg is None:
            return

        if self.sensor_trigger_enabled:
            self._sensor_work(jpg, work, now, counted, full)
            return

        # Original behaviour: camera presence itself is the count trigger.
        self._watch_transit(jpg, work, now, counted, full)

    def _watch_transit(self, jpg, work, now, counted, full=None):
        """
        Pick the frame to read for the pack in the gate, and hand it over.

        First attempt fires as soon as the pack has been wholly in view for
        INSIDE_FRAMES frames - that is the earliest a read can be trusted, and
        it lands while the pack is still under the camera. When the gate clears
        a second attempt goes in only if a sharper whole-pack frame turned up.
        """
        in_gate, armed, track, seq = self.counter.snapshot()
        if counted:
            run = self.run.snapshot()
            if not run["active"]:
                self.transit = None
                return
            self.transit = {"n": run["count"], "seq": seq, "best": None, "best_score": -1.0,
                            "inside": 0, "fired": 0, "fired_score": -1.0, "fired_at": 0.0,
                            "started": now}
        tr = self.transit
        if tr is None:
            return

        tr["gated"] = tr.get("gated", False) or in_gate
        gpu = self.reader.gpu is not None
        max_attempts = GPU_ATTEMPTS if gpu else 2
        if track is not None:
            h, w = work.shape
            x0, y0 = int(track["x"] * w), int(track["y"] * h)
            x1, y1 = int((track["x"] + track["w"]) * w), int((track["y"] + track["h"]) * h)
            crop = work[y0:y1, x0:x1]
            sharp = _sharpness(crop)
            # A frame caught in a dark phase of the pulsing light was boosted by
            # the flicker correction: its noise reads as sharpness. Rate it down.
            sharp /= max(1.0, getattr(jpg, "scale", 1.0))
            inside = (track["x"] > 0.02 and track["y"] > 0.02
                      and track["x"] + track["w"] < 0.98 and track["y"] + track["h"] < 0.98
                      and track["w"] * track["h"] > 0.01
                      and not track.get("edge"))          # changed area reaching the border = pack cut off
            area = track["w"] * track["h"]
            # A pack longer than the view is always cut off at the border. It is
            # read while it fills a good part of the view, in a wider centre band,
            # instead of never being "inside" and only read when the gate clears
            # (the end of the pack, or the empty belt behind it).
            oversize = bool(track.get("edge")) and area >= OVERSIZE_AREA
            band = OVERSIZE_BAND if oversize else CENTRE_BAND
            inside = inside or oversize
            cx, cy = track["x"] + track["w"] / 2.0, track["y"] + track["h"] / 2.0
            centred = band[0] <= cx <= band[1] and band[0] <= cy <= band[1]
            score = sharp * (1.0 if inside else 0.25) * (1.0 if centred else 0.6)
            if not inside and area < MIN_PACK_AREA:
                score = -1.0                  # a sliver (shadow, empty belt) is never the frame to read
            if score > tr["best_score"]:
                tr["best"] = (jpg, full, dict(track), sharp)
                tr["best_score"] = score
            tr["inside"] = tr["inside"] + 1 if (inside and centred) else 0
            tr["max_sharp"] = max(tr.get("max_sharp", 0.0), sharp if inside else 0.0)
            sharp_enough = inside and centred and sharp >= SHARP_FRACTION * tr["max_sharp"]
            if tr["fired"] == 0 and tr["inside"] >= self.inside_frames and sharp_enough:
                self._fire(tr, 1, now)
            elif (gpu and 0 < tr["fired"] < max_attempts and sharp_enough
                  and now - tr["fired_at"] >= GPU_ATTEMPT_GAP and self.reader.backlog() == 0):
                # Another look at the same pack, on THIS frame if it is among
                # the sharpest so far: a blurred entering frame is a wasted
                # read, a still frame mid-transit is the one that reads.
                tr["best"] = (jpg, full, dict(track), sharp)
                tr["best_score"] = max(tr["best_score"], score)
                self._fire(tr, tr["fired"] + 1, now)

        # A sensor-announced pack is watched from the moment it is in view, so an
        # empty gate only means "gone" once the pack has been in the gate.
        cleared = armed and not in_gate and (tr["gated"] or not self.sensor_trigger_enabled)
        if cleared or now - tr["started"] > TRANSIT_MAX_SECONDS:
            self._finish_transit(now)

    def _finish_transit(self, now):
        """The pack is gone (or parked): a last look if a sharper frame turned up."""
        tr, self.transit = self.transit, None
        if tr is None:
            return
        max_attempts = GPU_ATTEMPTS if self.reader.gpu is not None else 2
        if tr["best"] is not None and tr["fired"] < max_attempts and (
                tr["fired"] == 0 or tr["best_score"] > tr["fired_score"] * 1.05):
            self._fire(tr, tr["fired"] + 1, now)
        elif tr["fired"] == 0:
            self.reader.report_unread(tr["n"], "not read: no usable picture", now)
        if self.sensor_trigger_enabled:
            self.zone.done(tr["n"])

    def _fire(self, tr, attempt, now):
        jpg, full, track, sharp = tr["best"]
        self.reader.submit(tr["n"], attempt, jpg, track, sharp, nv12=_nv12_of(full))
        tr["fired"] = attempt
        tr["fired_score"] = tr["best_score"]
        tr["fired_at"] = now

    def _supervise(self):
        last_engine_check = 0.0
        while not self.closing:
            # Engines are built in the background at install time (models/build.sh);
            # pick them up the moment all three exist, no restart needed.
            if (self.reader.gpu is None and ppocr is not None and ppocr.available()
                    and time.time() - last_engine_check > 10.0):
                last_engine_check = time.time()
                self._load_gpu_ocr()
            with self.cam_lock:
                cam = self.cam
            if cam is None or not cam.is_alive():
                if cam is not None and getattr(cam, "failed", False) and not self.gst_failed:
                    self.gst_failed = True
                    self.gst_reason = getattr(cam, "fail_reason", "") or "hardware pipeline failed"
                    print("[counter] hardware pipeline failed (%s) - using the CPU capture path"
                          % self.gst_reason, flush=True)
                found = list_cameras()
                if found:
                    pick = self._pick_camera(found)
                    ratio = 1.0
                    if pick.get("backend") == "aravis":
                        cam = AravisCamera(pick, self._on_work, self.camera_controls)
                        ratio = ARAVIS_FPS / 30.0
                    elif CAPTURE == "gst" and not self.gst_failed:
                        cam = GstCamera(pick, self._on_work, self.camera_controls)
                    else:
                        cam = Camera(pick, self._on_frame, self.camera_controls)
                    self.counter.scale_frame_rate(ratio)
                    self.inside_frames = max(INSIDE_FRAMES, int(round(INSIDE_FRAMES * max(1.0, ratio))))
                    cam.start()
                    with self.cam_lock:
                        self.cam = cam
                    print("[counter] using %s (%s)%s" % (pick["name"], pick["node"],
                          (" for camera_id %r" % self.want_camera) if self.want_camera else ""),
                          flush=True)
            else:
                with cam.cond:
                    age = (time.time() - cam.stamp) if cam.stamp else 0
                    streaming = cam.online
                if streaming and age > WATCHDOG_SECONDS and cam.proc is not None:
                    print("[counter] %s stalled %.0fs - restarting" % (cam.node, age), flush=True)
                    try:
                        cam.proc.kill()
                    except Exception:
                        pass
            time.sleep(RESCAN_SECONDS)

    def camera(self):
        with self.cam_lock:
            return self.cam

    def status(self):
        cam = self.camera()
        cs = cam.status() if cam else {"online": False, "fps": 0.0, "name": "", "node": "",
                                       "id": "", "error": "no camera detected"}
        cs.update({"wanted": self.want_camera,
                   "camera_match": self._camera_matches(cam.info, self.want_camera) if cam else False,
                   "width": CAM_W, "height": CAM_H, "serve": [SERVE_W, SERVE_H],
                   "path": cs.get("path", "cpu"),
                   "fallback": self.gst_reason,
                   "focus": self.camera_controls.get("focus_absolute"),
                   "focusing": self.focusing,
                   "focus_progress": round(self.focus_progress, 2)})
        s = {
            "camera": cs,
            "counter": self.counter.status(),
            "run": self.run.snapshot(),
            "gate": self.gate,
            "stream_fps": STREAM_FPS,
            "proximity": self.proximity.status(),
            "proximity_trigger": self.sensor_trigger_enabled,
            "proximity_pending": self.sensor_trigger_enabled and self.zone.waiting() > 0,
            "proximity_exit": self.exit_sensor.status() if self.exit_sensor is not None else None,
            "sensors": self._sensor_status(),
            "motor": self._motor_status(),
            "now": time.time(),
        }
        s.update(self.reader.status())
        s["code_window"] = self.reader.code_window
        return s


SVC = None


# ---------------------------------------------------------------------- http
PAGE = ("""<!doctype html><meta charset="utf-8"><title>ProInspect counter</title>
<style>
 :root{color-scheme:dark}
 body{margin:0;background:#0d1922;color:#cfe6f2;font:14px/1.5 ui-monospace,Menlo,monospace}
 h1{font-size:15px;font-weight:600;margin:14px 16px 4px;color:#8fb6cc}
 .row{display:flex;gap:16px;padding:10px 16px;align-items:flex-start;flex-wrap:wrap}
 .cam{position:relative;background:#0b1620;border:1px solid #1e2a33;border-radius:10px;overflow:hidden;width:640px}
 .cam img{width:100%;display:block}
 .gate{position:absolute;border:2px dashed rgba(255,255,255,.45);border-radius:4px}
 .gate.on{border:3px solid #4fc08a}
 .trk{position:absolute;border:2px solid #f0c040;border-radius:3px;display:none}
 pre{background:#0b1620;border:1px solid #1e2a33;border-radius:10px;padding:10px 14px;min-width:360px;font-size:12px;white-space:pre-wrap}
 .n{font-size:64px;font-weight:700;color:#4fc08a;line-height:1}
 .r{font-size:20px;color:#f0c040;white-space:pre;margin:8px 0}
 #th{max-width:360px;display:block;border:1px solid #1e2a33;border-radius:6px}
</style>
<h1>ProInspect &middot; product counter</h1>
<div class="row">
 <div class="cam"><img src="/stream.mjpg" alt=""><div class="gate" id="g"></div><div class="trk" id="t"></div></div>
 <div><div class="n" id="n">0</div><div class="r" id="r">&mdash;</div><img id="th" alt=""><pre id="s">loading&hellip;</pre></div>
</div>
<script>
var lastN=-1;
function poll(){
  fetch('/status',{cache:'no-store'}).then(function(r){return r.json();}).then(function(s){
    document.getElementById('n').textContent=s.run.count;
    var o=s.ocr||{}; document.getElementById('r').textContent=(o.state==='reading'?'reading #'+o.n+'…':(o.text||'—'));
    if(o.state==='done'&&o.n!==lastN){lastN=o.n;document.getElementById('th').src='/ocr/last.jpg?n='+o.n+'&t='+Date.now();}
    document.getElementById('s').textContent=JSON.stringify(s,null,1);
    var g=document.getElementById('g'), G=s.gate;
    g.style.left=(G.x*100)+'%';g.style.top=(G.y*100)+'%';g.style.width=(G.w*100)+'%';g.style.height=(G.h*100)+'%';
    g.className='gate'+(s.counter.in_gate?' on':'');
    var t=document.getElementById('t'), T=s.counter.track;
    if(T){t.style.display='block';t.style.left=(T.x*100)+'%';t.style.top=(T.y*100)+'%';t.style.width=(T.w*100)+'%';t.style.height=(T.h*100)+'%';}
    else t.style.display='none';
  }).catch(function(){}).then(function(){setTimeout(poll,150);});
}
poll();
</script>""").encode("utf-8")


# Lightweight, cached Jetson telemetry. Independent of counting/OCR.
class _Diagnostics:
    def __init__(self):
        self.lock = threading.Lock()
        self.history = collections.deque(maxlen=120)
        self.latest = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    @staticmethod
    def _parse(line):
        sample = {"time": time.time()}
        cpu = re.search(r"CPU\s+\[([^\]]*)\]", line)
        if cpu:
            values = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%@", cpu.group(1))]
            if values:
                sample["cpu_util"] = round(sum(values) / len(values), 1)
        gpu = re.search(r"GR3D_FREQ\s+(\d+(?:\.\d+)?)%", line)
        if gpu:
            sample["gpu_util"] = float(gpu.group(1))
        for key, pattern in (
            ("cpu_temp", r"\bcpu@([\d.]+)C"),
            ("gpu_temp", r"\bgpu@([\d.]+)C"),
        ):
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                sample[key] = float(match.group(1))
        return sample if len(sample) > 1 else None

    def _worker(self):
        while not self.stop.is_set():
            proc = None
            try:
                proc = subprocess.Popen(
                    ["/usr/bin/tegrastats", "--interval", "1000"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                while not self.stop.is_set():
                    line = proc.stdout.readline()
                    if not line:
                        break
                    sample = self._parse(line)
                    if sample:
                        with self.lock:
                            self.latest = sample
                            self.history.append(sample.copy())
            except Exception as exc:
                print("[diagnostics] telemetry unavailable: %s" % exc, flush=True)
            finally:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1)
                    except Exception:
                        proc.kill()
            self.stop.wait(2)

    def snapshot(self):
        with self.lock:
            return {
                "current": self.latest.copy(),
                "history": list(self.history),
            }


DIAGNOSTICS = _Diagnostics()


# Routes that can move the conveyor (or re-arm it after a fault). Served only to
# requests from this machine: the kiosk loads the HMI from 127.0.0.1, so the
# panel keeps working while other devices on the network cannot drive the belt.
CONVEYOR_ROUTES = ("/run/start", "/run/stop", "/motor/clear_fault")
# Loopback alone does not stop a web page shown in a browser on this machine
# from firing these routes with an <img> or a form. The panel's own fetches
# carry this header, which no plain cross-origin request can: a page from
# another origin would need a CORS preflight, and this server answers no
# OPTIONS. The Host check turns away DNS-rebinding pages (Host is their name).
PANEL_HEADER = "X-ProInspect-Panel"
PANEL_HOSTS = ("127.0.0.1", "localhost", "[::1]",
               "192.168.50.1")   # the Jetson's address on the HMI Pi's direct ethernet link
# The station panel now runs on a Raspberry Pi wired straight to the Jetson
# (enP8p1s0, 192.168.50.0/24). Only that one address counts as the panel;
# any other network client (Wi-Fi laptops, etc.) is still refused.
PANEL_PEERS = ("192.168.50.2",)


def is_loopback(host):
    host = str(host or "")
    if host.startswith("::ffff:"):
        host = host[len("::ffff:"):]
    return host == "::1" or host.startswith("127.")


def is_panel_peer(host):
    host = str(host or "")
    if host.startswith("::ffff:"):
        host = host[len("::ffff:"):]
    return is_loopback(host) or host in PANEL_PEERS


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _params(self):
        out = {}
        if "?" in self.path:
            for part in self.path.split("?", 1)[1].split("&"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    out[unquote_plus(k)] = unquote_plus(v)
        return out

    def _send(self, body, ctype="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass                        # the panel closed its poll early; nothing to report

    def _from_panel(self):
        """True when the request comes from this machine or the HMI Pi (the station panel)."""
        return is_panel_peer(self.client_address[0] if self.client_address else "")

    def _conveyor_refusal(self):
        """Why this request may not touch the conveyor, or None for the panel itself."""
        if not self._from_panel():
            return "conveyor control is only allowed from the station panel"
        host = str(self.headers.get("Host", "")).strip().lower()
        if host not in PANEL_HOSTS and host not in ["%s:%d" % (h, PORT) for h in PANEL_HOSTS]:
            return "conveyor control refused: unexpected Host %r" % host
        if self.headers.get(PANEL_HEADER) != "1":
            return "conveyor control refused: request did not come from the panel page"
        return None

    def _json(self, obj, code=200):
        self._send(json.dumps(obj).encode(), "application/json", code)

    def do_POST(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?")[0]
        p = self._params()
        svc = SVC

        if path == "/status":
            self._json(svc.status())
        elif path == "/diagnostics":
            self._json(DIAGNOSTICS.snapshot())
            
        elif path == "/api/reports/batches":
            db_path = pathlib.Path("/mnt/proinspect-data/proinspect.db")
            if not db_path.exists():
                self._json({"ok": True, "batches": []})
            else:
                try:
                    from reports_db import ReportsDB
                    db = ReportsDB(str(db_path))
                    self._json({"ok": True, "batches": db.list_batches(limit=500)})
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 503)
        elif path.startswith("/products/"):
            import mimetypes
            from pathlib import PurePosixPath

            name = path[len("/products/"):]
            if not name or "/" in name or name in (".", ".."):
                self._json({"ok": False, "error": "not found"}, 404)
            else:
                image_path = pathlib.Path(__file__).resolve().parent / "ui" / "products" / name
                if image_path.is_file() and image_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    self._send(
                        image_path.read_bytes(),
                        mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
                    )
                else:
                    self._json({"ok": False, "error": "not found"}, 404)

        elif path == "/frame.jpg":
            # The latest full-resolution camera frame, the camera's own MJPEG
            # untouched: what the pharma inspection engine on this machine reads.
            cam = svc.camera()
            raw = getattr(cam, "raw", None) if (cam is not None and cam.online) else None
            if raw:
                self._send(raw, "image/jpeg")
            else:
                self._json({"ok": False, "error": "no camera frame"}, 503)

        elif path == "/snapshot.jpg":
            cam = svc.camera()
            got = cam.wait_frame(-1, timeout=1.5) if cam and cam.online else None
            self._send(got[0] if got else _placeholder("NO CAMERA", "nothing attached"),
                       "image/jpeg")

        elif path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            seq = -1
            try:
                while True:
                    cam = svc.camera()          # re-resolved: the worker can be replaced
                    jpg = None
                    if cam is not None:
                        got = cam.wait_frame(seq, timeout=1.0)
                        if got:
                            jpg, seq = got
                    if jpg is None:
                        jpg = _placeholder("NO SIGNAL", "camera not responding")
                        time.sleep(0.5)
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        elif path in CONVEYOR_ROUTES and self._conveyor_refusal():
            # The conveyor moves a real belt: only the station's own panel
            # (the kiosk page, on this machine) may start, stop or clear it.
            self._json({"ok": False, "error": self._conveyor_refusal()}, 403)

        elif path == "/run/start":
            conveyor = p.get("conveyor") == "1"
            run = svc.start_run(p.get("product", "")[:80], p.get("recipe", "")[:80], conveyor=conveyor)
            # The drive's answer (accepted, or why not) goes back to the press that asked.
            self._json({"ok": True, "run": run, "motor": svc.motor_last_request if conveyor else None})
        elif path == "/run/stop":
            run = svc.stop_run()
            self._json({"ok": True, "run": run, "motor": svc.motor_last_request})
        elif path == "/run/reset":
            svc.reader.clear()
            svc.reset_tracking()
            self._json({"ok": True, "run": svc.run.reset()})

        elif path == "/motor/status":
            self._json(svc._motor_status())
        elif path == "/motor/clear_fault":
            # Operator acknowledgement only: nothing restarts, a new /run/start is needed.
            try:
                self._json({"ok": True, "motor": svc.motor.clear_fault()})
            except Exception as exc:
                self._json({"ok": False, "error": "motor control error: %s" % exc}, 500)

        elif path == "/gate/get":
            self._json(svc.gate)
        elif path == "/gate/set":
            self._json({"ok": True, "gate": svc.set_gate(p)})

        elif path == "/belt/events":
            with svc.counter.lock:
                evs = list(svc.counter.events)
            cam = svc.cam
            self._json({"fps": getattr(cam, "fps", 0.0) if cam is not None else 0.0, "events": evs})

        elif path == "/belt/learn":
            svc.counter.start_learning()
            self._json({"ok": True})

        elif path == "/config":
            if p:
                self._json({"ok": True, "thresholds": svc.set_thresholds(p)})
            else:
                self._json({"enter": svc.counter.enter, "leave": svc.counter.leave})

        elif path == "/code/set":
            self._json(svc.set_code_window(p))
        elif path == "/code/clear":
            self._json(svc.set_code_window({"clear": "1"}))

        elif path == "/camera/focus":
            self._json({"ok": svc.focus_sweep(), "focusing": True})
        elif path == "/camera/set":
            self._json({"ok": True, "controls": svc.set_camera(p)})
        elif path == "/camera/get":
            self._json(dict(svc.camera_controls))

        elif path == "/ocr/last.jpg":
            n = p.get("n")
            try:
                n = int(n) if n is not None else None
            except ValueError:
                n = None
            jpg = svc.reader.thumb(n)
            self._send(jpg if jpg else _placeholder("NO READ", "nothing read yet"), "image/jpeg")

        elif path == "/ocr/pack.jpg":
            with svc.reader.lock:
                lp = svc.reader.last_pack
            self._send(lp["jpg"] if lp else _placeholder("NO PACK", "pass a pack first"), "image/jpeg")

        elif path == "/ocr/view.jpg":
            with svc.reader.lock:
                lp = svc.reader.last_pack
            out = None
            if lp:
                im = cv2.imdecode(np.frombuffer(lp["jpg"], np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    ok, enc = cv2.imencode(".jpg", enhance_for_display(im, 1600), [cv2.IMWRITE_JPEG_QUALITY, 86])
                    out = enc.tobytes() if ok else None
            self._send(out if out else _placeholder("NO PACK", "pass a pack first"), "image/jpeg")

        elif path == "/ocr/frame.jpg":
            with svc.reader.lock:
                jpg = svc.reader.frame_jpg
            self._send(jpg if jpg else _placeholder("NO READ", "nothing read yet"), "image/jpeg")

        elif path in ("/", "/index.html", "/recipes.html", "/run.html", "/diagnostics-ui", "/reports.html", "/network.html"):
            ui_dir = pathlib.Path(__file__).resolve().parent / "ui"
            filename = {
                "/": "index.html",
                "/index.html": "index.html",
                "/products.html": "products.html",
                "/recipes.html": "recipes.html",
                "/run.html": "run.html",
                "/diagnostics-ui": "diagnostics.html",
                "/reports.html": "reports.html",
                "/network.html": "network.html",
            }[path]
            page = ui_dir / filename
            try:
                self._send(page.read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self._json({"ok": False, "error": "UI page unavailable"}, 500)
        elif path in ("/app.css", "/fonts.css", "/app.js", "/logo-icon.png",
                      "/data/products.json", "/products.html"):
            ui_dir = pathlib.Path(__file__).resolve().parent / "ui"
            relative = {
                "/app.css": "app.css",
                "/fonts.css": "fonts.css",
                "/app.js": "app.js",
                "/logo-icon.png": "logo-icon.png",
                "/data/products.json": "data/products.json",
                "/products.html": "products.html",
            }[path]
            asset = ui_dir / relative
            content_types = {
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".png": "image/png",
                ".json": "application/json; charset=utf-8",
                ".html": "text/html; charset=utf-8",
            }
            try:
                self._send(asset.read_bytes(), content_types[asset.suffix])
            except OSError:
                self._json({"ok": False, "error": "UI asset unavailable"}, 404)

        else:
            self._json({"ok": False, "error": "not found"}, 404)


if __name__ == "__main__":
    import traceback
    SVC = Service()
    # systemd stops the unit with SIGTERM: turn it into a normal exit so the
    # engines and the GPIO line are released below.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print("[counter] serving on http://0.0.0.0:%d/" % PORT, flush=True)
    code = 0
    try:
        srv.serve_forever()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0
    except KeyboardInterrupt:
        pass
    except BaseException:
        traceback.print_exc()          # keep the real cause in the log
        code = 1
    finally:
        try:
            srv.server_close()
            SVC.close()
        except Exception:
            traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Skip interpreter finalization: daemon threads still inside cv2/numpy
        # would be force-unwound through C++ frames and abort() the process.
        os._exit(code)
