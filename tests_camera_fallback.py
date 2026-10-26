#!/usr/bin/env python3
"""
Service._product_camera when the product's camera is (not) attached.

No hardware: list_cameras, the catalogue and the capture thread are stubbed.
Run from this directory:  python3 tests_camera_fallback.py
"""
import json
import pathlib
import sys
import tempfile
import threading

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import counter_service as cs  # noqa: E402

FAILS = []


def check(label, ok, detail=""):
    print("%s  %s%s" % ("PASS" if ok else "FAIL", label, ("  (" + detail + ")") if detail and not ok else ""))
    if not ok:
        FAILS.append(label)


HZ = {"id": "usb-HZ_USB_Camera_20220301104-video-index0", "name": "USB Camera: USB camera", "node": "/dev/video0"}
OPENAI = {"id": "usb-SunplusIT_OPENAICAM-video-index0", "name": "OPENAICAM", "node": "/dev/video2"}


class FakeCam:
    def __init__(self, info):
        self.info, self.name, self.node = info, info["name"], info["node"]
        self.controls, self.applied, self.stop_flag, self.proc = {}, [], False, None

    def apply_controls(self, ctl):
        self.applied.append(dict(ctl))
        self.controls = dict(ctl)

    def is_alive(self):
        return True

    def join(self, timeout=None):
        pass


def make_service(cam, attached, catalogue):
    s = cs.Service.__new__(cs.Service)
    s.cam, s.cam_lock = cam, threading.Lock()
    s.want_camera, s._camera_warned = "", ""
    s.camera_controls = {"exposure_time_absolute": 100}
    s.stopped, s.relearned = [], 0
    s._stop_camera = lambda c: s.stopped.append(c)
    s._relearn_belt_when_clear = lambda: setattr(s, "relearned", s.relearned + 1)
    cs.list_cameras = lambda pinned=True: list(attached)
    cs.CATALOGUE = catalogue
    return s


tmp = pathlib.Path(tempfile.mkdtemp()) / "products.json"
tmp.write_text(json.dumps({"products": [
    {"id": "PRD-1006", "camera_id": "OPENAICAM", "camera": {"exposure_time_absolute": 60}},
    {"id": "PRD-1003", "camera": {"exposure_time_absolute": 60}},
]}))

# 1. wanted camera missing: no teardown, controls applied to the running one
cam = FakeCam(HZ)
s = make_service(cam, [HZ], tmp)
s._product_camera("PRD-1006")
check("missing camera: running camera not stopped", s.stopped == [], "stopped %r" % s.stopped)
check("missing camera: product controls applied", cam.applied == [{"exposure_time_absolute": 60}], repr(cam.applied))
check("missing camera: belt relearned", s.relearned == 1, "relearned %d" % s.relearned)
check("missing camera: want_camera kept for a later plug-in", s.want_camera == "OPENAICAM", s.want_camera)
s._product_camera("PRD-1006")
check("second start of same product: still no teardown", s.stopped == [], "stopped %r" % s.stopped)

# 2. wanted camera attached: it switches as before
cam = FakeCam(HZ)
s = make_service(cam, [HZ, OPENAI], tmp)
s._product_camera("PRD-1006")
check("attached camera: switch happens", s.stopped == [cam], "stopped %r" % s.stopped)
check("attached camera: controls not pushed to the old camera", cam.applied == [], repr(cam.applied))

# 3. product with no camera_id on the default camera: unchanged behaviour
cam = FakeCam(HZ)
s = make_service(cam, [HZ], tmp)
s._product_camera("PRD-1003")
check("default product: no teardown", s.stopped == [], "stopped %r" % s.stopped)
check("default product: controls applied", cam.applied == [{"exposure_time_absolute": 60}], repr(cam.applied))

print("\n%d failed" % len(FAILS) if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
