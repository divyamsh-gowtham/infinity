"""
Entry and exit pouch sensors, on a simulated belt. No camera, GPU, GPIO or
report database needed.

What must hold:
  1. a pin reading becomes an edge only after it has held (debounce), and the
     level found at start-up is not an edge;
  2. at 70 and 100 packs/min every pack is counted once, read, and leaves;
  3. a dead entry or exit sensor, or one stuck ON, loses no pack and is reported;
  4. a hand at the entry sensor counts nothing;
  5. pouches too close together for the camera to tell apart are reported as
     uninspected, never lost in silence;
  6. a pack whose read ends after the next pack arrived still gets its result
     in the report, and a pack that cannot be read is reported as a FAIL;
  7. a slow look stops when a newer pack is waiting, and is then no PASS.

Run:  python3 tests_two_sensors.py
"""
import os
import pathlib
import sys
import tempfile
import threading
import time
import types

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import counter_service as cs  # noqa: E402
import ocr  # noqa: E402

cs.DEBUG_ON = False
TMP = pathlib.Path(tempfile.mkdtemp(prefix="two_sensors_"))
cs.BELT_FILE = TMP / "belt.png"
results = []


def check(label, ok, detail=""):
    results.append(bool(ok))
    print("  %s  %s%s" % ("PASS" if ok else "FAIL", label, ("  (" + detail + ")") if detail else ""))


# 1. the pin reader ------------------------------------------------------------
class FakeGPIO:
    BOARD, IN, LOW, HIGH = "board", "in", 0, 1
    level = {15: 1, 7: 1}
    setups = []

    def setmode(self, m): pass
    def setup(self, pin, d): self.setups.append((pin, d))
    def input(self, pin): return self.level[pin]
    def cleanup(self, pin): pass


s = cs.ProximitySensor(enabled=False)
for i, v in enumerate([1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1]):       # one glitch, one real pulse
    s.sample(v == 0, i * 0.005)
check("glitch ignored, pulse gives one ON and one OFF edge", [e[1] for e in s.update()["events"]] == [True, False])

cs.GPIO = FakeGPIO()
pins = [cs.ProximitySensor(15, True, True, "entry"), cs.ProximitySensor(7, True, True, "exit")]
time.sleep(0.1)
first = [p.update()["events"] for p in pins]
FakeGPIO.level[7] = 0
time.sleep(0.1)
mid = [p.update() for p in pins]
for p in pins:
    p.close()
check("pins 15 and 7 are inputs, LOW on pin 7 is a pouch at the exit only",
      FakeGPIO.setups == [(15, "in"), (7, "in")] and first == [[], []] and not mid[0]["events"]
      and [e[1] for e in mid[1]["events"]] == [True])
cs.GPIO = None
check("no Jetson.GPIO: sensor not available, service falls back to the camera",
      not cs.ProximitySensor(15, True, True).available)


# 2-5. the belt ------------------------------------------------------------------
class Sensor:
    """A sensor on the simulated belt."""
    enabled = available = True
    last_error = ""

    def __init__(self, name, pin):
        self.name, self.pin, self.detected, self.since, self.ev = name, pin, False, time.time(), []

    def set(self, on, t):
        if on != self.detected:
            self.detected, self.since = on, t
            self.ev.append((t, on))

    def update(self):
        ev, self.ev = self.ev, []
        return {"detected": self.detected, "events": ev}

    def status(self):
        return {}


WW, WH = cs.WORK_W, cs.WORK_H
BELT = np.full((WH, WW), 200, np.uint8)
FPS = 60.0
# mm along the belt: entry sensor 0, camera view 250..450, exit sensor 600
VIEW0, VIEW, EXIT = 250.0, 200.0, 600.0


def simulate(ppm=70, packs=12, pitch=400.0, length=130.0, entry="ok", exit_="ok", extra_entry=()):
    svc = cs.Service.__new__(cs.Service)
    svc.gate = {"x": 0.30, "y": 0.25, "w": 0.40, "h": 0.50}
    svc.counter = cs.ProductCounter(svc.gate)
    svc.counter.on_count = None
    svc.counter.scale_frame_rate(FPS / 30.0)
    svc.inside_frames = 4
    svc.run = cs.RunState(TMP / "run.json")
    svc.run.start("P", "R")
    svc.run.reset()
    svc.reader = cs.Reader(svc.run)
    svc.reader.gpu = object()
    looks, started = [], []
    svc.reader.submit = lambda n, a, j, t, sh, nv12=None: looks.append((n, a))
    svc.proximity, svc.exit_sensor = Sensor("entry", 15), Sensor("exit", 7)
    svc.sensor_trigger_enabled = True
    svc.focusing, svc.cam = False, None
    svc.reset_tracking()
    t0 = time.time()
    for i in range(svc.counter.learn_frames + 2):
        svc._on_work(BELT, b"jpg", t0 + i / FPS)
    t0 += 2.0
    speed = pitch * ppm / 60.0
    total = (EXIT + length + 100 + pitch * (packs - 1)) / speed
    t = 0.0
    while t < total:
        front = [speed * t - k * pitch for k in range(packs)]
        at = lambda x: any(f - length <= x <= f for f in front)
        on_e = {"ok": at(0), "dead": False, "stuck": True}[entry] or any(a <= t <= b for a, b in extra_entry)
        svc.proximity.set(on_e, t0 + t)
        svc.exit_sensor.set({"ok": at(EXIT), "dead": False, "stuck": True}[exit_], t0 + t)
        img = BELT.copy()
        for f in front:
            x1, x0 = (f - VIEW0) / VIEW * WW, (f - length - VIEW0) / VIEW * WW
            if x1 > 0 and x0 < WW:
                cv2.rectangle(img, (int(x0), int(WH * .2)), (int(x1), int(WH * .8)), 60, -1)
                cv2.putText(img, "27SEP26", (int(x0) + 30, WH // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 230, 2)
        before = svc.run.snapshot()["count"]
        svc._on_work(img, b"jpg", t0 + t)
        if svc.run.snapshot()["count"] > before:
            started.append(t)
        t += 1 / FPS
    for i in range(3):
        svc._on_work(BELT, b"jpg", t0 + t + cs.ZONE_SECONDS + 1 + i)
    return svc, looks, started


def outcome(svc, looks):
    first = [n for n, a in looks if a == 1]
    return svc.run.snapshot()["count"], first, svc.zone.status()


for ppm in (70, 100):
    svc, looks, _ = simulate(ppm=ppm)
    n, first, z = outcome(svc, looks)
    check("%d packs/min: 12 pouches, 12 counted, each read, all left" % ppm,
          n == 12 and first == list(range(1, 13)) and z["inside"] == z["entry_missed"] == z["exit_missed"] == z["not_seen_by_camera"] == 0
          and svc.transit is None and not svc._sensor_status()["warnings"], "count %d, zone %s" % (n, z))
for which, kw in (("entry sensor dead", {"entry": "dead"}), ("entry sensor stuck ON", {"entry": "stuck"}),
                  ("exit sensor dead", {"exit_": "dead"}), ("both dead", {"entry": "dead", "exit_": "dead"})):
    svc, looks, _ = simulate(**kw)
    n, first, z = outcome(svc, looks)
    warn = " ".join(svc._sensor_status()["warnings"])
    need = [w for w in ("entry", "exit") if kw.get("entry" if w == "entry" else "exit_")]
    check("%s: still 12 counted and read, and a warning" % which,
          n == 12 and first == list(range(1, 13)) and all(w + " sensor" in warn for w in need), warn or "no warning")
svc, looks, _ = simulate(packs=3, pitch=2500.0, extra_entry=((1.2, 1.5),))
n, first, z = outcome(svc, looks)
check("a hand at the entry sensor is not a pouch", n == 3 and first == [1, 2, 3] and z["not_seen_by_camera"] == 1, "count %d %s" % (n, z))
svc, looks, _ = simulate(packs=6, pitch=136.0, length=130.0)
n, first, z = outcome(svc, looks)
check("pouches 6 mm apart: the ones the camera cannot tell apart are reported as uninspected",
      n + z["uninspected"] == 6 and "without being inspected" in " ".join(svc._sensor_status()["warnings"]),
      "count %d, uninspected %d" % (n, z["uninspected"]))


# 6-7. the reader -------------------------------------------------------------------
class DevImage:
    """Stand-in for the GPU image, so the GPU reading path runs anywhere."""
    def __init__(self, a): self.a, (self.h, self.w) = a, a.shape[:2]
    upload = classmethod(lambda cls, a: cls(a))
    def roi(self, x, y, w, h): return DevImage(self.a[y:y + h, x:x + w])
    def download(self): return self.a


cs.gpuimg = types.SimpleNamespace(DevImage=DevImage)
SAMPLE = "Batch No: A011226\nMRP: Rs. 139.00\nBest Before: 30/05/2027"
LINES = ["Batch No A011226", "MRP Rs. 139.00", "Best Before 30/05/2027"]
JPG = cv2.imencode(".jpg", np.full((1500, 1500, 3), 200, np.uint8))[1].tobytes()
TRACK = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


def make_reader(lines, pass_s):
    run = cs.RunState(TMP / "run_r.json")
    run.start("P", "R1", expected=SAMPLE)
    rd = cs.Reader(run)
    rd.gpu = object()
    rd.batches = [{"id": "R1", "name": "Chana", "expected": SAMPLE, "fields": ocr.find_codes(SAMPLE),
                   "keywords": [ocr.squash(k) for k in ("A011226", "139.00", "30/05/2027")],
                   "kw_raw": ["A011226", "139.00", "30/05/2027"], "sample": SAMPLE}]
    rd._start_barcode = lambda *a: []

    def fake(*a, **k):
        time.sleep(pass_s)
        t = "\n".join(lines)
        return {"text": t, "lines": lines, "all_lines": [{"text": x} for x in lines], "fields": ocr.find_codes(t),
                "conf": 95.0, "rotate": 0, "box": None, "via": "gpu", "code_score": 2.0, "reads": 1, "error": "",
                "ms": 1, "match": ocr.compare(t, SAMPLE)}
    ocr.read_pack_gpu = fake
    rep = []
    rd.on_accepted_result = lambda r, s: rep.append((r["n"], r["verdict"]["state"]))
    return rd, rep


def feed(rd, packs, gap, jpg=JPG):
    rd.start()
    for n in range(1, packs + 1):
        rd.submit(n, 1, jpg, TRACK, 1.0)
        time.sleep(gap)
    end = time.time() + 30
    while (rd.backlog() or rd.busy) and time.time() < end:
        time.sleep(0.02)
    time.sleep(0.1)


rd, rep = make_reader(LINES, 0.15)
feed(rd, 10, 0.10)                      # every read ends after the next pack has arrived
final = dict(rep)
check("reads slower than the packs: every pack is in the report", sorted(final) == list(range(1, 11)), "%s" % rep)
check("log stays in pack order", [e["n"] for e in rd.status()["ocr_log"]] == sorted(e["n"] for e in rd.status()["ocr_log"]))

rd, rep = make_reader(LINES, 0.01)
feed(rd, 1, 0.1, jpg=b"not a picture")
check("a picture that cannot be read is a FAIL in the report, not a gap", rep == [(1, "fail")], "%s" % rep)
rd.submit(1, 2, JPG, TRACK, 1.0)
time.sleep(0.5)
check("... and a good later look replaces it", rep[-1] == (1, "pass"), "%s" % rep)

rd, rep = make_reader(LINES[:2], 0.25)  # one field missing: normally the full look, many passes
t = time.time()
rd.submit(1, 1, JPG, TRACK, 1.0)
rd.submit(2, 1, JPG, TRACK, 1.0)
rd._process(rd._next())
busy = time.time() - t
t = time.time()
rd._process(rd._next())
alone = time.time() - t
check("a look stops soon after %.1f s when a newer pack waits, and is no PASS" % cs.LOOK_SECONDS,
      busy < cs.LOOK_SECONDS + 0.4 and alone > 1.5 and rep[0] == (1, "fail"), "%.2f s, %.2f s when nothing waits" % (busy, alone))

print("\n%d/%d checks passed" % (sum(results), len(results)))
os._exit(0 if all(results) else 1)
