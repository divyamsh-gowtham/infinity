"""
The CPU/GPU split of the inspection pipeline, exercised offline (no camera).

What must hold:
  1. engine outputs read straight from mapped host memory (zero-copy) equal the
     device-buffer + memcpy path bit for bit, and the mode is reported;
  2. when the GPU reader fails to load, or a GPU step fails on one pack, the
     CPU path takes over for that pack and the reason is visible in status;
  3. the reader queue never discards a pack's first look, discards only extra
     looks when behind, counts every discard, and extra looks are only fired
     while the reader has nothing waiting (backpressure);
  4. a late look at an earlier pack never displaces a newer pack's result;
  5. an empty belt fires nothing, keeps the full-frame valve shut and the
     reader idle;
  6. an undecodable frame is reported as an error and the reader thread lives;
  7. the sensor-triggered inspection path counts once and starts a transit;
  8. engines and the reader release their memory on close, twice is fine.

Run:  python3 tests_pipeline.py
"""
import os
import pathlib
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, "/home/jark/proinspect")
import counter_service as cs  # noqa: E402
import gpu  # noqa: E402
import ocr  # noqa: E402

cs.DEBUG_ON = False
HERE = pathlib.Path(__file__).resolve().parent
# Scratch files go next to the other tests' (config/), never over live files:
# the learned belt in particular is redirected, as tests_transit does.
SCRATCH = pathlib.Path(os.environ.get("PROINSPECT_TEST_DIR", str(cs.CONFIG)))
SCRATCH.mkdir(parents=True, exist_ok=True)
cs.BELT_FILE = SCRATCH / "belt_pipeline_test.png"
results = []


def check(label, ok, detail=""):
    results.append(ok)
    print("  %s  %s%s" % ("PASS" if ok else "FAIL", label, ("  (" + detail + ")") if detail else ""))


def jpeg(img, q=85):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return enc.tobytes()


W, H = 1280, 720
CODE = "623304515A  10:20 B\nAUG/26 - JUL/27"
rng = np.random.default_rng(11)


def belt():
    img = np.full((H, W, 3), 205, np.uint8)
    return np.clip(img + rng.normal(0, 3, (H, W, 1)), 0, 255).astype(np.uint8)


def pouch():
    img = belt()
    pw, ph = 420, 300
    x0, y0 = (W - pw) // 2, (H - ph) // 2
    body = np.full((ph, pw, 3), (95, 70, 60), np.uint8)
    px, py, pwid, phgt = 210, 150, 190, 110
    cv2.rectangle(body, (px, py), (px + pwid, py + phgt), (246, 246, 246), -1)
    cv2.putText(body, "623304515A 10:20 B", (px + 8, py + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(body, "AUG/26 - JUL/27", (px + 8, py + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    img[y0:y0 + ph, x0:x0 + pw] = body
    return img, {"x": (x0 - 20) / W, "y": (y0 - 20) / H, "w": (pw + 40) / W, "h": (ph + 40) / H}


def wait_done(rd, n, attempt=None, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = rd.status()
        o = st["ocr"]
        if o.get("state") == "done" and o.get("n") == n and (attempt is None or o.get("attempt") == attempt) \
                and st["ocr_pending"] == 0 and not st["ocr_busy"]:
            return o
        time.sleep(0.05)
    return rd.status()["ocr"]


def wait_idle(rd, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = rd.status()
        if st["ocr_pending"] == 0 and not st["ocr_busy"]:
            return
        time.sleep(0.05)


readers = []


def make_reader():
    """A started reader on the GPU engines when they exist, else tesseract."""
    rd = cs.Reader(run)
    if ENGINES:
        rd.gpu = ppocr.PPOCR()
        rd.engine_name = "gpu"
    rd.start()
    readers.append(rd)
    return rd


GPU = gpu.gpu_available()
try:
    import ppocr
    ENGINES = GPU and ppocr.available()
except Exception:
    ENGINES = False

# 1. zero-copy outputs equal the copy path -----------------------------------
if ENGINES:
    e = gpu.TRTEngine(cs.HERE / "models" / "ppocr_rec.engine")
    x = np.random.default_rng(1).random((1, 3, 48, 320), np.float32)
    inp = SCRATCH / "rec_in.npy"
    np.save(inp, x)
    zc = e.infer(x)
    mode = e.io_mode
    e.close()
    code = ("import sys; sys.path.insert(0, %r)\nimport numpy as np\nfrom gpu import TRTEngine\n"
            "e = TRTEngine(sys.argv[1]); print(e.io_mode, e.io_reason)\nnp.save(sys.argv[2], e.infer(np.load(sys.argv[3])))\n"
            % str(HERE))
    out = SCRATCH / "rec_copy.npy"
    p = subprocess.run([sys.executable, "-c", code, str(cs.HERE / "models" / "ppocr_rec.engine"), str(out), str(inp)],
                       env=dict(os.environ, PROINSPECT_TRT_ZEROCOPY="0"), capture_output=True, text=True, timeout=120)
    cp = np.load(out) if out.exists() else None
    check("engine outputs: zero-copy mode active", mode == "zero-copy", "mode %s" % mode)
    check("engine outputs: PROINSPECT_TRT_ZEROCOPY=0 selects the copy path and says why",
          p.stdout.startswith("copy ") and "disabled" in p.stdout, p.stdout.strip()[:80])
    check("engine outputs: zero-copy equals copy path bit for bit",
          cp is not None and np.array_equal(zc, cp), "max diff %s" % (None if cp is None else float(np.abs(zc - cp).max())))
    check("engine outputs: result is owned (not a view on the reused buffer)", zc.flags.owndata)
    for f in (inp, out):
        try:
            f.unlink()
        except OSError:
            pass
else:
    print("  (no TensorRT engines; zero-copy checks skipped)")

# 2. GPU init failure and per-pack GPU failure fall back to the CPU ----------
run = cs.RunState(SCRATCH / "run_pipeline.json")
run.start("PRD-1002", "RCP-1201", expected=CODE)


class _Svc:
    """Just enough of Service for _load_gpu_ocr."""

    def __init__(self):
        self.reader = cs.Reader(run)


if cs.ppocr is not None:
    orig_ppocr = cs.ppocr.PPOCR

    class Broken(object):
        def __init__(self, *a, **k):
            raise RuntimeError("simulated engine load failure")
    cs.ppocr.PPOCR = Broken
    try:
        s = _Svc()
        cs.Service._load_gpu_ocr(s)
    finally:
        cs.ppocr.PPOCR = orig_ppocr
    st = s.reader.status()
    check("GPU init failure -> tesseract engine, reason in status",
          s.reader.gpu is None and st["ocr_engine"] == "tesseract" and "simulated" in st["ocr_fallback"],
          "engine %s fallback %r" % (st["ocr_engine"], st["ocr_fallback"]))

frame, track = pouch()
if ENGINES:
    rd = make_reader()
    orig_read = rd.gpu.read
    rd.gpu.read = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated NPP failure"))
    rd.submit(1, 1, jpeg(frame), track, 1.0)
    o = wait_done(rd, 1)
    rd.gpu.read = orig_read
    st = rd.status()
    check("GPU step failure on a pack -> read by tesseract, reason in status",
          o.get("engine") == "tesseract" and (o.get("match") or {}).get("ok") is True and "simulated" in st["ocr_fallback"],
          "engine %s text %r fallback %r" % (o.get("engine"), o.get("text"), st["ocr_fallback"]))
    rd.submit(2, 1, jpeg(frame), track, 1.0)
    o = wait_done(rd, 2)
    check("next pack is back on the GPU", o.get("engine") == "gpu" and (o.get("match") or {}).get("ok") is True,
          "engine %s text %r" % (o.get("engine"), o.get("text")))
    check("status reports the GPU io mode", st["gpu_io"] == "zero-copy", st["gpu_io"])
    # an NV12 frame that cannot be uploaded: the JPEG is decoded instead
    rd.submit(3, 1, jpeg(frame), track, 1.0, nv12=(b"short", W, H))
    o = wait_done(rd, 3)
    check("bad NV12 buffer -> JPEG decoded and uploaded, reason in status",
          rd.frame_path == "jpeg->gpu" and (o.get("match") or {}).get("ok") is True and "NV12" in rd.status()["ocr_fallback"],
          "frame_path %s fallback %r" % (rd.frame_path, rd.status()["ocr_fallback"]))
    rd.close()
    check("reader.close() releases the engines", rd.gpu is None)
else:
    print("  (no TensorRT engines; per-pack GPU fallback checks skipped)")

# 3. queue policy ----------------------------------------------------------
rd = cs.Reader(run)                     # not started: the queue is inspected directly
jpg = jpeg(frame)
for a in range(1, 5):
    rd.submit(1, a, jpg, track, 1.0)
check("queue holds %d looks" % cs.READER_QUEUE, rd.backlog() == 4 and rd.dropped == 0, "backlog %d" % rd.backlog())
rd.submit(1, 5, jpg, track, 1.0)
qs = [(j["n"], j["attempt"]) for j in rd.q]
check("queue full: the oldest EXTRA look is dropped, the first look stays",
      qs == [(1, 1), (1, 3), (1, 4), (1, 5)] and rd.dropped == 1, "%s dropped %d" % (qs, rd.dropped))
rd.submit(2, 1, jpg, track, 1.0)
qs = [(j["n"], j["attempt"]) for j in rd.q]
check("a new pack's first look drops the earlier pack's extra looks",
      qs == [(1, 1), (2, 1)] and rd.dropped == 4, "%s dropped %d" % (qs, rd.dropped))
for a in range(2, 5):
    rd.submit(2, a, jpg, track, 1.0)
rd.submit(3, 1, jpg, track, 1.0)
rd.submit(4, 1, jpg, track, 1.0)
rd.submit(5, 1, jpg, track, 1.0)
qs = [(j["n"], j["attempt"]) for j in rd.q]
check("first looks of five packs: only the oldest first look is dropped when the queue is full",
      qs == [(2, 1), (3, 1), (4, 1), (5, 1)], "%s" % qs)
check("status counts the drops", rd.status()["ocr_dropped"] == rd.dropped and rd.status()["ocr_pending"] == 4,
      "dropped %d pending %d" % (rd.status()["ocr_dropped"], rd.status()["ocr_pending"]))

# backpressure: extra looks only while nothing is waiting ---------------------
svc = cs.Service.__new__(cs.Service)
svc.gate = {"x": 0.30, "y": 0.25, "w": 0.40, "h": 0.50}
svc.counter = cs.ProductCounter(svc.gate)
svc.run = run
svc.counter.on_count = svc.run.bump
svc.reader = cs.Reader(run)
svc.reader.gpu = object()               # "a GPU reader is present" for the attempt rules
svc.transit = None
svc.proximity = cs.ProximitySensor()
svc.sensor_trigger_enabled = False
svc.sensor_pending = svc.sensor_pending_at = svc.sensor_sequence = 0
svc.cam = None
svc.cam_lock = threading.Lock()
svc.focusing = False
fired = []
svc.reader.submit = lambda n, a, j, t, s, nv12=None: fired.append((n, a)) or svc.reader.q.append({"n": n, "attempt": a})
work_belt = np.full((cs.WORK_H, cs.WORK_W), 200, np.uint8)
svc.counter.start_learning()
for _ in range(cs.LEARN_FRAMES + 1):
    svc._on_work(work_belt, b"jpg", time.time())
run.start("PRD-1002", "RCP-1201", expected=CODE)
run.reset()


def pack_work(cx):
    img = work_belt.copy()
    cv2.rectangle(img, (cx - 40, cs.WORK_H // 2 - 30), (cx + 40, cs.WORK_H // 2 + 30), 60, -1)
    cv2.putText(img, "27SEP26", (cx - 30, cs.WORK_H // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 230, 1, cv2.LINE_AA)
    return img


t = time.time()
for i in range(40):                     # a pack crossing slowly, well inside the frame
    svc._on_work(pack_work(60 + i * 4), b"jpg", t + i * 0.05)
check("first look fired once, extra looks held back while one is waiting",
      fired == [(1, 1)], "fired %s" % fired)
svc.reader.q.clear()                    # the reader "caught up"
for i in range(40, 60):
    svc._on_work(pack_work(60 + i * 4), b"jpg", t + i * 0.05)
check("reader idle again -> one more look, then held back again (a final look when the gate clears is allowed)",
      fired[:2] == [(1, 1), (1, 2)] and len(fired) <= 3, "fired %s" % fired)

# 4. a late look at an earlier pack never displaces the newer pack -------------
rd = make_reader()
rd.submit(1, 1, jpg, track, 1.0)
o1 = wait_done(rd, 1)
rd.submit(2, 1, jpg, track, 1.0)
o2 = wait_done(rd, 2)
seen_before = {k: set(v) for k, v in rd.seen.items() if isinstance(v, set)}
rd.submit(1, 2, jpg, track, 1.0)        # straggler for pack 1
wait_idle(rd)
st = rd.status()
check("late look leaves the newer pack's accumulated fields alone",
      rd.seen["n"] == 2 and {k: set(v) for k, v in rd.seen.items() if isinstance(v, set)} == seen_before,
      "seen n=%s" % rd.seen["n"])
check("late look at pack 1 after pack 2 published: panel still shows pack 2",
      st["ocr"]["n"] == 2, "shows pack %s" % st["ocr"]["n"])
check("log stays in pack order", [e["n"] for e in st["ocr_log"]] == [1, 2], "%s" % [e["n"] for e in st["ocr_log"]])

# 5. empty belt: nothing fires, valve shut, reader idle -------------------------
class Valve:
    def __init__(self):
        self.calls = []

    def want_full(self, flag):
        self.calls.append(bool(flag))


valve = Valve()
svc2 = cs.Service.__new__(cs.Service)
svc2.__dict__.update({k: v for k, v in svc.__dict__.items()})
svc2.reader = cs.Reader(run)
svc2.counter = cs.ProductCounter(svc.gate)
svc2.counter.on_count = run.bump
svc2.transit = None
svc2.cam = valve
svc2.counter.start_learning()
n0 = run.snapshot()["count"]
for i in range(cs.LEARN_FRAMES + 60):
    svc2._on_work(work_belt, b"jpg", time.time())
check("empty belt: no count, no read, valve kept shut",
      run.snapshot()["count"] == n0 and svc2.reader.backlog() == 0 and svc2.reader.status()["ocr"]["state"] == "idle"
      and valve.calls and not any(valve.calls), "count +%d, valve opened %d times" % (run.snapshot()["count"] - n0, sum(valve.calls)))

# 6. an undecodable frame -----------------------------------------------------
rd = make_reader()
rd.submit(7, 1, b"\xff\xd8 not a jpeg \xff\xd9", track, 1.0)
o = wait_done(rd, 7)
check("undecodable frame -> error result, reader thread alive",
      o.get("state") == "done" and o.get("n") == 7 and "undecodable" in (o.get("error") or "") and rd.is_alive(),
      "error %r" % o.get("error"))
rd.submit(8, 1, jpg, track, 1.0)
o = wait_done(rd, 8)
check("reader reads the next pack after the bad frame", o.get("n") == 8 and bool(o.get("text")), "text %r" % o.get("text"))

# 7. sensor-triggered inspection --------------------------------------------
class Sensor:
    def __init__(self):
        self.edge = False
        self.enabled = self.available = True

    def update(self):
        r = {"detected": self.edge, "rising": self.edge, "falling": False}
        self.edge = False
        return r

    def status(self):
        return {"enabled": True}


svc3 = cs.Service.__new__(cs.Service)
svc3.__dict__.update({k: v for k, v in svc.__dict__.items()})
svc3.counter = cs.ProductCounter(svc.gate)
svc3.counter.on_count = None            # sensor mode: the camera does not count
svc3.reader = cs.Reader(run)
svc3.reader.gpu = None
fired3 = []
svc3.reader.submit = lambda n, a, j, t, s, nv12=None: fired3.append((n, a))
svc3.proximity = Sensor()
svc3.sensor_trigger_enabled = True
svc3.sensor_pending = False
svc3.sensor_pending_at = 0.0
svc3.transit = None
svc3.cam = None
svc3.counter.start_learning()
for _ in range(cs.LEARN_FRAMES + 1):
    svc3._on_work(work_belt, b"jpg", time.time())
n0 = run.snapshot()["count"]
svc3.proximity.edge = True
t = time.time()
svc3._on_work(work_belt, b"jpg", t)                          # edge while the belt is still empty
for i in range(30):
    svc3._on_work(pack_work(60 + i * 6), b"jpg", t + 0.05 * (i + 1))
for i in range(10):
    svc3._on_work(work_belt, b"jpg", t + 0.05 * (31 + i))
check("sensor edge + camera view -> one count, one first look",
      run.snapshot()["count"] == n0 + 1 and fired3 and fired3[0] == (n0 + 1, 1) and len(set(fired3)) == len(fired3),
      "count +%d fired %s" % (run.snapshot()["count"] - n0, fired3))

# 8. cleanup ------------------------------------------------------------------
if ENGINES:
    e = gpu.TRTEngine(cs.HERE / "models" / "ppocr_rec.engine")
    had = bool(e.hostmem) or bool(e.devmem)
    e.close()
    e.close()
    check("TRTEngine.close() frees device and mapped host memory, twice is safe",
          had and not e.hostmem and not e.devmem and e.ctx is None)
    o = ppocr.PPOCR()
    o.close()
    check("PPOCR.close() releases every engine", not o.det.devmem and not o.rec.devmem and not o.det.hostmem)

for rd in readers:
    rd.close()
for f in (SCRATCH / "run_pipeline.json", cs.BELT_FILE):
    try:
        f.unlink()
    except OSError:
        pass
print("\n%d/%d checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
