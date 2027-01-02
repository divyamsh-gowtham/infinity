"""
Checks for the industrial-camera (Aravis) capture path that need no camera.

  1. the grey work image taken straight from the Bayer mosaic agrees with the
     one the JPEG path produces (so thresholds tuned on that path still hold);
  2. LazyJpeg encodes only when called, once, to a decodable full-size JPEG;
  3. the counter keeps its timing in seconds when the frame rate is scaled;
  4. at 60 fps a pack is still counted once, on arrival, within the same time.

Run:  python3 tests_aravis.py
"""
import os
import sys
import cv2
import numpy as np

os.environ["PROINSPECT_CAM"] = "2448x2048"      # the Hikrobot size, before the import
sys.path.insert(0, "/home/jark/proinspect")
import counter_service as cs  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    print("  %s  %s%s" % ("PASS" if ok else "FAIL", name, ("  (%s)" % detail) if detail else ""))
    if not ok:
        fails += 1


H, W = 2048, 2448
rng = np.random.default_rng(5)
# a smooth scene with a bright block, rendered as an RGGB mosaic
yy, xx = np.mgrid[0:H, 0:W]
scene = (120 + 40 * np.sin(xx / 300.0) + 30 * np.cos(yy / 200.0)).astype(np.float32)
scene[600:1400, 900:1700] += 70
rgb = np.clip(np.dstack([scene, scene * 0.95, scene * 0.9]), 0, 255).astype(np.uint8)
mosaic = np.empty((H, W), np.uint8)
mosaic[0::2, 0::2] = rgb[0::2, 0::2, 0]      # R
mosaic[0::2, 1::2] = rgb[0::2, 1::2, 1]      # G
mosaic[1::2, 0::2] = rgb[1::2, 0::2, 1]      # G
mosaic[1::2, 1::2] = rgb[1::2, 1::2, 2]      # B

# 1. work image from the mosaic vs from the JPEG path
bgr = cs._debayer(mosaic, "BayerRG8")
ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, cs.RAW_QUALITY])
via_jpeg = cs.ProductCounter.work_from_jpeg(enc.tobytes())
via_mosaic = cs.work_from_mosaic(mosaic)
check("work image has the service's work size", via_mosaic.shape == (cs.WORK_H, cs.WORK_W) == via_jpeg.shape,
      str(via_mosaic.shape))
diff = np.abs(via_mosaic.astype(np.int16) - via_jpeg.astype(np.int16))
check("mosaic work image within 6 grey levels of the JPEG one", diff.mean() < 6 and np.percentile(diff, 99) < 20,
      "mean %.2f p99 %.0f" % (diff.mean(), np.percentile(diff, 99)))

# 2. LazyJpeg
lazy = cs.LazyJpeg(mosaic.copy(), "BayerRG8")
check("nothing encoded until asked", lazy._jpg is None)
a = lazy()
b = lazy()
img = cv2.imdecode(np.frombuffer(a, np.uint8), cv2.IMREAD_COLOR)
check("lazy JPEG decodes at full size", img is not None and img.shape[:2] == (H, W))
check("encoded once, same bytes returned", a is b)
check("mosaic released after encoding", lazy._mosaic is None)

# 3. counter timing in seconds
c30 = cs.ProductCounter({"x": .3, "y": .25, "w": .4, "h": .5})
c60 = cs.ProductCounter({"x": .3, "y": .25, "w": .4, "h": .5})
c60.scale_frame_rate(60 / 30.0)
check("60 fps: settle/clear doubled, learn doubled",
      (c60.settle, c60.clear, c60.learn_frames) == (2 * c30.settle, 2 * c30.clear, 2 * cs.LEARN_FRAMES),
      "%d %d %d" % (c60.settle, c60.clear, c60.learn_frames))
check("60 fps: reference adapts at half the per-frame rate", abs(c60.adapt - c30.adapt / 2) < 1e-9)
c60.scale_frame_rate(1.0)
check("scaling back to 30 fps restores the defaults",
      (c60.settle, c60.clear, c60.learn_frames) == (c30.settle, c30.clear, cs.LEARN_FRAMES))

# 4. one count on arrival at 60 fps, with a pack that moves across the gate
w, h = 320, 180
GATE = {"x": 0.30, "y": 0.25, "w": 0.40, "h": 0.50}


def belt():
    return np.clip(196 + rng.normal(0, 3, (h, w)), 0, 255).astype(np.uint8)


def pack_frame(x0):
    f = belt()
    x1 = min(w, x0 + 70)
    if x0 < w and x1 > 0:
        f[50:130, max(0, x0):x1] = 60
    return f


c = cs.ProductCounter(GATE)
c.scale_frame_rate(2.0)
c.start_learning()
for _ in range(c.learn_frames):
    c.feed(belt(), 0.0)
counts, arrive = 0, None
t = 0.0
for i in range(0, 700):                      # 60 fps, pack crosses at 8 px/frame (~480 px/s)
    f = pack_frame(-80 + i * 3)
    if c.feed(f, t):
        counts += 1
        arrive = i
    t += 1 / 60.0
gate_enters = int((0.30 * w + 80 - 70 * 0.5) / 3)     # roughly when the pack overlaps the gate
check("one pack at 60 fps is counted once", counts == 1, "counts %d" % counts)
check("counted on arrival (while the pack is still entering the gate)",
      arrive is not None and arrive < (0.30 * w + 80 + 35) / 3 + 10, "frame %s" % arrive)

# 5. flicker cancellation: a 100 Hz light (50 Hz mains) sampled at 60 and 30 fps
def exposure_levels(fps, n, exp_ms=6.0, base=150.0, depth=0.45, f=100.0, ramp=None):
    """Mean brightness of n consecutive frames: the light integrated over the exposure."""
    out = []
    for k in range(n):
        t0 = k / fps
        ts = np.linspace(t0, t0 + exp_ms / 1000.0, 60)
        lvl = base * np.mean(1 + depth * np.cos(2 * np.pi * f * ts))
        if ramp:
            lvl *= ramp(k)
        out.append(lvl)
    return np.array(out)


for fps in (60.0, 30.0):
    raw = exposure_levels(fps, 300)
    d = cs.Deflicker()
    fixed = np.array([lv / d.gain(lv, k / fps) for k, lv in enumerate(raw)])
    check("%d fps: flicker %.0f%% -> %.1f%% (std of brightness)" % (fps, 100 * raw.std() / raw.mean(),
          100 * fixed[3:].std() / fixed[3:].mean()),
          raw.std() / raw.mean() > 0.10 and fixed[3:].std() / fixed[3:].mean() < 0.02)

# no flicker (60 Hz mains at 60 fps): untouched
flat = exposure_levels(60.0, 200, f=120.0)
d = cs.Deflicker()
g = np.array([d.gain(lv, k / 60.0) for k, lv in enumerate(flat)])
check("no flicker: gain stays 1", np.abs(g - 1).max() < 0.01, "max |g-1| %.4f" % np.abs(g - 1).max())

# a pack entering (brightness falls 25% over 12 frames) must still show through
ramp = lambda k: 1.0 if k < 100 else max(0.75, 1.0 - (k - 100) * 0.25 / 12)
raw = exposure_levels(60.0, 160, ramp=ramp)
d = cs.Deflicker()
fixed = np.array([lv / d.gain(lv, k / 60.0) for k, lv in enumerate(raw)])
before, after = fixed[90:99].mean(), fixed[130:150].mean()
check("pack entering: the 25%% drop survives (%.1f%% seen)" % (100 * (1 - after / before)),
      0.20 < 1 - after / before < 0.30)

# dropped frames reset the window instead of mis-correcting
d = cs.Deflicker()
for k in range(6):
    d.gain(100.0 + 10 * k, k / 60.0)
check("a gap in the stream resets the window", d.gain(150.0, 1.0) == 1.0)

# the corrected work image is steady in the counter too
base_img = np.full((cs.WORK_H, cs.WORK_W), 150, np.uint8)
levels = exposure_levels(60.0, 120)
d = cs.Deflicker()
means = []
for k, lv in enumerate(levels):
    frame = np.clip(base_img.astype(np.float32) * lv / 150.0, 0, 255).astype(np.uint8)
    sc = 1.0 / d.gain(float(cv2.mean(frame)[0]), k / 60.0)
    means.append(cv2.convertScaleAbs(frame, alpha=sc).mean())
check("work image brightness steady after correction", np.std(means[3:]) < 2.0,
      "std %.2f grey levels (raw %.1f)" % (np.std(means[3:]), levels.std()))

# 6. short exposures: the light is nearly dark between pulses, the swing is far deeper
for exp_ms in (2.0, 1.2):
    raw = exposure_levels(60.0, 300, exp_ms=exp_ms, depth=0.85, base=60.0 * 6.0 / exp_ms)
    d = cs.Deflicker()
    fixed = np.array([lv / d.gain(lv, k / 60.0) for k, lv in enumerate(raw)])
    check("%.1f ms exposure: flicker %.0f%% -> %.1f%%" % (exp_ms, 100 * raw.std() / raw.mean(),
          100 * fixed[3:].std() / fixed[3:].mean()),
          raw.std() / raw.mean() > 0.2 and fixed[3:].std() / fixed[3:].mean() < 0.03)

# 7. gain and exposure reach the GenICam camera; gain never reaches a UVC camera
class _Auto:
    OFF, CONTINUOUS = "off", "cont"


class _FakeAravis:
    Auto = _Auto


class _FakeCam:
    def __init__(self):
        self.calls = []

    def set_exposure_time_auto(self, v): self.calls.append(("exp_auto", v))
    def set_exposure_time(self, us): self.calls.append(("exp", us))
    def get_gain_bounds(self): return (0.0, 23.0)
    def set_gain_auto(self, v): self.calls.append(("gain_auto", v))
    def set_gain(self, db): self.calls.append(("gain", db))


real_aravis = cs.Aravis
cs.Aravis = _FakeAravis
try:
    cam = cs.AravisCamera({"node": "aravis:x", "id": "x", "name": "x"}, lambda *a: None,
                          {"auto_exposure": 1, "exposure_time_absolute": 15, "gain_db": 9})
    cam._cam = _FakeCam()
    cam.apply_controls()
    calls = dict((k, v) for k, v in cam._cam.calls)
    check("exposure 15 -> 1500 us", calls.get("exp") == 1500.0, str(calls.get("exp")))
    check("gain 9 dB applied with auto gain off", calls.get("gain") == 9.0 and calls.get("gain_auto") == "off")
    cam.apply_controls({"gain_db": 99})
    check("gain is clamped to the camera's range", cam._cam.calls[-1] == ("gain", 23.0), str(cam._cam.calls[-1]))
finally:
    cs.Aravis = real_aravis
check("gain_db is allowed and kept off the V4L2 command line",
      "gain_db" in cs.CONTROL_ALLOWLIST and "gain_db" in cs.GENICAM_ONLY)

# 8. room-light adaptation
class _FakeDev:
    """A camera's settings; `refuse` are the ones it does not have."""
    def __init__(self, *refuse):
        self.f, self.refuse = {}, refuse

    def _set(self, k, v):
        if k in self.refuse:
            raise RuntimeError("no " + k)
        self.f[k] = v
    set_string_feature_value = set_integer_feature_value = set_boolean_feature_value = _set

    def get_boolean_feature_value(self, k): return self.f[k]


_d = _FakeDev()
check("light flash: Line 1 follows the exposure, with a lead",
      cs.setup_strobe(_d, 1500.0) == "" and _d.f["LineSelector"] == "Line1" and _d.f["LineSource"] == "ExposureStartActive"
      and _d.f["StrobeEnable"] is True and (_d.f["StrobeLinePreDelay"], _d.f["StrobeLineDuration"]) == (500, 3000))
check("light flash: a fixed line mode is fine, a camera without the feature is reported and not fatal",
      cs.setup_strobe(_FakeDev("LineMode"), 1500.0) == "" and "no StrobeEnable" in cs.setup_strobe(_FakeDev("StrobeEnable"), 1500.0))
check("light flash: a flash shorter than the exposure is reported", "too short" in cs.setup_strobe(_FakeDev(), 9000.0))
check("light flash is off by default", cs.STROBE is False)


class _AeCam:
    """A camera whose picture level is light x exposure x gain, like the real one."""
    def __init__(self, exp_us=1500.0, gain_db=6.0):
        self.exp, self.gain, self.log = exp_us, gain_db, []
    def get_exposure_time(self): return self.exp
    def get_gain(self): return self.gain
    def get_gain_bounds(self): return (0.0, 23.0)
    def set_exposure_time(self, us): self.exp = us; self.log.append("exp")
    def set_gain_auto(self, v): pass
    def set_gain(self, db): self.gain = db; self.log.append("gain")
    def level(self, light):
        return min(255.0, light * self.exp * 10 ** (self.gain / 20.0))


K = 70.0 / (1500.0 * 10 ** (6.0 / 20.0))       # the room as it is now: belt at 70 with 1.5 ms and 6 dB
cs.Aravis = _FakeAravis
try:
    def run_ae(light, frames=900, hold=False, controls=None):
        c = {"auto_exposure": 1, "exposure_time_absolute": 15, "gain_db": 6, "ae_target": 70}
        c.update(controls or {})
        cam_obj = cs.AravisCamera({"node": "aravis:x", "id": "x", "name": "x"}, lambda *a: None, c)
        cam_obj.ae_hold = hold
        fake = _AeCam()
        for _ in range(frames):
            cam_obj._ae_step(fake, fake.level(light))
        return cam_obj, fake

    cam_obj, fake = run_ae(K)
    check("room unchanged: camera left alone", fake.log == [], str(fake.log[:3]))
    cam_obj, fake = run_ae(K * 0.5)
    check("room half as bright: gain up ~6 dB, exposure kept (sharp)",
          abs(fake.level(K * 0.5) - 70) < 7 and fake.exp == 1500.0 and 10.5 < fake.gain < 13.5,
          "level %.0f exp %.0f gain %.1f" % (fake.level(K * 0.5), fake.exp, fake.gain))
    cam_obj, fake = run_ae(K * 4)
    check("room 4x brighter: gain to 0, exposure shortened, belt back on target",
          abs(fake.level(K * 4) - 70) < 7 and fake.gain < 0.5 and fake.exp < 1500.0,
          "level %.0f exp %.0f gain %.1f" % (fake.level(K * 4), fake.exp, fake.gain))
    cam_obj, fake = run_ae(K / 20)
    check("room far too dark: stops at max gain and says so",
          fake.gain <= 18.05 and "too dark" in cam_obj.ae["limit"] and fake.exp == 1500.0,
          "gain %.1f %r" % (fake.gain, cam_obj.ae["limit"]))
    cam_obj, fake = run_ae(K * 0.5, hold=True)
    check("pack in view (hold): camera not touched", fake.log == [])
    cam_obj, fake = run_ae(K * 0.5, controls={"light_adapt": 0})
    check("light_adapt=0: camera not touched", fake.log == [])
    cam_obj, fake = run_ae(K * 0.5, controls={"auto_exposure": 3})
    check("camera in its own auto-exposure mode: not touched", fake.log == [])
    cam_obj, fake = run_ae(K * 0.93)
    check("within 8% of target: no hunting", fake.log == [], str(fake.log[:3]))
    cam_obj, fake = run_ae(K * 0.5, controls={"exposure_time_absolute": 8})
    check("the chosen exposure is the cap (0.8 ms): gain does the work", fake.exp <= 800.0 and fake.gain > 6.0,
          "exp %.0f gain %.1f" % (fake.exp, fake.gain))
finally:
    cs.Aravis = real_aravis
check("AE settings are allowed and kept off the V4L2 command line",
      all(k in cs.CONTROL_ALLOWLIST and k in cs.GENICAM_ONLY for k in ("light_adapt", "ae_target", "ae_gain_max_db")))

print("\n%s" % ("all passed" if not fails else "%d FAILED" % fails))
sys.exit(1 if fails else 0)
