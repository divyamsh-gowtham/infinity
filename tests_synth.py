"""
Validate grading on the kind of image the machine will actually see: a printed
date code on a light substrate. The live camera is pointed at a room, whose
self-similarity and component count are nothing like a printed code, so it
cannot tell us whether these metrics discriminate real defects.
"""
import sys
import cv2, numpy as np
sys.path.insert(0, "/home/jark/proinspect")
from inspect_core import teach, grade, Roi

def band(lim):
    """Render a limit that may be one-sided."""
    lo, hi = lim.get("min"), lim.get("max")
    if lo is None:
        return f"     <= {hi:.4f}"
    if hi is None:
        return f"  >= {lo:.4f}       "
    return f"{lo:.4f} .. {hi:.4f}"


W, H = 640, 360
CODE = "27SEP26 L042"
rng = np.random.default_rng(7)

def pack(code=CODE, jitter=True, thickness=2, scale=1.5):
    """A date code on carton, with the variation a real line produces."""
    img = np.full((H, W, 3), 238, np.uint8)
    img = cv2.add(img, rng.normal(0, 3, img.shape).astype(np.int8).astype(np.uint8))
    dx, dy = (rng.integers(-3, 4), rng.integers(-2, 3)) if jitter else (0, 0)
    cv2.putText(img, code, (170 + int(dx), 195 + int(dy)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (28, 28, 30), thickness, cv2.LINE_AA)
    return img

roi = Roi(x=0.24, y=0.44, w=0.54, h=0.18)
golden = teach([pack() for _ in range(10)], roi=roi,
               product="carton-250g", recipe="tho-12mm", expected=CODE)

print(f"taught from {golden.samples} synthetic good packs")
print("  metric        taught mean   allowed band")
for k in ("coverage", "contrast", "sharpness", "match", "ghost"):
    lim = golden.limits[k]
    print(f"  {k:<13} {golden.mean[k]:>10.4f}   {band(lim)}")
cl = golden.limits["components"]
print(f"  {'components':<13} {golden.mean['components']:>10}   {cl['min']}-{cl['max']}")

print("\n--- grading ---")
def show(label, frame, read=CODE):
    v = grade(frame, golden, read=read)
    mark = "ok  " if v.ok else "MISS" if "should FAIL" in label else "    "
    print(f"  {label:<34} {v.summary()[:74]:<74} {v.ms:>6}ms")
    return v.ok

results = []
results.append(("good pack", show("good pack (should PASS)", pack()), True))

def seed(label, fn, read=CODE):
    f = pack()
    x0, y0, x1, y1 = roi.pixels(f.shape)
    f[y0:y1, x0:x1] = fn(f[y0:y1, x0:x1])
    return (label, show(label + " (should FAIL)", f, read), False)

results.append(seed("smeared / motion blur", lambda c: cv2.GaussianBlur(c, (15, 15), 0)))
results.append(seed("faded, low contrast",   lambda c: (c.astype(np.float32)*0.30+168).clip(0,255).astype(np.uint8)))
results.append(seed("no code printed",       lambda c: np.full_like(c, 238)))
results.append(seed("double print / ghost",  lambda c: cv2.addWeighted(c, 0.55, np.roll(c, 11, axis=1), 0.55, 0)))
results.append(("missing characters",
                show("missing characters (should FAIL)", pack(code="27SEP26")), False))
results.append(("wrong date",
                show("wrong date, perfect print (should FAIL)", pack(), read="26SEP26 L042"), False))
results.append(("offset code",
                show("code printed off-position (should FAIL)",
                     np.roll(pack(), 38, axis=1)), False))

print("\n--- scorecard ---")
bad = 0
for label, got, want in results:
    ok = (got == want)
    bad += 0 if ok else 1
    print(f"  {'PASS' if ok else 'WRONG'}  {label:<26} expected {'pass' if want else 'fail'}, got {'pass' if got else 'fail'}")
print(f"\n{len(results)-bad}/{len(results)} correct")
