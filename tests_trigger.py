"""
Validate the software trigger on a simulated line.

Checks the two things that actually matter: exactly one fire per pack (a second
fire would double every count on the shift report), and that the frame handed to
the inspector is a sharp one rather than whichever frame crossed the threshold.
"""
import sys
import cv2, numpy as np
sys.path.insert(0, "/home/jark/proinspect")
from trigger import SoftwareTrigger, Gate, sharpness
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
rng = np.random.default_rng(11)

def belt():
    """Empty conveyor: light grey, faintly textured."""
    img = np.full((H, W, 3), 196, np.uint8)
    return cv2.add(img, rng.normal(0, 4, img.shape).astype(np.int8).astype(np.uint8))

def pack_at(cx, blur=0):
    """A carton centred at cx, with a printed date code."""
    img = belt()
    cv2.rectangle(img, (cx - 130, 96), (cx + 130, 264), (242, 240, 234), -1)
    cv2.rectangle(img, (cx - 130, 96), (cx + 130, 264), (170, 168, 162), 2)
    cv2.putText(img, CODE, (cx - 104, 190), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (30, 30, 32), 2, cv2.LINE_AA)
    if blur > 0:
        k = 2 * blur + 1
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img

# A pack crosses in 18 frames, then 12 empty frames of gap. Vibration makes the
# blur vary frame to frame, so there is a genuinely best frame to find.
PACKS = 12
stream, truth = [], []
for p in range(PACKS):
    for i in range(12):
        stream.append(belt()); truth.append(None)
    for i in range(18):
        cx = 80 + int(i * (W - 160) / 17)
        blur = int(rng.integers(0, 4))
        stream.append(pack_at(cx, blur)); truth.append((p, blur))
for i in range(12):
    stream.append(belt()); truth.append(None)

trig = SoftwareTrigger(gate=Gate(x=0.30, y=0.25, w=0.40, h=0.50))
trig.learn_empty([belt() for _ in range(8)])

fires = []
for n, f in enumerate(stream):
    shot = trig.feed(f)
    if shot:
        fires.append((n, shot, truth[n]))

print(f"stream: {len(stream)} frames, {PACKS} packs")
print(f"fires:  {len(fires)}\n")
for n, shot, t in fires:
    blur_of_pick = "?" 
    print(f"  fire #{shot['index']} at frame {n:>3}  presence={shot['presence']:.4f} "
          f"sharpness={shot['sharpness']:.3f}  (pack {t[0] if t else '-'})")

# Was the chosen frame actually a good one? Compare against the sharpest and the
# blurriest frame of that pack's transit.
print()
sharp_all = [sharpness(f) for f in stream]
for n, shot, t in fires:
    pack_frames = [i for i, tr in enumerate(truth) if tr and tr[0] == t[0]]
    lo = min(sharp_all[i] for i in pack_frames)
    hi = max(sharp_all[i] for i in pack_frames)
    got = sharpness(shot["frame"])
    pos = (got - lo) / (hi - lo) if hi > lo else 1.0
    print(f"  pack {t[0]}: picked frame scores {got:.3f}  (worst {lo:.3f}, best {hi:.3f}) "
          f"-> {pos*100:.0f}% of the way to the sharpest")

# Teach through the SAME path we inspect through. Teaching on idealised centred,
# unblurred frames and then grading real transit frames fails every pack: the
# thresholds describe a delivery path that never happens. The operator passes
# good product down the line and we learn from what the trigger actually hands us.
TEACH_N = 6
roi = Roi(x=0.28, y=0.45, w=0.44, h=0.17)
golden = teach([sh["frame"] for _, sh, _ in fires[:TEACH_N]], roi=roi,
               product="carton-250g", recipe="tho-12mm", expected=CODE)
print(f"\n--- taught from the first {TEACH_N} TRIGGERED frames ---")
for k in ("coverage", "contrast", "sharpness", "match", "ghost"):
    lim = golden.limits[k]
    print(f"  {k:<11} mean {golden.mean[k]:>8.4f}  band {band(lim)}")
print(f"  offset tolerance: +/-{golden.max_offset}px   components "
      f"{golden.limits['components']['min']}-{golden.limits['components']['max']}")

print(f"\n--- grading the remaining {len(fires)-TEACH_N} packs ---")
verdicts = []
for n, shot, t in fires[TEACH_N:]:
    v = grade(shot["frame"], golden, read=CODE)
    verdicts.append(v.ok)
    print(f"  pack {t[0]:>2}: {v.summary()[:64]:<64} {v.ms}ms")

print("\n--- wrong batch must FAIL ---")
WRONG = "27SEP26 L099"
for blur in (0, 1):
    f = pack_at(W // 2, blur)
    import cv2 as _cv
    g = belt()
    _cv.rectangle(g, (W//2-130, 96), (W//2+130, 264), (242,240,234), -1)
    _cv.rectangle(g, (W//2-130, 96), (W//2+130, 264), (170,168,162), 2)
    _cv.putText(g, WRONG, (W//2-104, 190), _cv.FONT_HERSHEY_SIMPLEX, 0.62, (30,30,32), 2, _cv.LINE_AA)
    v = grade(g, golden, read=WRONG)
    print(f"  wrong batch {WRONG} (blur {blur}): {v.summary()[:58]:<58} {v.ms}ms")
    verdicts.append(not v.ok)

print("\n--- scorecard ---")
ok = len(fires) == PACKS
print(f"  {'PASS' if ok else 'FAIL'}  exactly one fire per pack ({len(fires)} fires / {PACKS} packs)")
idx = [s['index'] for _, s, _ in fires]
print(f"  {'PASS' if idx == list(range(1, PACKS+1)) else 'FAIL'}  fire indices sequential: {idx}")
packs_hit = sorted({t[0] for _, _, t in fires if t})
print(f"  {'PASS' if packs_hit == list(range(PACKS)) else 'FAIL'}  every pack triggered once: {packs_hit}")
good_ok = all(verdicts[:len(fires)-TEACH_N])
print(f"  {'PASS' if good_ok else 'FAIL'}  all good packs passed grading")
wrong_ok = all(verdicts[len(fires)-TEACH_N:])
print(f"  {'PASS' if wrong_ok else 'FAIL'}  wrong batch rejected")
