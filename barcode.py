#!/usr/bin/env python3
"""
EAN-13 reader for the pack frame.

Uses OpenCV's built-in barcode detector (no extra packages). A read is only
accepted when it is exactly 13 digits and the check digit is right, so a
misread never reaches the panel as a code: it is either correct or absent.

    read_ean13(bgr_or_grey, expect="")
        ->  {"text": "5901234123457", "rotate": 0, "ms": 31}
            or {"text": "", ...} when nothing valid was found

On a real pouch the code is small, dark, tilted at any angle and partly under
glare, and the plain decoder reads none of that. So the reader works in two
steps, the way a person would:

  1. FIND the barcode (detector.detect, about 6 ms on the whole frame, any
     angle) and straighten it into an upright strip;
  2. READ the strip, trying a few contrast treatments and sizes, because which
     one the decoder accepts depends on the lighting. On a hard image a result
     is trusted only when two different treatments agree, or it equals the
     number the product is expected to carry (`expect`), or it came out of the
     first clean tries.
"""
import collections
import time

import cv2
import numpy as np

try:
    _DETECTOR = cv2.barcode.BarcodeDetector()
except Exception:                      # OpenCV build without the barcode module
    _DETECTOR = None

_TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
          270: cv2.ROTATE_90_COUNTERCLOCKWISE}
BUDGET_MS = 1200                       # most a hard pack may cost the reader
CLEAN_TRIES = 6                        # a lone read this early is a clean read
STRIP_SCALES = (1.0, 2.0)              # straightened strip sizes tried, in this order (1x first: a 2x
                                       # upscale of a glare-hit code fails all its decodes before 1x gets a go)


def available():
    return _DETECTOR is not None


def check_digit_ok(code):
    """EAN-13 check digit: weights 1,3,1,3... over the first 12 digits."""
    if len(code) != 13 or not code.isdigit():
        return False
    s = sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(code[:12]))
    return (10 - s % 10) % 10 == int(code[12])


def _decode(img):
    """Every EAN-13 the decoder can read in this image, check digit verified."""
    try:
        ok, infos, types, _pts = _DETECTOR.detectAndDecodeWithType(img)
    except Exception:
        return []
    if not ok:
        return []
    return [str(t) for t, k in zip(infos, types)
            if "EAN_13" in str(k).upper().replace("-", "_") and check_digit_ok(str(t))]


def _stretch(x):
    lo, hi = np.percentile(x, (2, 98))
    return np.clip((x.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


_CLAHE_2 = cv2.createCLAHE(2.0, (2, 2))
_CLAHE_4 = cv2.createCLAHE(4.0, (8, 8))
_CLAHE_3 = cv2.createCLAHE(3.0, (4, 4))

# (treatment, scale) in the order they are tried: the cheap clean reads first,
# then the treatments that rescued dark, glare-streaked, blurred prints.
_PLAN = [
    (lambda x: x, 1.0), (_CLAHE_2.apply, 1.0), (_CLAHE_4.apply, 0.7), (_stretch, 1.0),
    (lambda x: x, 0.7), (_CLAHE_2.apply, 0.7), (_CLAHE_3.apply, 0.5), (_CLAHE_4.apply, 1.0),
    (_CLAHE_2.apply, 0.5), (_CLAHE_3.apply, 1.0), (cv2.equalizeHist, 0.7), (_stretch, 0.6),
    (_CLAHE_2.apply, 1.25), (_CLAHE_4.apply, 0.5),
]



def _straighten(g, quad, scale, grow=(1.0, 1.0)):
    """
    The detected quadrilateral as an upright strip, reading direction
    horizontal. `grow` widens it along and across the reading axis: the
    detector's box can hug only part of the bars (it did on a clean test code)
    yet is exact on a real pouch, so both the exact and a widened strip are tried.
    """
    q = np.asarray(quad, np.float32)
    e0 = float(np.linalg.norm(q[1] - q[0]))
    e1 = float(np.linalg.norm(q[2] - q[1]))
    if e1 > e0:
        q = np.roll(q, -1, axis=0)
        e0, e1 = e1, e0
    c = q.mean(axis=0)
    u = (q[1] - q[0] + q[2] - q[3]) / 2
    u /= max(np.linalg.norm(u), 1e-6)
    v = np.array([-u[1], u[0]], np.float32)
    if np.dot(v, (q[3] - q[0] + q[2] - q[1]) / 2) < 0:
        v = -v
    hl, hs = e0 * 0.5 * grow[0], e1 * 0.5 * grow[1]   # half length / half height of the new box
    box = np.array([c - hl * u - hs * v, c + hl * u - hs * v,
                    c + hl * u + hs * v, c - hl * u + hs * v], np.float32)
    w, h = max(int(2 * hl * scale), 16), max(int(2 * hs * scale), 16)
    m = cv2.getPerspectiveTransform(box, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    return cv2.warpPerspective(g, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _prepared(strip, treat, scale):
    x = treat(strip)
    if scale != 1.0:
        x = cv2.resize(x, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(x, 20, 20, 50, 50, cv2.BORDER_REPLICATE)


def _read_strip(strip, expect, deadline, votes, tries):
    """Run the plan on one straightened strip. True once a result is settled."""
    for treat, scale in _PLAN:
        if time.time() > deadline:
            return False
        x = _prepared(strip, treat, scale)
        for flip in (False, True):
            tries[0] += 1
            for code in _decode(cv2.rotate(x, cv2.ROTATE_180) if flip else x):
                votes[code] += 1
                if code == expect or votes[code] >= 2:
                    return True
                if tries[0] <= CLEAN_TRIES:
                    return True
    return False


def read_ean13(img, expect="", budget_ms=BUDGET_MS):
    """
    Look for an EAN-13 in `img` (the pack, as a BGR or grey array). `expect` is
    the number the product should carry, if known: a single read equal to it
    is accepted, since a wrong read matching it is not a realistic accident.
    """
    t0 = time.time()
    out = {"text": "", "rotate": 0, "ms": 0}
    if _DETECTOR is None or img is None or img.size == 0:
        return out
    deadline = t0 + budget_ms / 1000.0
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    votes = collections.Counter()
    tries = [0]

    # 1. find, 2. straighten, 3. read
    quads = []
    for src in (cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX), g):
        try:
            ok, pts = _DETECTOR.detect(src)
        except Exception:
            ok, pts = False, None
        if ok and pts is not None and len(pts):
            quads = list(pts)[:3]
            break
    norm = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    for quad in quads:
        done = False
        for grow in ((1.0, 1.0), (1.8, 1.3)):
            for scale in STRIP_SCALES:
                if _read_strip(_straighten(norm, quad, scale, grow), expect, deadline, votes, tries):
                    done = True
                    break
            if done:
                break
        if votes and (votes.most_common(1)[0][1] >= 2 or votes.most_common(1)[0][0] == expect):
            break

    # Nothing located (or nothing readable in it): the plain whole-image read,
    # upright and a quarter-turn, for a clean code the detector would find anyway.
    plain = False
    if not votes:
        plain = True
        for scale in (1.0, 0.5, 1.5):
            gs = g if scale == 1.0 else cv2.resize(
                g, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            for rot in (0, 90):
                for code in _decode(cv2.rotate(gs, _TURNS[rot]) if rot else gs):
                    votes[code] += 1
                if votes:
                    break
            if votes:
                break

    if votes:
        code, n = votes.most_common(1)[0]
        # a lone read is trusted when it equals the expected number, was one
        # of the first clean tries, or came from the plain whole-image read; otherwise it needs a second read to agree
        if n >= 2 or code == expect or tries[0] <= CLEAN_TRIES or plain:
            out["text"] = code
    out["ms"] = int((time.time() - t0) * 1000)
    return out
