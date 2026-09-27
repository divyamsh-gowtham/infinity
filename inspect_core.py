#!/usr/bin/env python3
"""
ProInspect inspection core: Teach Mode and OCV grading.

Named inspect_core rather than inspect because `inspect` is a Python standard
library module and shadowing it breaks pdb, dataclasses and traceback printing
in ways that are miserable to debug.

The verdict is decided by OCV, not by OCR. OCR reads an unknown string and you
have to trust it; OCV compares against a golden sample that the operator taught
on this machine, under this lighting, with this lens. That is a much easier
problem, it runs in single-digit milliseconds, and - the part that matters on a
factory floor - when it rejects a pack you can show exactly which number failed
and by how much. OCR still runs, but only to display what was read and to
handle products nobody taught.

Thresholds are derived from the spread actually observed while teaching, never
guessed. A metric whose taught spread is tiny still gets a floor on its
tolerance: teaching from ten near-identical frames gives a standard deviation
near zero, and a threshold built straight from that would fail every real pack.

    golden = teach(frames, roi)          # list of grayscale frames
    result = grade(frame, golden)        # -> Verdict
"""

import base64
import json
import pathlib
import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

RECIPES = pathlib.Path(__file__).resolve().parent / "recipes"

# How many standard deviations of the taught spread to allow before failing.
# 4 sigma is deliberately generous: a false reject on a good pack costs more
# operator trust than a missed marginal defect costs in scrap.
SIGMA = 4.0

# Floors on tolerance, as a fraction of the taught mean. Without these a very
# consistent golden set produces thresholds tighter than real-world variation.
MIN_REL_TOL = {
    "coverage":  0.35,
    "contrast":  0.25,
    "sharpness": 0.45,   # sharpness varies most with focus and vibration
}

# match and ghost are already normalised correlations on 0..1, so a tolerance
# expressed as a FRACTION of the mean is the wrong model - at a taught mean of
# 0.9998 a 10% relative band allowed match to fall to 0.90, which let a clear
# double print through. They get absolute tolerances instead.
MIN_ABS_TOL = {
    "match": 0.03,       # a good print sits above 0.97; 0.95 is already wrong
    "ghost": 0.08,
}

# Which DIRECTION of each metric is actually a defect. Getting this wrong is not
# a tuning error, it rejects good product outright: a symmetric band on `match`
# produced limits of 0.574..0.986, so a perfect correlation of 0.99 was rejected
# for being too good, and every single good pack failed.
#
#   lower - only a fall below the taught level is a defect
#   upper - only a rise above it is a defect
#   both  - either direction is
DIRECTION = {
    "coverage":  "both",    # too little ink = missing print; too much = smear
    "contrast":  "lower",   # faded ink. Crisper contrast is not a defect.
    "sharpness": "lower",   # blur. A better-focused frame is not a defect.
    "match":     "lower",   # a closer match to the golden is not a defect.
    "ghost":     "upper",   # a double print lays down MORE structure, never less.
}

# Evidence that the window holds something readable at all. From the real
# failure: a window of empty bench scored 0.00% edges with a Laplacian variance
# of 2.4, taught without complaint, and then rejected eight identical products.
MIN_EDGE_PCT = 0.15
MIN_TEMPLATE_STD = 8.0

# Samples this dissimilar are not the same product presented the same way -
# measured 0.78 on a set that was actually motion-blurred smears of different
# parts of the pack. Teaching from them yields a golden nothing can match.
MIN_TEACH_MATCH = 0.60

MIN_SAMPLES = 5


class TeachError(RuntimeError):
    """
    Teaching refused, with a reason the operator can act on.

    Raised rather than returning a poor golden: a silently-accepted bad
    reference is worse than no reference, because the machine then rejects good
    product and the operator has no way to see why.
    """

    def __init__(self, message, advice="", detail=None):
        super().__init__(message)
        self.message = message
        self.advice = advice
        self.detail = detail or {}


@dataclass
class Roi:
    """
    Region of interest, normalised 0..1.

    Stored normalised so a recipe taught at one resolution still applies after
    the camera or the served size changes - which it has, more than once.
    """
    x: float = 0.30
    y: float = 0.38
    w: float = 0.40
    h: float = 0.24

    def pixels(self, shape):
        h, w = shape[:2]
        x0 = max(0, int(self.x * w)); y0 = max(0, int(self.y * h))
        x1 = min(w, int((self.x + self.w) * w)); y1 = min(h, int((self.y + self.h) * h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError(f"ROI degenerate at {w}x{h}: {x0},{y0}..{x1},{y1}")
        return x0, y0, x1, y1

    def crop(self, frame):
        x0, y0, x1, y1 = self.pixels(frame.shape)
        return frame[y0:y1, x0:x1]


def _trim(img, margin):
    """The centred window of `img`, inset by `margin` on each side."""
    h, w = img.shape[:2]
    my, mx = int(h * margin), int(w * margin)
    if h - 2 * my < 8 or w - 2 * mx < 8:
        return img
    return img[my:h - my, mx:w - mx]


def _locate(search, template):
    """
    Find `template` inside `search` and return the aligned window plus offset.

    Locate, then measure. Cropping a fixed rectangle and measuring whatever
    lands in it only works when the product is always in the same place; with a
    software trigger it never is.
    """
    th, tw = template.shape[:2]
    sh, sw = search.shape[:2]
    if th > sh or tw > sw:
        return search, 0.0, 0, 0, (0, 0, sw, sh)
    res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    x, y = loc
    win = search[y:y + th, x:x + tw]
    # Offset from where the code sat when taught, which is the centre. `at` is
    # the position within the search region, which the caller turns into frame
    # coordinates so the panel can draw a box on the code it actually read.
    return win, float(peak), int(x - (sw - tw) // 2), int(y - (sh - th) // 2), (x, y, tw, th)


def to_gray(frame):
    """Accept colour or mono. OCR and grading never need colour."""
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def metrics(gray_roi, template=None):
    """
    The measurable properties of a printed code, one per defect class.

    Each number here exists because a specific physical defect moves it:
      coverage   - no code printed at all, or half a code
      contrast   - faded ink, drying out, low-contrast substrate
      sharpness  - smeared or dragged print, or the lens drifting out of focus
      components - broken or missing characters (a snapped stroke splits one)
      match      - wrong code entirely, or gross print failure
      ghost      - double print, dragged or repeated impression
      offset     - the code printed in the wrong place
    """
    roi = gray_roi.astype(np.float32)

    # Otsu picks the ink/substrate split per frame, so a lighting change moves
    # the threshold with it rather than being read as missing ink.
    blur = cv2.GaussianBlur(gray_roi, (3, 3), 0)
    thr, binimg = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    coverage = float(np.count_nonzero(binimg)) / binimg.size

    # Michelson contrast on percentiles, not min/max: a single hot pixel or one
    # dead pixel would otherwise define the whole measurement.
    p5, p95 = np.percentile(roi, [5, 95])
    contrast = float((p95 - p5) / (p95 + p5)) if (p95 + p5) > 1e-6 else 0.0

    # Variance of the Laplacian, normalised by local contrast so it measures
    # blur rather than just how dark the crop is.
    lap = cv2.Laplacian(gray_roi, cv2.CV_64F)
    denom = max(float(roi.std()), 1.0)
    sharpness = float(lap.var() / (denom * denom))

    # Characters, roughly. Specks below a floor are sensor noise, not strokes.
    n, _, stats, _ = cv2.connectedComponentsWithStats(binimg, connectivity=8)
    floor = max(6, int(0.0004 * binimg.size))
    components = int(sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= floor))

    # Secondary self-similarity peak. A double print, or an impression dragged
    # a few pixels, repeats the same structure nearby; clean print decorrelates
    # as soon as you shift it. Normalised correlation caught none of this on its
    # own - a 0.6/0.6 ghost blend still correlated at 0.95 with the golden.
    h, w = gray_roi.shape
    ph, pw = max(8, h // 3), max(8, w // 3)
    cy, cx = (h - ph) // 2, (w - pw) // 2
    resp = cv2.matchTemplate(gray_roi, gray_roi[cy:cy + ph, cx:cx + pw],
                             cv2.TM_CCOEFF_NORMED)
    guard = max(4, min(ph, pw) // 4)
    resp[max(0, cy - guard):cy + guard + 1, max(0, cx - guard):cx + guard + 1] = -1.0
    ghost = float(resp.max()) if resp.size else 0.0

    # Edge density: the honest test for "is there print here". Noise and blur
    # both score near zero; characters do not.
    edges = cv2.Canny(gray_roi, 50, 150)
    edge_pct = 100.0 * float((edges > 0).sum()) / edges.size

    return {"coverage": coverage, "contrast": contrast,
            "sharpness": sharpness, "components": components,
            "ghost": ghost, "edge_pct": edge_pct,
            "match": 1.0, "offset_x": 0, "offset_y": 0}


def _align(crops):
    """
    Register crops against the first before averaging them.

    The median of unaligned crops is a smeared template. With only a few pixels
    of positional jitter the taught match spread grows so wide the band stops
    meaning anything - measured 0.633 +/- 0.18, giving a band of -0.09..1.36,
    which no frame could ever fail. Aligning first keeps the template sharp.

    This does not weaken the offset check: matchTemplate reports the correlation
    at the BEST position, so match stays position-invariant by construction and
    displacement is reported separately by the offset metric.
    """
    ref = crops[0]
    h, w = ref.shape
    my, mx = max(4, h // 8), max(4, w // 8)
    patch = ref[my:h - my, mx:w - mx]
    out = [ref]
    for c in crops[1:]:
        _, _, _, loc = cv2.minMaxLoc(cv2.matchTemplate(c, patch, cv2.TM_CCOEFF_NORMED))
        dx, dy = loc[0] - mx, loc[1] - my
        shift = np.float32([[1, 0, -dx], [0, 1, -dy]])
        out.append(cv2.warpAffine(c, shift, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE))
    return out


@dataclass
class Golden:
    """What Teach Mode learned about one product on one recipe."""
    product: str = ""
    recipe: str = ""
    expected: str = ""                    # the code that SHOULD be printed
    roi: Roi = field(default_factory=Roi)
    samples: int = 0
    taught_at: float = 0.0
    mean: dict = field(default_factory=dict)
    spread: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    template: str = ""                    # base64 PNG, see below
    max_offset: int = 12
    # The template is trimmed inward from the ROI by this fraction on each side,
    # so at grade time there is room to SEARCH the ROI for it. Without that room
    # a pack arriving a few millimetres along the belt puts its code outside the
    # crop and every grade fails on template match - measured, on a simulated
    # line: match fell to 0.355 against a 0.970 limit on every good pack.
    search_margin: float = 0.25
    # How the code sits under the camera. A pouch laid flat presents its code
    # sideways, and OCR needs it upright. A property of presentation, so it
    # belongs in the recipe rather than in the reader.
    rotate: int = 0
    # What OCR read from the golden samples, and how much they agreed. Learned
    # rather than typed: a kiosk has no keyboard, and a code transcribed by hand
    # is a code that can be transcribed wrong.
    ocr_conf: float = 0.0
    ocr_agreement: float = 0.0
    # Batch-match thresholds, per recipe. The catalogue carries min_ocv_score
    # for each recipe; hardcoding these in the reader ignored it.
    ocr_min_ratio: float = 0.85
    ocr_min_token: float = 0.88

    def template_array(self):
        """
        Decode the stored template.

        Held as a base64 PNG rather than nested JSON lists: a 202x512 template
        written as lists came to 781 KB per recipe and had to be re-parsed
        element by element on load. As PNG it is a few KB. On an appliance whose
        only storage is a microSD card, with one recipe per product per line,
        that difference decides whether recipes fit.
        """
        if not self.template:
            return None
        buf = np.frombuffer(base64.b64decode(self.template), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def teach(frames, roi=None, product="", recipe="", expected="", max_offset=None,
          search_margin=0.25, rotate=0, read_expected=True, ocr_min_ratio=None,
          ocr_min_token=None):
    """
    Build a golden reference from several frames of a known-good product.

    Several, not one: a single frame cannot tell you how much a good pack
    naturally varies, and without that every threshold is a guess. The operator
    is expected to run a handful of real good packs through.
    """
    roi = roi or Roi()
    grays = [to_gray(f) for f in frames]

    if len(grays) < MIN_SAMPLES:
        raise ValueError(f"teach needs at least {MIN_SAMPLES} frames, got {len(grays)}")

    crops = [roi.crop(g) for g in grays]
    # The median crop is the template: it rejects a frame caught mid-reconnect
    # or with a transient glare blob, which a mean would blend in instead.
    shape = crops[0].shape
    if any(c.shape != shape for c in crops):
        raise ValueError("frames differ in size - teach on one camera at one resolution")
    # Alignment is used ONLY to build a clean template. Measuring on the aligned
    # crops as well destroyed the very thing max_offset is meant to capture -
    # the positional spread - so it came out at the floor of 8px regardless of
    # how much the product actually moved, and good product failed on offset.
    aligned = _align(crops)
    full = np.median(np.stack(aligned), axis=0).astype(np.uint8)
    template = _trim(full, search_margin)

    if float(template.std()) < MIN_TEMPLATE_STD:
        raise TeachError(
            "Nothing to learn in the inspection window",
            "The window is almost featureless. Move it onto the printed code, "
            "check focus, and add light.",
            {"template_std": round(float(template.std()), 2)})

    tm = metrics(template)
    if tm["edge_pct"] < MIN_EDGE_PCT:
        raise TeachError(
            "No printed detail in the inspection window",
            "Edge density is near zero - this is blank surface or motion blur, "
            "not print. Hold the product still, focus the lens, add light.",
            {"edge_pct": round(tm["edge_pct"], 3)})

    # Measured exactly the way grade() will measure: locate the template inside
    # the ORIGINAL crop, then measure the window it lands on.
    rows = []
    for c in crops:
        win, peak, dx, dy, _at = _locate(c, template)
        m = metrics(win)
        m["match"], m["offset_x"], m["offset_y"] = peak, dx, dy
        rows.append(m)

    mean_match = float(np.mean([r["match"] for r in rows]))
    if mean_match < MIN_TEACH_MATCH:
        raise TeachError(
            "These samples are not the same thing",
            f"They only agree with each other {mean_match*100:.0f}%. Usually this "
            "is motion blur, or the product arriving in a different place each "
            "time. Present it the same way each pass, and add light.",
            {"mean_match": round(mean_match, 3), "samples": len(crops)})
    keys = ("coverage", "contrast", "sharpness", "match", "ghost")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    spread = {k: float(np.std([r[k] for r in rows])) for k in keys}
    comp = int(np.median([r["components"] for r in rows]))

    limits = {}
    for k in keys:
        if k in MIN_ABS_TOL:
            tol = max(SIGMA * spread[k], MIN_ABS_TOL[k])
        else:
            tol = max(SIGMA * spread[k], MIN_REL_TOL[k] * abs(mean[k]))
        d = DIRECTION.get(k, "both")
        lo = round(mean[k] - tol, 5) if d in ("lower", "both") else None
        hi = round(mean[k] + tol, 5) if d in ("upper", "both") else None
        limits[k] = {"min": lo, "max": hi}
    # A band, not an exact count. A connected-component count is only a proxy
    # for character count: two characters that touch merge into one blob, and a
    # stroke that sits right on the Otsu threshold splits one into two. Demanding
    # equality made good frames fail. The taught range, widened by one, keeps the
    # check meaningful - losing a whole character still trips it.
    comps = [r["components"] for r in rows]
    limits["components"] = {"min": max(0, min(comps) - 1), "max": max(comps) + 1}

    # Taught from the positional spread actually seen, not derived from the
    # search range. Those are different quantities: the search range must be
    # generous enough to FIND the code, while this is a quality limit on where
    # the code is allowed to be. Teaching through the same trigger path the line
    # will use is what makes this number meaningful.
    if max_offset is None:
        worst = max((max(abs(r["offset_x"]), abs(r["offset_y"])) for r in rows),
                    default=0)
        max_offset = max(8, worst * 2 + 6)

    # Learn the batch code from the samples themselves. The operator never types
    # it, so it cannot be mistyped, and it is read through exactly the optics and
    # lighting that will read it on the line.
    ocr_conf = ocr_agree = 0.0
    if read_expected and not expected:
        try:
            import ocr as _ocr
            reads = []
            for c in crops:
                win, _, _, _, _at = _locate(c, template)
                r = _ocr.read(win, rotate=rotate)
                if r["text"].strip():
                    reads.append(r)
            if reads:
                texts = [_ocr.normalise(r["text"]) for r in reads]
                # The MEDOID: the read most similar to all the others. Picking
                # the most frequent identical string was fragile - with OCR
                # noise every read differs by a character, so each appeared
                # once and an arbitrary one won with 1-of-8 agreement. The
                # medoid is stable under exactly that kind of noise, and a
                # single glare-spoiled frame cannot become the batch the whole
                # line is checked against.
                n = len(texts)
                sims = [[_ocr.similarity(texts[i], texts[j]) for j in range(n)]
                        for i in range(n)]
                avg = [sum(row) / n for row in sims]
                best = max(range(n), key=lambda i: avg[i])
                expected = texts[best]
                ocr_agree = avg[best]
                ocr_conf = float(np.mean([r["conf"] for r in reads]))
        except Exception as exc:
            print(f"[teach] OCR unavailable, continuing without it: {exc}", flush=True)

    ok, png = cv2.imencode(".png", template)
    if not ok:
        raise RuntimeError("could not encode golden template")

    return Golden(product=product, recipe=recipe, expected=expected, roi=roi,
                  samples=len(grays), taught_at=time.time(),
                  mean={**mean, "components": comp}, spread=spread, limits=limits,
                  template=base64.b64encode(png.tobytes()).decode(),
                  max_offset=max_offset, search_margin=search_margin,
                  rotate=rotate, ocr_conf=round(ocr_conf, 1),
                  ocr_agreement=round(ocr_agree, 3),
                  ocr_min_ratio=float(ocr_min_ratio) if ocr_min_ratio else 0.85,
                  ocr_min_token=float(ocr_min_token) if ocr_min_token else 0.88)


@dataclass
class Verdict:
    ok: bool
    reasons: list
    measured: dict
    ms: float
    ocr: dict = None
    found: dict = None

    def summary(self):
        return "PASS" if self.ok else "FAIL: " + "; ".join(self.reasons)


def grade(frame, golden, read=None, do_ocr=True):
    """
    Grade one frame against a golden reference.

    `read` is the string OCR got, if it ran. It is checked against the recipe's
    expected string, which is the one test OCV alone cannot do: a perfectly
    printed but wrong date passes every print-quality metric there is.
    """
    t0 = time.perf_counter()
    gray = to_gray(frame)
    search = golden.roi.crop(gray)
    tmpl = golden.template_array()
    if tmpl is None:
        raise ValueError("golden has no template")
    win, peak, dx, dy, at = _locate(search, tmpl)
    m = metrics(win)
    m["match"], m["offset_x"], m["offset_y"] = peak, dx, dy

    # Where the code was found, in frame coordinates and normalised, so the
    # panel can draw a box around what it actually read rather than around
    # where it was told to look.
    fh, fw = gray.shape[:2]
    sx0, sy0, _sx1, _sy1 = golden.roi.pixels(gray.shape)
    bx, by, bw, bh = at
    found = {"x": round((sx0 + bx) / fw, 4), "y": round((sy0 + by) / fh, 4),
             "w": round(bw / fw, 4), "h": round(bh / fh, 4),
             "px": [int(sx0 + bx), int(sy0 + by), int(bw), int(bh)]}

    reasons = []
    labels = {
        "coverage":  "ink coverage",
        "contrast":  "contrast",
        "sharpness": "sharpness",
        "match":     "template match",
        "ghost":     "double print / ghosting",
    }
    for k, label in labels.items():
        lim = golden.limits.get(k)
        if not lim:
            continue
        lo, hi = lim.get("min"), lim.get("max")
        if lo is not None and m[k] < lo:
            reasons.append(f"{label} {m[k]:.3f} below {lo:.3f}")
        elif hi is not None and m[k] > hi:
            reasons.append(f"{label} {m[k]:.3f} above {hi:.3f}")

    cl = golden.limits.get("components")
    if cl and cl.get("min") is not None and not (cl["min"] <= m["components"] <= cl["max"]):
        reasons.append(f"character count {m['components']}, expected "
                       f"{cl['min']}-{cl['max']}")

    if max(abs(m["offset_x"]), abs(m["offset_y"])) > golden.max_offset:
        reasons.append(f"code offset {m['offset_x']},{m['offset_y']}px "
                       f"exceeds {golden.max_offset}px")

    # The one check OCV cannot make: a perfectly printed WRONG batch passes
    # every print-quality metric there is.
    ocr_result = None
    if read is None and do_ocr and golden.expected:
        try:
            import ocr as _ocr
            r = _ocr.read(win, rotate=golden.rotate)
            ocr_result = {**r, **_ocr.compare(r["text"], golden.expected,
                                              min_ratio=golden.ocr_min_ratio,
                                              min_token=golden.ocr_min_token),
                          "fields": _ocr.find_codes(r["text"])}
            if not ocr_result["ok"]:
                reasons.append(
                    f"wrong batch: read {ocr_result['read'][:40]!r}, "
                    f"expected {ocr_result['expected'][:40]!r} "
                    f"({ocr_result['ratio']*100:.0f}% match)")
        except Exception as exc:
            # Fail CLOSED. Returning ok=True here let a broken reader wave
            # through every wrong-batch pack with no visible warning - the
            # single outcome this machine exists to prevent. A pack the batch
            # check could not run on is rejected, and the reason says why.
            ocr_result = {"error": f"{type(exc).__name__}: {exc}", "text": "",
                          "conf": 0.0, "ok": False, "checked": False}
            reasons.append(f"batch check unavailable: {type(exc).__name__}")
    elif read is not None and golden.expected:
        import ocr as _ocr
        cmp = _ocr.compare(read, golden.expected, min_ratio=golden.ocr_min_ratio,
                           min_token=golden.ocr_min_token)
        ocr_result = {"text": read, "conf": 0.0, **cmp}
        if not cmp["ok"]:
            reasons.append(f"wrong batch: read {cmp['read'][:40]!r}, "
                           f"expected {cmp['expected'][:40]!r}")

    return Verdict(ok=not reasons, reasons=reasons, measured=m, ocr=ocr_result,
                   found=found,
                   ms=round((time.perf_counter() - t0) * 1000.0, 3))


# ------------------------------------------------------------------ storage
def save(golden, path=None):
    path = pathlib.Path(path) if path else RECIPES / f"{golden.product}__{golden.recipe}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    d = asdict(golden)
    path.write_text(json.dumps(d, indent=1))
    return path


def load(path):
    d = json.loads(pathlib.Path(path).read_text())
    d["roi"] = Roi(**d["roi"])
    return Golden(**d)
