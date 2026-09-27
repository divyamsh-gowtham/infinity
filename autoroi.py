#!/usr/bin/env python3
"""
Find the printed code on the product by itself.

Dragging a rectangle into place is fine on a bench and wrong on a line: the
operator is setting up a product, not a camera, and the code is the only thing
in frame that looks like a code. This finds it.

Strategy, in the order a person would use:

  1. Packaging codes are printed on a light patch - a white panel, a label, a
     blank area of film - because that is what makes them legible. Find the
     bright regions.
  2. Inside each, find dense small dark marks. That is print.
  3. Score by how much print there is and how tightly it clusters, and take the
     best. Static artwork loses to variable print because variable print is
     denser and more regular.

Falls back to searching the whole frame when nothing bright is found, so a code
printed straight onto dark film still gets located.

    box = find_code(frame)          # -> {"x","y","w","h", normalised, + scores}
"""

import cv2
import numpy as np

# A code region has to be at least this fraction of the frame to be worth
# inspecting, and no more than this much or we have found the whole pack.
MIN_AREA_FRAC = 0.0006
MAX_AREA_FRAC = 0.25

# Print is small, dark and repeated. Blobs outside this range are artwork,
# barcodes, or noise.
MIN_BLOB_PX = 12
MAX_BLOB_FRAC = 0.02


def find_object(gray):
    """
    The product, as distinct from the belt it is sitting on.

    Found by texture, not brightness. A conveyor belt - white table, dark rubber,
    anything - is essentially featureless, while a printed pack is covered in
    edges. Brightness alone fails badly here: on a white bench the belt is the
    BRIGHTEST thing in frame, so frame-wide percentiles put the threshold above
    the product's own white label and the label disappears. Measured on the real
    pack: threshold came out at 228 against a label sitting at 200-215.
    """
    H, W = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    k = max(9, (min(H, W) // 40) | 1)
    blob = cv2.dilate(edges, np.ones((k, k), np.uint8))
    blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, np.ones((k * 2 + 1, k * 2 + 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats((blob > 0).astype(np.uint8), 8)
    best, area = None, 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.01 * H * W or a > 0.92 * H * W:
            continue
        if a > area:
            best, area = (int(x), int(y), int(w), int(h)), a
    return best or (0, 0, W, H)


def _bright_panels(gray, region=None):
    """Light patches that a code would be printed on, largest first."""
    # Percentiles taken over the PRODUCT, not the frame, so a bright belt cannot
    # drag the threshold above the label we are looking for.
    rx, ry, rw, rh = region if region else (0, 0, gray.shape[1], gray.shape[0])
    ref = gray[ry:ry + rh, rx:rx + rw]
    if ref.size < 64:
        ref = gray
    hi = float(np.percentile(ref, 96))
    lo = float(np.percentile(ref, 40))
    thr = max(lo + 0.45 * (hi - lo), 90.0)
    m = (gray > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = gray.shape
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < MIN_AREA_FRAC * H * W or a > MAX_AREA_FRAC * H * W:
            continue
        # Anything touching the frame edge is the belt, not a panel on the pack.
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
            continue
        # And it has to be ON the product.
        if region:
            cx, cy = x + w / 2.0, y + h / 2.0
            if not (region[0] <= cx <= region[0] + region[2]
                    and region[1] <= cy <= region[1] + region[3]):
                continue
        out.append((x, y, w, h, a))
    out.sort(key=lambda b: -b[4])
    return out[:6]


def _print_in(gray, box, pad=4):
    """Bounding box of dense dark print inside `box`, plus how much there is."""
    x, y, w, h = box[:4]
    sub = gray[y:y + h, x:x + w]
    if sub.size < 64:
        return None
    # Local threshold: a panel curves and catches glare, so one global cut
    # either loses characters in shadow or floods the highlights.
    bg = cv2.GaussianBlur(sub, (0, 0), sigmaX=max(w // 12, 3))
    flat = cv2.divide(sub, bg, scale=255)
    dark = (flat < 190).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    cap = MAX_BLOB_FRAC * sub.size
    keep = [st[i] for i in range(1, n) if MIN_BLOB_PX <= st[i][4] <= cap]
    if len(keep) < 4:
        return None

    xs0 = min(b[0] for b in keep); ys0 = min(b[1] for b in keep)
    xs1 = max(b[0] + b[2] for b in keep); ys1 = max(b[1] + b[3] for b in keep)
    bw, bh = xs1 - xs0, ys1 - ys0
    if bw < 8 or bh < 8:
        return None
    ink = sum(b[4] for b in keep) / float(max(bw * bh, 1))
    return {"x": x + xs0 - pad, "y": y + ys0 - pad,
            "w": bw + 2 * pad, "h": bh + 2 * pad,
            "blobs": len(keep), "ink": ink}


def _code_score(text):
    """
    How much does this read like a packaging code rather than prose?

    Density of print is not enough to identify a code. Measured on the real
    pack, the nutrition table won on ink density alone and the batch panel lost,
    because a paragraph simply contains more characters than a date. What makes
    a code a code is its SHAPE: a long alphanumeric lot, MON/YY dates, a time.
    """
    import ocr as _ocr
    f = _ocr.find_codes(text)
    score = 0.0
    if f["lot"]:
        score += 3.0
    score += 2.0 * len(f["dates"])
    if f["time"]:
        score += 1.5
    if f["mrp"]:
        score += 0.5
    # Codes are short. A wall of ingredients text is not a code however many
    # date-like fragments it happens to contain.
    words = len(_ocr.normalise(text).split())
    if words > 45:
        score *= 0.25
    elif words > 25:
        score *= 0.6
    return score, f


def find_code(frame, margin=0.18, use_ocr=True, max_candidates=3):
    """
    Locate the printed code.

    `margin` grows the returned window beyond the print itself, so the grader
    has room to search for the code when the product lands a little differently.
    Returns normalised coordinates plus the evidence behind the choice, so a bad
    pick can be understood rather than guessed at.

    With `use_ocr`, candidate panels are read and ranked by whether they contain
    code-shaped fields. Each candidate is read in all four orientations, so this
    is up to 12 Tesseract runs: measured 6 s on the real pack. It runs once at
    setup, never per pack, which is why that is acceptable.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    H, W = gray.shape

    obj = find_object(gray)
    cands = []
    for panel in _bright_panels(gray, obj):
        got = _print_in(gray, panel)
        if got:
            got["via"] = "label"
            got["panel"] = [int(v) for v in panel[:4]]
            cands.append(got)

    if not cands:
        # No light panel: look for print across the product itself, which is
        # still far better than searching the whole frame including the belt.
        got = _print_in(gray, obj)
        if got:
            got["via"] = "object"
            got["panel"] = list(obj)
            cands.append(got)

    if not cands:
        return None

    # Dense, substantial print first. Ink density separates real print from
    # scattered artwork marks; blob count keeps a single logo from winning.
    for c in cands:
        area = max(c["w"] * c["h"], 1)
        c["score"] = c["ink"] * min(c["blobs"], 60) * min(area / (0.02 * H * W), 1.0)
    cands.sort(key=lambda c: -c["score"])

    # Then read the strongest few and let content decide. Ink density alone
    # picked the nutrition panel over the batch code on the real pack.
    if use_ocr and len(cands) > 1:
        try:
            import ocr as _ocr
            for c in cands[:max_candidates]:
                x0 = max(0, c["x"]); y0 = max(0, c["y"])
                x1 = min(W, c["x"] + c["w"]); y1 = min(H, c["y"] + c["h"])
                win = gray[y0:y1, x0:x1]
                # Try every orientation and let the content pick. Guessing
                # rotation from the block's aspect ratio does not work: the real
                # batch panel is three short lines and comes out nearly square
                # (211x232), so a taller-than-wide test read it sideways and it
                # scored zero while the nutrition table won.
                best_r, best_cs, best_rot, best_f = None, -1.0, 0, {}
                for rot in (0, 90, 180, 270):
                    r = _ocr.read(win, rotate=rot)
                    cs, fields = _code_score(r["text"])
                    # Confidence breaks ties when nothing scores as a code, so a
                    # legible panel still beats an illegible one.
                    rank = (cs, r["conf"])
                    if rank > (best_cs, best_r["conf"] if best_r else -1):
                        best_r, best_cs, best_rot, best_f = r, cs, rot, fields
                c["code_score"] = best_cs
                c["fields"] = best_f
                c["text"] = best_r["text"] if best_r else ""
                c["rotate"] = best_rot
                c["conf"] = best_r["conf"] if best_r else 0.0
            scored = [c for c in cands[:max_candidates] if c.get("code_score", 0) > 0]
            if scored:
                cands = sorted(scored, key=lambda c: -c["code_score"])
        except Exception as exc:
            print(f"[autoroi] OCR ranking unavailable: {exc}", flush=True)

    best = cands[0]

    mx, my = int(best["w"] * margin), int(best["h"] * margin)
    x0 = max(0, best["x"] - mx); y0 = max(0, best["y"] - my)
    x1 = min(W, best["x"] + best["w"] + mx); y1 = min(H, best["y"] + best["h"] + my)

    win = gray[y0:y1, x0:x1]
    edges = cv2.Canny(win, 50, 150)
    return {
        "rx": round(x0 / W, 4), "ry": round(y0 / H, 4),
        "rw": round((x1 - x0) / W, 4), "rh": round((y1 - y0) / H, 4),
        "px": [int(x0), int(y0), int(x1), int(y1)],
        "via": best["via"], "blobs": best["blobs"], "object": list(obj),
        "code_score": round(best.get("code_score", 0.0), 2),
        "fields": best.get("fields", {}), "text": best.get("text", ""),
        "ink": round(best["ink"], 3), "score": round(best["score"], 3),
        "edge_pct": round(100.0 * float((edges > 0).sum()) / max(edges.size, 1), 2),
        "focus": round(float(cv2.Laplacian(win, cv2.CV_64F).var()), 1),
        # Learned by reading, not guessed from the block's shape.
        "suggest_rotate": int(best.get("rotate",
                              90 if (y1 - y0) > (x1 - x0) * 1.3 else 0)),
        "ocr_conf": round(best.get("conf", 0.0), 1),
    }


def suggest_gate(box, pad=0.10):
    """A trigger gate around the code window, clamped to the frame."""
    gx = max(0.0, box["rx"] - pad)
    gy = max(0.0, box["ry"] - pad)
    return {"gx": round(gx, 4), "gy": round(gy, 4),
            "gw": round(min(1.0 - gx, box["rw"] + 2 * pad), 4),
            "gh": round(min(1.0 - gy, box["rh"] + 2 * pad), 4)}


if __name__ == "__main__":
    import sys
    im = cv2.imread(sys.argv[1])
    b = find_code(im)
    print(b)
    if b:
        x0, y0, x1, y1 = b["px"]
        vis = im.copy()
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 80, 255), 3)
        cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "auto.jpg", vis)
