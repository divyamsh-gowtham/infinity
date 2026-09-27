#!/usr/bin/env python3
"""
Read the printed code. OCR for display and for batch verification.

Runs Tesseract through its binary rather than a Python binding: there is no pip
on this appliance and no python3-pytesseract in apt, and a subprocess call costs
a few milliseconds against a 2000 ms budget at 30 packs/min. Nothing to install
beyond the apt package itself.

OCR does NOT decide pass/fail on print quality - OCV does that, by comparing
against a golden taught on this machine. OCR answers the one question OCV
cannot: is this the batch we are supposed to be running? A perfectly printed
wrong date passes every print-quality metric there is.

    from ocr import read, compare
    r = read(window, rotate=90)          # {"text", "lines", "conf"}
    m = compare(r["text"], "623304515A 10:20 B")
"""

import re
import subprocess
import tempfile

import cv2
import numpy as np

TESSERACT = "/usr/bin/tesseract"

# The character set a packaging code actually uses. Constraining it stops
# Tesseract inventing punctuation out of pouch creases and foil glare, which on
# a glossy substrate it will happily do.
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/:.-() "

# Tesseract wants roughly 30px of cap height; the code sits well under that in
# a 157x279 window, so it is upscaled before reading.
TARGET_CAP_PX = 34


def prepare(gray, rotate=0, upscale=None):
    """
    Rotate upright, upscale, flatten the lighting, binarise.

    The pack lies sideways under the camera, so `rotate` is a property of how
    the product is presented and belongs in the recipe. Illumination is
    flattened before thresholding because a poly bag throws bright glare across
    the code and a global threshold turns that into missing characters.
    """
    img = gray
    if rotate:
        turns = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(rotate) % 360)
        if turns is not None:
            img = cv2.rotate(img, turns)

    if upscale is None:
        # Aim for readable cap height from the window's own scale.
        upscale = max(1.0, min(6.0, TARGET_CAP_PX / max(img.shape[0] / 6.0, 1.0)))
    if upscale > 1.01:
        img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)

    # Divide out the slow-varying illumination: keeps glare from eating strokes.
    bg = cv2.GaussianBlur(img, (0, 0), sigmaX=max(img.shape[1] // 14, 3))
    flat = cv2.divide(img, bg, scale=255)
    flat = cv2.fastNlMeansDenoising(flat, None, 7, 7, 21)
    binimg = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 11)
    return binimg


def read(gray, rotate=0, psm=6, whitelist=WHITELIST, upscale=None):
    """
    Read the window. Returns {"text", "lines", "conf", "words"}.

    Never raises: OCR failing must not stop the line. A failed read comes back
    as empty text with confidence 0, and the OCV verdict still stands on its own.
    """
    out = {"text": "", "lines": [], "conf": 0.0, "words": [], "error": ""}
    try:
        img = prepare(gray, rotate=rotate, upscale=upscale)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as fh:
            cv2.imwrite(fh.name, img)
            cmd = [TESSERACT, fh.name, "stdout", "--psm", str(psm), "-l", "eng",
                   "-c", f"tessedit_char_whitelist={whitelist}",
                   "-c", "classify_bln_numeric_mode=0", "tsv"]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        if p.returncode != 0:
            out["error"] = (p.stderr or "tesseract failed").strip().splitlines()[-1][:120]
            return out

        rows, confs = {}, []
        for line in p.stdout.splitlines()[1:]:
            f = line.split("\t")
            if len(f) < 12:
                continue
            try:
                conf = float(f[10])
            except ValueError:
                continue
            word = f[11].strip()
            if not word or conf < 0:
                continue
            key = (f[2], f[3], f[4])                 # block, paragraph, line
            rows.setdefault(key, []).append(word)
            confs.append(conf)
            out["words"].append({"text": word, "conf": round(conf, 1)})

        out["lines"] = [" ".join(v) for v in rows.values()]
        out["text"] = "\n".join(out["lines"])
        out["conf"] = round(sum(confs) / len(confs), 1) if confs else 0.0
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def normalise(s):
    """
    Collapse the differences that are not real.

    Case and run-length whitespace never distinguish one batch from another, and
    treating them as significant turns a correct read into a false reject.
    """
    return re.sub(r"\s+", " ", (s or "").strip()).upper()


def similarity(a, b):
    """Character agreement 0..1, order-sensitive, no external dependency."""
    import difflib
    return difflib.SequenceMatcher(None, normalise(a), normalise(b)).ratio()


def compare(read_text, expected, min_ratio=0.85):
    """
    Does the read match the batch we are meant to be running?

    Not an exact-match test. A single character misread by OCR on a glossy pouch
    would otherwise reject a perfectly good pack, so the decision is on overall
    agreement, and the ratio is reported so an operator can see how close it was.
    """
    if not expected:
        return {"checked": False, "ok": True, "ratio": 1.0,
                "read": normalise(read_text), "expected": ""}
    ratio = similarity(read_text, expected)
    return {"checked": True, "ok": ratio >= min_ratio, "ratio": round(ratio, 3),
            "read": normalise(read_text), "expected": normalise(expected),
            "min_ratio": min_ratio}


def find_codes(text):
    """
    Pull the interesting fields out of a free-form read.

    Packaging codes follow recognisable shapes - a long alphanumeric lot, a
    MON/YY date, a HH:MM time - and naming them lets the panel show the operator
    what was read field by field instead of one undifferentiated string.
    """
    t = normalise(text)
    return {
        "lot": (re.search(r"\b[0-9]{6,}[A-Z]?\b", t) or [None])[0] if re.search(r"\b[0-9]{6,}[A-Z]?\b", t) else "",
        "dates": re.findall(r"\b[A-Z]{3}/[0-9]{2}\b", t),
        "time": (re.search(r"\b[0-9]{1,2}:[0-9]{2}\b", t).group(0)
                 if re.search(r"\b[0-9]{1,2}:[0-9]{2}\b", t) else ""),
        "mrp": (re.search(r"RS\.?\s?[0-9]+", t).group(0)
                if re.search(r"RS\.?\s?[0-9]+", t) else ""),
    }


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    rot = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    r = read(g, rotate=rot)
    print("conf:", r["conf"], "err:", r["error"])
    for l in r["lines"]:
        print("  |", l)
    print("fields:", find_codes(r["text"]))
