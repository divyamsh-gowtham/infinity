"""
Stop-when-done reading: a look ends as soon as every label field of the running
recipe has been read, and a look that stopped early but does not come out clean
is redone in full. A stand-in OCR engine counts passes; no GPU engines needed.

Run:  python3 tests_earlystop.py
"""
import os
import pathlib
import sys
import time

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PROINSPECT_CAM", "2448x2048")
import counter_service as cs  # noqa: E402
import ocr  # noqa: E402

cs.DEBUG_ON = False
SCRATCH = pathlib.Path(os.environ.get("PROINSPECT_TEST_DIR", str(cs.CONFIG)))
results = []


def check(label, ok, detail=""):
    results.append(ok)
    print("  %s  %s%s" % ("PASS" if ok else "FAIL", label, ("  (" + detail + ")") if detail else ""))


SAMPLE = "Batch No: A011226\nMRP: Rs. 139.00\nBest Before: 30/05/2027"
FULL_TEXT = ["Batch No A011226", "MRP Rs. 139.00", "Best Before 30/05/2027"]


def make_reader(script):
    """script(pass_number, rotate) -> the lines that pass 'reads'."""
    run = cs.RunState(SCRATCH / "run_earlystop.json")
    rd = cs.Reader(run)
    rd.gpu = object()                       # truthy: the GPU path is taken
    rd.engine_name = "gpu"
    rd.gain = 1.0
    rd.rotate_hint = 90
    rd.batches = [{"id": "RCP-1", "name": "Chana", "expected": SAMPLE, "fields": ocr.find_codes(SAMPLE),
                   "keywords": [ocr.squash(k) for k in ("A011226", "139.00", "30/05/2027")],
                   "kw_raw": ["A011226", "139.00", "30/05/2027"], "sample": SAMPLE}]
    rd.runstate.start("PRD-1", "RCP-1", expected=SAMPLE, rotate=90)
    calls = []

    def fake(engine, frame, pack, expected="", gain=1.0, rotate=0, min_side=900):
        calls.append(rotate)
        lines = script(len(calls), rotate)
        return {"text": "", "lines": [], "fields": {}, "conf": 90.0, "rotate": rotate, "box": None,
                "via": "gpu", "code_score": 0, "reads": 1, "error": "", "ms": 5,
                "match": ocr.compare("", ""), "all_lines": [{"text": t, "conf": 90.0} for t in lines]}
    return rd, calls, fake


def job(n=1):
    img = np.full((2048, 2448, 3), 120, np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    return {"n": n, "attempt": 1, "jpg": enc.tobytes(), "track": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8},
            "sharp": 1.0, "at": time.time()}


real = ocr.read_pack_gpu
try:
    # 1. everything read on the first pass: the look stops there ----------------
    rd, calls, fake = make_reader(lambda i, rot: FULL_TEXT)
    ocr.read_pack_gpu = fake
    rd._process(job(1))
    check("complete first read: 1 pass instead of the full set", len(calls) == 1, "passes=%d" % len(calls))
    check("and it says why", rd._stopped != "", rd._stopped)
    cur = rd.current
    check("verdict still PASS with details OK",
          cur["verdict"]["state"] == "pass" and cur["checks"]["details"]["state"] == "ok",
          "%s / %s" % (cur["verdict"]["state"], cur["checks"]["details"]["state"]))

    # 2. same pack, early stop OFF: the full set of passes runs -------------------
    cs.EARLY_STOP = False
    rd, calls, fake = make_reader(lambda i, rot: FULL_TEXT)
    ocr.read_pack_gpu = fake
    rd._process(job(1))
    full_passes = len(calls)
    check("early stop off: all passes run (3 rotations + 4 tiles)", full_passes >= 7, "passes=%d" % full_passes)
    check("early stop off: same verdict", rd.current["verdict"]["state"] == "pass")
    cs.EARLY_STOP = True

    # 3. the fields turn up one per pass: stops exactly when the last one arrives -
    parts = [["Batch No A011226"], ["MRP Rs. 139.00"], ["Best Before 30/05/2027"]]
    rd, calls, fake = make_reader(lambda i, rot: parts[min(i, 3) - 1])
    ocr.read_pack_gpu = fake
    rd._process(job(1))
    check("fields arriving over 3 passes: stops at pass 3, not later", len(calls) == 3, "passes=%d" % len(calls))
    check("pooled over the look: PASS", rd.current["verdict"]["state"] == "pass"
          and rd.current["checks"]["details"]["state"] == "ok")

    # 4. a field never read: no early stop, the full set runs -----------------------
    rd, calls, fake = make_reader(lambda i, rot: ["Batch No A011226", "MRP Rs. 139.00"])
    ocr.read_pack_gpu = fake
    rd._process(job(1))
    check("a field never found: every pass still runs", len(calls) >= 7, "passes=%d" % len(calls))
    check("and the pack is not passed", rd.current["checks"]["details"]["state"] != "ok",
          rd.current["checks"]["details"]["state"])

    # 5. a wrong value of a field: not "complete" ------------------------------------
    rd, calls, fake = make_reader(lambda i, rot: ["Batch No A011226", "MRP Rs. 189.00", "Best Before 30/05/2027"])
    ocr.read_pack_gpu = fake
    rd._process(job(1))
    check("a wrong price read: no early stop, every pass runs", len(calls) >= 7, "passes=%d" % len(calls))
    check("and the pack is not passed", rd.current["verdict"]["state"] != "pass"
          or rd.current["checks"]["details"]["state"] != "ok",
          "%s / %s" % (rd.current["verdict"]["state"], rd.current["checks"]["details"]["state"]))

    # 5b. early stop never changes a verdict: same words, on and off -----------------
    verdicts = []
    for es in (True, False):
        cs.EARLY_STOP = es
        rd, calls, fake = make_reader(lambda i, rot: ["Batch No A011226", "MRP Rs. 139.00", "Best Before 31/05/2027"])
        ocr.read_pack_gpu = fake
        rd._process(job(1))
        verdicts.append((rd.current["verdict"]["state"], rd.current["checks"]["details"]["state"]))
    cs.EARLY_STOP = True
    check("same words: identical verdict with early stop on and off", verdicts[0] == verdicts[1], str(verdicts))

    # 6. stopped early, details not clean after judging: redone in full ----------------
    seq = {"n": 0}

    def tricky(i, rot):
        # complete in the window pass only on the first (early) look; the full
        # look sees a different frame state: still produce the same words but
        # make the early verdict unclean by reading the pack as a different one
        return FULL_TEXT
    rd, calls, fake = make_reader(tricky)
    orig_judge = cs.judge
    state = {"first": True}

    def judge_once_bad(v, dstate, fields, bc_text, exp_ean, batch_name=""):
        if state["first"]:
            state["first"] = False
            return orig_judge(v, "incomplete", fields, bc_text, exp_ean, batch_name)
        return orig_judge(v, dstate, fields, bc_text, exp_ean, batch_name)
    cs.judge = judge_once_bad
    ocr.read_pack_gpu = fake
    rd._process(job(1))
    cs.judge = orig_judge
    check("early look not clean -> redone in full (extra passes, final PASS)",
          len(calls) > 3 and rd.current["verdict"]["state"] == "pass", "passes=%d" % len(calls))
finally:
    ocr.read_pack_gpu = real
    cs.EARLY_STOP = True

print()
print("%d/%d checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
