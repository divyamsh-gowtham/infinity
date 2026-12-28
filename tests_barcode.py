"""
Validate the EAN-13 reader on synthetic barcodes drawn from the EAN-13 spec.

What must hold:
  1. a correct barcode is read, upright and turned a quarter-turn;
  2. a barcode with a wrong check digit is never returned;
  3. a pack with no barcode returns nothing rather than inventing a number;
  4. the verdict combines the barcode and the label details, both must pass
     (the full table, see judge());
  5. through the real Reader, with an EAN set in the catalogue: the right
     barcode passes, a different one fails "wrong", none fails "missing", and a
     product with no EAN in the catalogue is not judged on barcode at all; the
     right barcode alone does NOT pass a pack whose label details are unread.

Run:  python3 tests_barcode.py
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/jark/proinspect")
import barcode  # noqa: E402

L = ["0001101", "0011001", "0010011", "0111101", "0100011",
     "0110001", "0101111", "0111011", "0110111", "0001011"]
G = ["0100111", "0110011", "0011011", "0100001", "0011101",
     "0111001", "0000101", "0010001", "0001001", "0010111"]
R = ["1110010", "1100110", "1101100", "1000010", "1011100",
     "1001110", "1010000", "1000100", "1001000", "1110100"]
FIRST = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
         "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def with_check(d12):
    s = sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(d12))
    return d12 + str((10 - s % 10) % 10)


def modules(code):
    bits = "101"
    for i, c in enumerate(code[1:7]):
        bits += (L if FIRST[int(code[0])][i] == "L" else G)[int(c)]
    bits += "01010"
    bits += "".join(R[int(c)] for c in code[7:])
    return bits + "101"


def pack_with(code, mod_px=3, turn=0):
    """A grey pack with a white label carrying the barcode, like the belt view."""
    bits = modules(code)
    bar = np.full((90, (len(bits) + 22) * mod_px), 255, np.uint8)
    for i, b in enumerate(bits):
        if b == "1":
            bar[8:82, (i + 11) * mod_px:(i + 12) * mod_px] = 0
    pack = np.full((300, 420), 90, np.uint8)
    y, x = 100, 40
    pack[y:y + bar.shape[0], x:x + bar.shape[1]] = bar[:, :420 - x]
    pack = cv2.cvtColor(pack, cv2.COLOR_GRAY2BGR)
    pack = cv2.GaussianBlur(pack, (3, 3), 0)
    if turn:
        pack = cv2.rotate(pack, {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[turn])
    return pack


def matrix_checks():
    import counter_service as cs
    EAN, OTHER = with_check("590123412345"), with_check("400638133393")
    ok_f = [{"label": "Batch No", "expected": "A011226", "read": "A011226", "state": "ok"},
            {"label": "MRP", "expected": "139.00", "read": "139.00", "state": "ok"}]
    bad_f = [dict(ok_f[0]), {"label": "MRP", "expected": "139.00", "read": "149.00", "state": "wrong"}]
    unr_f = [dict(ok_f[0]), {"label": "MRP", "expected": "139.00", "read": "", "state": "unread"}]
    fails = 0
    #        barcode read, expected, details state, fields, -> verdict, headline contains
    table = [
        (EAN,   EAN,  "ok",         ok_f,  "pass", "BARCODE OK \u00b7 DETAILS OK"),
        (EAN,   EAN,  "wrong",      bad_f, "fail", "WRONG DETAILS"),
        (EAN,   EAN,  "incomplete", unr_f, "fail", "DETAILS NOT READ"),
        (OTHER, EAN,  "ok",         ok_f,  "fail", "WRONG BARCODE"),
        (OTHER, EAN,  "wrong",      bad_f, "fail", "WRONG BARCODE \u00b7 WRONG DETAILS"),
        (OTHER, EAN,  "incomplete", unr_f, "fail", "WRONG BARCODE \u00b7 DETAILS NOT READ"),
        ("",    EAN,  "ok",         ok_f,  "fail", "NO BARCODE READ"),
        ("",    EAN,  "wrong",      bad_f, "fail", "NO BARCODE READ \u00b7 WRONG DETAILS"),
        ("",    EAN,  "incomplete", unr_f, "fail", "NO BARCODE READ \u00b7 DETAILS NOT READ"),
        ("",    "",   "ok",         ok_f,  "pass", "DETAILS OK"),     # no EAN in the catalogue: details only
        ("",    "",   "wrong",      bad_f, "fail", "WRONG DETAILS"),
        ("",    "",   "incomplete", unr_f, "fail", "DETAILS NOT READ"),
        (EAN,   EAN,  "none",       [],    "pass", "BARCODE OK"),      # no label details taught: barcode only
        (OTHER, EAN,  "none",       [],    "fail", "WRONG BARCODE"),
        ("",    EAN,  "none",       [],    "fail", "NO BARCODE READ"),
    ]
    for n, (read_, exp, dstate, fields, want, head) in enumerate(table):
        v, c = cs.judge({"state": "none", "batch": "", "id": "", "text": ""}, dstate, fields, read_, exp, "Batch A")
        good = v["state"] == want and v["headline"] == head
        fails += not good
        print("  %-7s barcode=%-9s details=%-10s -> %-4s %-44s %s" % (
            "", c["barcode"]["state"], dstate, v["state"].upper(), v["headline"], "OK" if good else "FAIL (want %s %s)" % (want, head)))
    return fails


def detail_checks():
    import counter_service as cs
    batch = {"sample": "Batch No: A011226\nDate Of Packing: 01/12/2026\nMRP: Rs. 139.00\nUSP Rs. 0.28 Per g\nBest Before: 30/05/2027",
             "kw_raw": ["CHANA GREEN", "A011226", "01/12/2026", "139.00", "0.28", "30/05/2027"]}
    sq = lambda ks: {cs.ocr.squash(k) for k in ks}
    fails = 0

    def check(name, cond):
        nonlocal fails
        fails += not cond
        print("  %-62s %s" % (name, "OK" if cond else "FAIL"))
    f = cs.inspect_details(batch, sq(batch["kw_raw"]), [])
    check("everything read -> all ok, labelled from the sample",
          all(x["state"] == "ok" for x in f) and [x["label"] for x in f][1:4] == ["Batch No", "Date Of Packing", "MRP"])
    f = cs.inspect_details(batch, sq(["CHANA GREEN", "A011226"]), [])
    check("not read stays unread (OCR miss is not a wrong value)", [x["state"] for x in f][2:] == ["unread"] * 4)
    f = cs.inspect_details(batch, sq(["CHANA GREEN", "A011226", "139.00", "0.28", "30/05/2027"]),
                           ["Date Of Packing: 01/11/2026"])
    d = {x["expected"]: x for x in f}
    check("a different date printed in its place -> wrong, shows what was read",
          d["01/12/2026"]["state"] == "wrong" and d["01/12/2026"]["read"] == "01/11/2026")
    f = cs.inspect_details(batch, sq(["CHANA GREEN", "01/12/2026", "0.28", "30/05/2027"]), ["MRP Rs. 149.00", "A011227"])
    d = {x["expected"]: x for x in f}
    check("a different price and batch id -> wrong",
          d["139.00"]["state"] == "wrong" and d["139.00"]["read"] == "149.00" and
          d["A011226"]["state"] == "wrong" and d["A011226"]["read"] == "A011227")
    f = cs.inspect_details(batch, sq(["CHANA GREEN", "A011226", "139.00", "0.28", "30/05/2027"]),
                           ["Best Before: 30/05/2027"])
    d = {x["expected"]: x for x in f}
    check("the other expected date is not mistaken for a wrong packing date", d["01/12/2026"]["state"] == "unread")
    return fails


def reader_checks():
    import json, pathlib, tempfile, time
    import counter_service as cs
    tmp = pathlib.Path(tempfile.mkdtemp())
    good = with_check("590123412345")
    other = with_check("400638133393")

    def catalogue(ean, recipe_ean=""):
        rec = {"id": "R1", "name": "r", "sample": ""}
        if recipe_ean:
            rec["ean"] = recipe_ean
        prod = {"id": "P1", "name": "p", "recipes": [rec]}
        if ean:
            prod["ean"] = ean
        (tmp / "products.json").write_text(json.dumps({"products": [prod]}))
        cs.CATALOGUE = tmp / "products.json"

    def read(pack, n):
        run = cs.RunState(tmp / ("run%d.json" % n))
        run.start("P1", "R1")
        rd = cs.Reader(run)
        ok, enc = cv2.imencode(".jpg", cv2.resize(pack, None, fx=3, fy=3))
        rd._process({"jpg": enc.tobytes(), "nv12": None, "n": 1, "attempt": 1, "sharp": 1.0,
                     "at": time.time(), "track": {"x": 0, "y": 0, "w": 1, "h": 1}})
        return rd.current

    fails = 0

    def check(name, cond):
        nonlocal fails
        fails += not cond
        print("  %-62s %s" % (name, "OK" if cond else "FAIL"))

    catalogue(good)
    r = read(pack_with(good), 1)
    check("expected EAN present -> pass", r["verdict"]["state"] == "pass" and r["barcode"]["ok"])
    r = read(pack_with(other), 2)
    check("different EAN -> fail wrong", r["verdict"]["state"] == "fail" and r["verdict"]["barcode_fail"] == "wrong")
    r = read(np.full((300, 420, 3), 90, np.uint8), 3)
    check("no barcode -> fail missing", r["verdict"]["state"] == "fail" and r["verdict"]["barcode_fail"] == "missing")
    catalogue("", recipe_ean=other)
    r = read(pack_with(good), 4)
    check("recipe EAN overrides product EAN", r["verdict"].get("barcode_fail") == "wrong")
    catalogue("")
    r = read(np.full((300, 420, 3), 90, np.uint8), 5)
    check("no EAN in catalogue -> barcode not judged", "barcode_fail" not in r["verdict"] and "ok" not in r["barcode"])
    catalogue("5901234123458")                     # bad check digit in the catalogue
    r = read(np.full((300, 420, 3), 90, np.uint8), 6)
    check("invalid catalogue EAN -> check skipped, not every pack failed", "barcode_fail" not in r["verdict"])
    return fails


def main():
    assert barcode.available(), "OpenCV barcode module missing"
    fails = 0
    codes = [with_check("590123412345"), with_check("400638133393"), with_check("890123456789")]
    for code in codes:
        for turn in (0, 90, 270):
            got = barcode.read_ean13(pack_with(code, turn=turn))["text"]
            ok = got == code
            fails += not ok
            print("%s turn %3d -> %s %s" % (code, turn, got or "(none)", "OK" if ok else "FAIL"))
    bad = codes[0][:12] + str((int(codes[0][12]) + 1) % 10)
    got = barcode.read_ean13(pack_with(bad))["text"]
    ok = got == ""
    fails += not ok
    print("bad check digit %s -> %s %s" % (bad, got or "(none)", "OK" if ok else "FAIL"))
    blank = np.full((300, 420, 3), 90, np.uint8)
    got = barcode.read_ean13(blank)["text"]
    ok = got == ""
    fails += not ok
    print("no barcode -> %s %s" % (got or "(none)", "OK" if ok else "FAIL"))
    print("verdict table (barcode x label details):")
    fails += matrix_checks()
    print("label detail checks:")
    fails += detail_checks()
    print("real reader:")
    fails += reader_checks()
    print("PASS" if not fails else "%d FAILED" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
