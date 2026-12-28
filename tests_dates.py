"""
Dates, prices and batch ids must match exactly: a wrong digit is a wrong pack.
Plain text (a product name) keeps its tolerance for one misread letter.

Run:  python3 tests_dates.py
"""
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PROINSPECT_CAM", "2448x2048")
import counter_service as cs  # noqa: E402
import ocr  # noqa: E402

results = []


def check(label, ok, detail=""):
    results.append(ok)
    print("  %s  %s%s" % ("PASS" if ok else "FAIL", label, ("  (" + detail + ")") if detail else ""))


def hit(keyword, *lines):
    return ocr.keyword_hit(ocr.squash(keyword), list(lines))


print("dates")
check("exact date", hit("30/05/2027", "Best Before: 30/05/2027"))
check("date, label glued on", hit("30/05/2027", "BestBefore:30/05/2027"))
check("date with O read for 0", hit("30/05/2027", "3O/O5/2O27"))
check("date, spaces inside", hit("01/12/2026", "Date Of Packing : 01 / 12 / 2026"))
for wrong in ("31/05/2027", "30/06/2027", "30/05/2028", "30/05/2037", "10/06/2037", "13/05/2027"):
    check("wrong date %s is NOT a hit" % wrong, not hit("30/05/2027", "Best Before: " + wrong))
check("date with a digit dropped is not a hit", not hit("01/12/2026", "Date Of Packing 01/1/2026"))
check("date inside a longer number is not a hit", not hit("30/05/2027", "130/05/20271"))

print("prices")
check("exact price", hit("139.00", "MRP : Rs. 139.00"))
check("price, Rs glued on (S reads as 5)", hit("139.00", "MRPRs139.00"))
check("wrong price 189.00", not hit("139.00", "MRP Rs. 189.00"))
check("price with a digit dropped 139.0", not hit("139.00", "MRP Rs. 139.0"))
check("price inside a longer number", not hit("139.00", "1139.00"))
check("small price 0.28 exact", hit("0.28", "USP Rs. 0.28 Per g"))

print("batch ids")
check("exact batch", hit("A011226", "Batch No : A011226"))
check("batch with confusions (O for 0)", hit("A011226", "Batch No A0112Z6") or hit("A011226", "Batch No AO11226"))
check("batch A011229 is not A011226", not hit("A011226", "Batch No : A011229"))
check("batch with an extra digit", not hit("A011226", "Batch No : A0112269"))

print("plain text keeps its tolerance")
check("product name exact", hit("CHANA GREEN", "CHANA GREEN"))
check("product name, one letter misread", hit("CHANA GREEN", "CHANA GREFN"))
check("unrelated text is not a hit", not hit("CHANA GREEN", "TWILIGHT TRYST"))

print("through the verdict's field check")
batch = {"kw_raw": ["CHANA GREEN", "A011226", "30/05/2027"], "keywords": [ocr.squash(k) for k in ("CHANA GREEN", "A011226", "30/05/2027")],
         "sample": "Batch No: A011226\nBest Before: 30/05/2027"}


def states(*lines):
    hits = {k for k in batch["keywords"] if ocr.keyword_hit(k, list(lines))}
    return [f["state"] for f in cs.inspect_details(batch, hits, set(lines))]


check("all three right: all ok", states("CHANA GREEN", "Batch A011226", "Best Before 30/05/2027") == ["ok", "ok", "ok"])
st = states("CHANA GREEN", "Batch A011226", "Best Before 31/05/2027")
check("wrong expiry date: reported as wrong, not ok", st == ["ok", "ok", "wrong"], str(st))

print()
print("%d/%d checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
