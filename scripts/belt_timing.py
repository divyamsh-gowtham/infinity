#!/usr/bin/env python3
"""
Belt timing report from the counter's own frame-exact enter/exit log.

Run the belt with a row of products, then:
    python3 scripts/belt_timing.py --product-mm 120 [--fov-mm 300] [--url http://127.0.0.1:8080]

--product-mm  length of ONE product along the belt (ruler). It calibrates mm/px.
--fov-mm      optional: real width of the camera view along the belt (cross-check).
Reports per pack: frames entry->exit, dwell time, pitch (entry to next entry),
belt speed, gap between products (mm), and the look budget they leave.
"""
import argparse, json, statistics as st, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--product-mm", type=float, required=True)
ap.add_argument("--fov-mm", type=float, default=0.0)
ap.add_argument("--look-ms", type=float, default=0.0, help="measured look time to compare (default: from /status)")
a = ap.parse_args()

d = json.load(urllib.request.urlopen(a.url + "/belt/events"))
ev = [e for e in d["events"] if "exit_frame" in e]
if len(ev) < 2:
    raise SystemExit("need at least 2 completed packs in the log (got %d) - run more products" % len(ev))
rows = []
for e in ev:
    p = e["path"]
    frames_in = e["exit_frame"] - e["enter_frame"]
    dwell = e["exit_t"] - e["enter_t"]
    # belt speed from the centre of the tracked blob (x and y: belt direction unknown)
    sp = None
    wfrac = None
    if len(p) >= 4:
        dx = p[-1][2] - p[0][2]; dy = p[-1][3] - p[0][3]
        horiz = abs(dx) >= abs(dy)
        k = 4 if horiz else 5
        wmax = max(q[k] for q in p)
        full = [q for q in p if q[k] >= 0.9 * wmax and 0.02 < q[2] < 0.98]   # whole pack visible, not clipped
        wfrac = st.median([q[k] for q in full]) if full else None
        if len(full) >= 3 and wfrac:
            c = 2 if horiz else 3
            steps = [abs(b[c] - q[c]) / (b[1] - q[1]) for q, b in zip(full, full[1:]) if b[1] > q[1]]
            if steps:
                sp = st.median(steps) * a.product_mm / wfrac                 # mm/s
    rows.append({"seq": e["seq"], "frames": frames_in, "dwell": dwell, "speed": sp,
                 "enter_frame": e["enter_frame"], "enter_t": e["enter_t"], "samples": len(p)})
fps_meas = []
for r in rows:
    if r["dwell"] > 0:
        fps_meas.append(r["frames"] / r["dwell"])
fps = st.median(fps_meas)
print("camera frames/s as counted: %.1f" % fps)
print("%-5s %-8s %-9s %-10s %-10s %-10s" % ("pack", "frames", "dwell s", "pitch s", "speed mm/s", "gap mm"))
speeds = [r["speed"] for r in rows if r["speed"]]
v = st.median(speeds) if speeds else None
pitches = []
for i, r in enumerate(rows):
    pitch = rows[i + 1]["enter_t"] - r["enter_t"] if i + 1 < len(rows) else None
    pf = (rows[i + 1]["enter_frame"] - r["enter_frame"]) if i + 1 < len(rows) else None
    gap = (pitch * v - a.product_mm) if (pitch and v) else None
    if pitch: pitches.append(pitch)
    print("%-5d %-8d %-9.3f %-10s %-10s %-10s" % (r["seq"], r["frames"], r["dwell"],
          "%.3f (%df)" % (pitch, pf) if pitch else "-", "%.0f" % r["speed"] if r["speed"] else "-",
          "%.0f" % gap if gap is not None else "-"))
print()
print("median frames entry->exit : %d   (min %d, max %d)" % (st.median([r["frames"] for r in rows]),
      min(r["frames"] for r in rows), max(r["frames"] for r in rows)))
print("median dwell in view      : %.0f ms" % (1000 * st.median([r["dwell"] for r in rows])))
if pitches:
    pm = st.median(pitches)
    print("median pitch (entry->entry): %.0f ms  -> %.1f products/min" % (1000 * pm, 60 / pm))
    print("inspection time budget    : %.0f ms per product (pitch); a look longer than this drops packs" % (1000 * pm))
if v:
    print("belt speed (calibrated)   : %.0f mm/s" % v)
    print("median gap between packs  : %.0f mm" % (pm * v - a.product_mm))
    # view length implied by the product dwell: dwell*v = FOV + product
    fov = st.median([r["dwell"] for r in rows]) * v - a.product_mm
    print("view length along belt    : %.0f mm (from dwell)%s" % (fov, ("  vs given %.0f" % a.fov_mm) if a.fov_mm else ""))
    print("frames per 10 mm of travel: %.2f   product moves %.1f mm between frames" % (fps / v * 10, v / fps))
