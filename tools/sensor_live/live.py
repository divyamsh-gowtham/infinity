#!/usr/bin/env python3
"""Live HIGH/LOW view of header pins 7 (entry) and 15 (exit). Read-only, no inspection code.
Run: python3 live.py     then open http://<jetson-ip>:8099"""
import json, os, threading, time
os.environ.setdefault("JETSON_MODEL_NAME", "JETSON_ORIN_NANO")
import Jetson.GPIO as G
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PINS = {"entry": 7, "exit": 15}
st = {k: {"level": 1, "changes": 0, "since": time.time()} for k in PINS}
log = []
lines = []            # one line per 100 ms, like a serial monitor
seq = [0]
lock = threading.Lock()

def poll():
    G.setmode(G.BOARD)
    for p in PINS.values():
        G.setup(p, G.IN)
    for k, p in PINS.items():
        st[k]["level"] = G.input(p)
    while True:
        for k, p in PINS.items():
            v = G.input(p)
            if v != st[k]["level"]:
                with lock:
                    st[k].update(level=v, since=time.time()); st[k]["changes"] += 1
                    edges.append((time.time(), k, v)); del edges[:-20000]
                    csvf.write("%.3f,%s,%d\n" % (time.time(), k, v))
                    log.insert(0, "%s  %s (pin %d) -> %s" % (time.strftime("%H:%M:%S"), k, p, "HIGH (detected)" if v == 0 else "LOW (clear)"))
                    del log[30:]
        now = time.time()
        if now - last_line[0] >= 0.1:
            last_line[0] = now
            with lock:
                seq[0] += 1
                lines.append((seq[0], "%s.%d  ENTRY: %-4s  EXIT: %-4s" % (
                    time.strftime("%H:%M:%S", time.localtime(now)), int((now % 1) * 10),
                    "HIGH" if st["entry"]["level"] == 0 else "LOW",
                    "HIGH" if st["exit"]["level"] == 0 else "LOW")))
                del lines[:-600]
        time.sleep(0.001)

last_line = [0.0]
edges = []                    # (time, sensor, level) for every change, ms resolution
rec = {"t0": None, "t1": None, "lvl0": {}}
csvf = open(os.path.expanduser("~/sensor-live/edges.csv"), "a", buffering=1)

def analyse(gap_ms=300):
    if rec["t0"] is None:
        return "Press Start, pass the pouches, then press Stop."
    t0, t1 = rec["t0"], rec["t1"] or time.time()
    out = ["Recording %.1f s. Pulse = sensor HIGH (something detected). Times in ms from the start." % (t1 - t0)]
    for k in ("entry", "exit"):
        with lock:
            ev = [(t, v) for t, n, v in edges if n == k and t0 <= t <= t1]
        pulses, start = [], (t0 if rec["lvl0"].get(k, 1) == 0 else None)
        for t, v in ev:
            if v == 0 and start is None:
                start = t
            elif v == 1 and start is not None:
                pulses.append((start, t)); start = None
        if start is not None:
            pulses.append((start, t1))
        groups = 0; prev_end = None
        for a, b in pulses:
            if prev_end is None or (a - prev_end) * 1000 > gap_ms:
                groups += 1
            prev_end = b
        out.append("")
        out.append("%s: %d pulses, %d separate groups (pulses closer than %d ms count as one)" % (k.upper(), len(pulses), groups, gap_ms))
        prev_end = None
        for i, (a, b) in enumerate(pulses, 1):
            gap = "" if prev_end is None else "  gap before %.0f ms" % ((a - prev_end) * 1000)
            out.append("  %2d  at %7.0f ms  width %5.0f ms%s" % (i, (a - t0) * 1000, (b - a) * 1000, gap))
            prev_end = b
    return "\n".join(out)

PAGE = b"""<!doctype html><meta charset=utf-8><title>Sensor pins</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:20px}
.row{display:flex;gap:20px}.b{flex:1;border-radius:12px;padding:20px;text-align:center}
.h{background:#1a7f37}.l{background:#444}.big{font-size:90px;font-weight:700}
small{color:#ddd}pre{background:#000;padding:10px;min-height:120px}</style>
<h2>Sensors (live)</h2><p><small>HIGH = something detected in front of the sensor &middot; LOW = nothing there (the wiring reads the opposite on the pin; this page flips it)</small></p><div class=row><div class=b id=entry></div><div class=b id=exit></div></div>
<h3>Continuous reading (10 per second) <button id=pz onclick="pz=!pz;this.textContent=pz?'Resume':'Pause'">Pause</button> <button onclick="document.getElementById('mon').textContent=''">Clear</button></h3>
<pre id=mon style="height:300px;overflow-y:scroll"></pre><h3>Recorder (milliseconds) <button onclick="rc('start')">Start</button> <button onclick="rc('stop')">Stop</button></h3>
<pre id=an>Press Start, pass the pouches, then press Stop.</pre><h3>Changes only</h3><pre id=ev></pre>
<script>
async function t(){try{const s=await(await fetch('/s')).json();
for(const k of['entry','exit']){const d=s[k],e=document.getElementById(k);
const on=!d.level;e.className='b '+(on?'h':'l');
e.innerHTML='<div>'+k.toUpperCase()+' &middot; header pin '+d.pin+'</div><div class=big>'+(on?'HIGH':'LOW')+'</div><small>'+d.changes+' changes &middot; '+d.secs+' s in this state</small>'}
document.getElementById('ev').textContent=s.ev.join('\\n')||'no changes yet'}catch(x){}}
var pz=false,since=0;
async function rc(c){const r=await(await fetch('/rec?cmd='+c)).json();document.getElementById('an').textContent=r.text}
async function m(){if(pz)return;try{const r=await(await fetch('/lines?since='+since)).json();
if(!r.lines.length)return;const e=document.getElementById('mon');
e.textContent+=r.lines.map(x=>x[1]).join('\\n')+'\\n';since=r.last;
const a=e.textContent.split('\\n');if(a.length>500)e.textContent=a.slice(-500).join('\\n');e.scrollTop=e.scrollHeight}catch(x){}}
setInterval(t,100);setInterval(m,200);t();</script>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/rec"):
            cmd = self.path.split("cmd=")[-1]
            if cmd == "start":
                with lock:
                    rec.update(t0=time.time(), t1=None, lvl0={k: v["level"] for k, v in st.items()})
            elif cmd == "stop" and rec["t0"] is not None and rec["t1"] is None:
                rec["t1"] = time.time()
            body, ct = json.dumps({"text": analyse()}).encode(), "application/json"
        elif self.path.startswith("/lines"):
            since = int(self.path.split("since=")[-1] or 0) if "since=" in self.path else 0
            with lock:
                new = [l for l in lines if l[0] > since]
                last = lines[-1][0] if lines else since
            body, ct = json.dumps({"lines": new, "last": last}).encode(), "application/json"
        elif self.path.startswith("/s"):
            with lock:
                o = {k: {"pin": PINS[k], "level": v["level"], "changes": v["changes"],
                         "secs": round(time.time() - v["since"], 1)} for k, v in st.items()}
                o["ev"] = list(log)
            body, ct = json.dumps(o).encode(), "application/json"
        else:
            body, ct = PAGE, "text/html"
        self.send_response(200); self.send_header("Content-Type", ct)
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

threading.Thread(target=poll, daemon=True).start()
ThreadingHTTPServer(("0.0.0.0", 8099), H).serve_forever()
