#!/usr/bin/env python3
"""
ProInspect camera service.

Serves every attached camera as MJPEG over localhost so the HMI (and later the
LAN dashboard) can show live views with plain <img> tags. WebKit cannot open
V4L2 itself, and neither 10-bit Bayer nor raw UVC is something a browser
understands.

Each camera gets its own capture thread. UVC cameras emitting MJPEG are passed
straight through - they have already done debayer, exposure and white balance
in hardware - while the CSI Arducam's 10-bit Bayer is converted here.

    /cameras                    JSON list of attached cameras
    /status?cam=<i>             is that camera live, at what rate
    /snapshot.jpg?cam=<i>       single frame
    /stream.mjpg?cam=<i>        live MJPEG
    /gpu                        inference engine health (GPU, TensorRT, engines)
    /products                   catalogue, with which recipes are taught
    /detect                     find the printed code in the live frame
    /recipes                    taught recipes on this machine
    /teach/start?...            begin a teach session; /teach/state to poll it
    /verify/start?recipe=...    grade every product that passes
    /teach/stop                 end either
    /roi/get, /roi/set?rx=..     the inspection window, set from the panel
    /roi/probe                   is there anything readable in that window right now

`cam` accepts an index into /cameras, or a substring of a camera's id or name.
"""

import json
import os
import re
import pathlib
import subprocess
import threading
import time

import cv2
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote_plus

# /dev/videoN numbering shuffles every time a camera is replugged, so devices
# are resolved by stable identity instead.
#
# by-path is the primary index, not by-id: by-id only lists USB devices, so a
# CSI camera on the Tegra capture interface is invisible there. by-path covers
# both, and for USB it encodes the physical port, which is what an inspection
# station wants anyway - camera 1 stays the one in port 1.
# A UVC camera that browns out re-enumerates with a NEW /dev/videoN every few
# seconds. Slots are therefore keyed on the stable camera id and outlive the
# node churn: the panel must not blank a tile because a number changed.
LAST_GOOD_HOLD = 10.0              # serve the last frame this long into a gap
ROSTER_TTL = 60.0                  # then forget the slot entirely

BY_PATH = "/dev/v4l/by-path"
BY_ID = "/dev/v4l/by-id"
PORT = 8080

BAYER_W, BAYER_H = 1920, 1200      # AR0234 over CSI, 10-bit Bayer
MJPEG_W, MJPEG_H = 1280, 720       # UVC webcam, already-compressed frames
OUT_W, OUT_H = BAYER_W // 2, BAYER_H // 2

TARGET_FPS = 20                    # MJPEG passthrough is ~1% of a core;
                                   # the old cap of 6 dated from the CPU
                                   # Bayer pipeline and is no longer needed
JPEG_QUALITY = 78
RESCAN_SECONDS = 4.0               # how often to look for plugged/unplugged cameras
STALE_SECONDS = 3.0                # past this, a camera is reported offline
WATCHDOG_SECONDS = 6.0             # past this, its capture child is killed


# ----------------------------------------------------------------- discovery
def list_cameras():
    """Every video node that really captures, in stable-name order."""
    found, seen = [], set()
    # Friendly USB names, keyed by the node they resolve to.
    usb_names = {}
    try:
        for n in os.listdir(BY_ID):
            usb_names[os.path.realpath(os.path.join(BY_ID, n))] = n
    except OSError:
        pass
    try:
        names = sorted(os.listdir(BY_PATH))
    except OSError:
        names = []
    nodes = [(usb_names.get(os.path.realpath(os.path.join(BY_PATH, n)), n),
              os.path.realpath(os.path.join(BY_PATH, n))) for n in names]
    # Fall back to a raw scan if the by-path tree is missing entirely.
    if not nodes:
        nodes = [("", "/dev/video%d" % i) for i in range(16)
                 if os.path.exists("/dev/video%d" % i)]
    for name, node in nodes:
        if node in seen or not os.path.exists(node):
            continue
        seen.add(node)
        try:
            out = subprocess.run(["v4l2-ctl", "-d", node, "--list-formats"],
                                 capture_output=True, text=True, timeout=6).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        fmts = [f for f in ("MJPG", "BA10", "YUYV") if f in out]
        if not fmts:
            continue          # metadata node, which every UVC camera also exposes
        try:
            info = subprocess.run(["v4l2-ctl", "-d", node, "--info"],
                                  capture_output=True, text=True, timeout=6).stdout
            card = [l.split(":", 1)[1].strip() for l in info.splitlines()
                    if "Card type" in l][0]
        except Exception:
            card = name or node
        found.append({"node": node, "id": name, "name": card, "formats": fmts})
    return found


def _offline_frame(title, msg):
    """A labelled placeholder beats a broken <img> on a factory panel."""
    img = np.full((OUT_H, OUT_W, 3), 24, np.uint8)
    cv2.rectangle(img, (2, 2), (OUT_W - 3, OUT_H - 3), (60, 70, 78), 1)
    cv2.putText(img, title, (40, OUT_H // 2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 170, 185), 2, cv2.LINE_AA)
    cv2.putText(img, msg[:70], (40, OUT_H // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 128, 142), 1, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpg.tobytes() if ok else None


# -------------------------------------------------------------------- worker
class Camera(threading.Thread):
    """One capture thread per device, publishing the newest JPEG."""

    def __init__(self, info):
        super().__init__(daemon=True)
        self.info = info
        self.node = info["node"]
        self.name = info["name"]
        self.cid = info["id"]
        self.cond = threading.Condition()
        self.jpg = None
        self.seq = 0
        self.fps = 0.0
        self.online = False
        self.error = "starting"
        self.stamp = 0.0
        self.stop_flag = False
        self.proc = None
        # Per-camera level and white-balance state, smoothed so the Bayer path
        # does not flicker. Must not be shared between cameras.
        self._lo = self._hi = self._wb = None

    # -- publishing -------------------------------------------------------
    def _publish(self, jpg, online, error="", fps=0.0):
        with self.cond:
            self.jpg = jpg
            self.seq += 1
            self.online = online
            self.error = error
            self.fps = fps
            self.stamp = time.time()
            self.cond.notify_all()
        if online and jpg is not None:
            remember(self.cid, jpg)

    def status(self):
        with self.cond:
            age = (time.time() - self.stamp) if self.stamp else None
            stale = self.online and age is not None and age > STALE_SECONDS
            return {
                "name": self.name, "id": self.cid, "node": self.node,
                "online": self.online and not stale,
                "fps": 0.0 if stale else round(self.fps, 1),
                "age": round(age, 1) if age is not None else None,
                "error": ("stalled - no frame for %.0fs" % age) if stale else self.error,
            }

    def wait_frame(self, seq, timeout=10.0):
        with self.cond:
            while self.seq == seq or self.jpg is None:
                if not self.cond.wait(timeout=timeout):
                    return None
            return self.jpg, self.seq

    # -- conversion -------------------------------------------------------
    def _process_bayer(self, raw16):
        """
        10-bit left-aligned Bayer -> white-balanced 8-bit BGR, at half size.

        A GRBG 2x2 block already holds one R, one B and two G samples, so the
        frame collapses straight to the served size with no interpolation and
        no full-resolution intermediate.
        """
        g1 = (raw16[0::2, 0::2] >> 6).astype(np.float32)
        r = (raw16[0::2, 1::2] >> 6).astype(np.float32)
        b = (raw16[1::2, 0::2] >> 6).astype(np.float32)
        g2 = (raw16[1::2, 1::2] >> 6).astype(np.float32)
        g = (g1 + g2) * 0.5

        # This sensor ignores both the exposure and analogue_gain controls and
        # runs its own AE, which clips a large part of the frame at 1023. The
        # white point therefore has to come from the pixels that are NOT
        # saturated - taking p99 of everything just returns 1023 and stretches
        # the surviving range straight back into clipping.
        sample = g[::4, ::4]
        unsat = sample[sample < 1000]
        if unsat.size < 100:
            unsat = sample
        lo = np.percentile(sample, 1.0)
        hi = np.percentile(unsat, 98.0)
        if hi - lo < 1:
            hi = lo + 1
        self._lo = lo if self._lo is None else 0.9 * self._lo + 0.1 * lo
        self._hi = hi if self._hi is None else 0.9 * self._hi + 0.1 * hi

        # Normalise to 0..1 and stay LINEAR until after white balance: gray-world
        # assumes linear data, so applying gamma first skews the channel means
        # and introduces a colour cast.
        lin = np.clip((np.dstack((b, g, r)) - self._lo) / (self._hi - self._lo), 0, None)

        # Gray-world white balance in linear space, ignoring clipped pixels: a
        # saturated channel no longer reports scene colour and drags the gains,
        # which tints highlights.
        sub = lin[::4, ::4].reshape(-1, 3)
        usable = sub[sub.max(1) < 0.96]
        if usable.shape[0] < 200:
            usable = sub
        means = usable.mean(0) + 1e-6
        gains = means.mean() / means
        self._wb = gains if self._wb is None else 0.9 * self._wb + 0.1 * gains
        lin = lin * self._wb

        # Now tone-map: a soft shoulder above the knee so bright detail rolls
        # off instead of flattening to a white blob, then a mild gamma to lift
        # the midtones this sensor leaves dark.
        knee = 0.85
        hi_part = lin > knee
        lin[hi_part] = knee + (1.0 - knee) * np.tanh((lin[hi_part] - knee) / (1.0 - knee))
        out = np.power(np.clip(lin, 0, 1), 0.85) * 255.0

        # Fade the very top toward neutral: gains applied to an already-clipped
        # pixel can only invent colour.
        top = out.max(2, keepdims=True)
        t = np.clip((top - 230.0) * (1.0 / 25.0), 0, 1)
        out = out * (1 - t) + out.mean(2, keepdims=True) * t
        return np.clip(out, 0, 255).astype(np.uint8)

    # -- capture ----------------------------------------------------------
    def _kind(self):
        try:
            out = subprocess.run(["v4l2-ctl", "-d", self.node, "--list-formats"],
                                 capture_output=True, text=True, timeout=8).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None, 0, 0
        # MJPEG preferred: the camera has already done the work in hardware.
        if "MJPG" in out:
            return "mjpeg", MJPEG_W, MJPEG_H
        if "BA10" in out:
            return "bayer", BAYER_W, BAYER_H
        return None, 0, 0

    def _stream_mjpeg(self, proc, min_dt):
        """Split the UVC stream on its own SOI/EOI markers and re-serve as-is."""
        buf = bytearray()
        last, tick, count = 0.0, time.time(), 0
        got = False
        while not self.stop_flag:
            chunk = proc.stdout.read(65536)
            if not chunk:
                return got
            buf += chunk
            while True:
                i = buf.find(b"\xff\xd8")
                if i < 0:
                    del buf[:-1]
                    break
                j = buf.find(b"\xff\xd9", i + 2)
                if j < 0:
                    if i:
                        del buf[:i]
                    break
                frame = bytes(buf[i:j + 2])
                del buf[:j + 2]
                got = True
                now = time.time()
                if now - last < min_dt:
                    continue
                last = now
                count += 1
                fps = count / (now - tick) if now > tick else 0.0
                if now - tick > 3.0:
                    tick, count = now, 0
                self._publish(frame, True, "", fps)
        return got

    def _stream_bayer(self, proc, min_dt, w, h):
        """CSI path: raw Bayer must be converted before it is a JPEG."""
        nbytes = w * h * 2
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        last, tick, count = 0.0, time.time(), 0
        got = False
        while not self.stop_flag:
            n_read = 0
            while n_read < nbytes:
                n = proc.stdout.readinto(mv[n_read:])
                if not n:
                    return got
                n_read += n
            got = True
            now = time.time()
            if now - last < min_dt:
                continue
            last = now
            raw = np.frombuffer(buf, dtype=np.uint16).reshape(h, w)
            ok, jpg = cv2.imencode(".jpg", self._process_bayer(raw),
                                   [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue
            count += 1
            fps = count / (now - tick) if now > tick else 0.0
            if now - tick > 3.0:
                tick, count = now, 0
            self._publish(jpg.tobytes(), True, "", fps)
        return got

    def run(self):
        min_dt = 1.0 / TARGET_FPS
        while not self.stop_flag:
            if not os.path.exists(self.node):
                self._publish(_offline_frame("NO SIGNAL", "%s went away" % self.node),
                              False, "device removed")
                return                       # registry will drop us on rescan

            kind, w, h = self._kind()
            if kind is None:
                self._publish(_offline_frame("NO SIGNAL", "no usable format"),
                              False, "no usable format")
                time.sleep(2.0)
                continue

            fmt = "MJPG" if kind == "mjpeg" else "BA10"
            print("[camera] %s (%s) %dx%d %s" % (self.name, self.node, w, h, fmt),
                  flush=True)
            proc = subprocess.Popen(
                ["v4l2-ctl", "-d", self.node,
                 "--set-fmt-video=width=%d,height=%d,pixelformat=%s" % (w, h, fmt),
                 "--stream-mmap", "--stream-to=-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            )
            self.proc = proc
            # v4l2-ctl writes a progress byte per frame to stderr. An undrained
            # pipe fills in seconds, blocks its writes and silently stops the
            # video, so stderr MUST be consumed continuously.
            tail = []

            def drain(pipe, sink):
                try:
                    for line in iter(pipe.readline, b""):
                        t = line.decode(errors="replace").strip()
                        if t and not set(t) <= set("<>"):
                            sink.append(t)
                            del sink[:-5]
                except Exception:
                    pass
            threading.Thread(target=drain, args=(proc.stderr, tail), daemon=True).start()

            got = False
            try:
                got = (self._stream_mjpeg(proc, min_dt) if kind == "mjpeg"
                       else self._stream_bayer(proc, min_dt, w, h))
            finally:
                try:
                    proc.kill()
                except Exception:
                    pass
                self.proc = None
                err = tail[-1] if tail else ""
                if not got:
                    self._publish(_offline_frame("NO SIGNAL", err or "no frames"),
                                  False, err or "no frames")
            time.sleep(1.5)                  # hiccup -> reopen


# ------------------------------------------------------------------ registry
_cams = []                                   # list[Camera], live workers only
_cams_lock = threading.Lock()

# Stable camera slots. ?cam=N indexes THIS, not the live worker list, so a
# camera keeps its slot - and its tile on the panel - across a re-enumeration.
_roster = []                                 # [{cid, name, seen}]
_roster_lock = threading.Lock()
_last_good = {}                              # cid -> (jpg, stamp)
_last_good_lock = threading.Lock()


def remember(cid, jpg):
    """Keep the newest good frame per camera, to cover a reconnect gap."""
    with _last_good_lock:
        _last_good[cid] = (jpg, time.time())


def last_good(cid, max_age=LAST_GOOD_HOLD):
    """
    The most recent frame from this camera, if it is recent enough to still
    represent reality. Past max_age a held frame would be a lie - an operator
    must not be shown a stale image of a line that has moved on.
    """
    if not cid:
        return None
    with _last_good_lock:
        jpg, ts = _last_good.get(cid, (None, 0.0))
    return jpg if jpg is not None and (time.time() - ts) <= max_age else None


def touch_roster(cams):
    """Record every live camera's slot, and drop slots long since gone."""
    now = time.time()
    with _roster_lock:
        known = {e["cid"]: e for e in _roster}
        for c in cams:
            if c.cid in known:
                known[c.cid]["seen"] = now
                known[c.cid]["name"] = c.name
            else:
                _roster.append({"cid": c.cid, "name": c.name, "seen": now})
        _roster[:] = [e for e in _roster if now - e["seen"] <= ROSTER_TTL]
        return [e["cid"] for e in _roster]


def roster_slots():
    with _roster_lock:
        return [dict(e) for e in _roster]


def registry():
    with _cams_lock:
        return list(_cams)


def resolve_slot(key):
    """
    Map ?cam= to (live Camera or None, stable camera id or None).

    Returning only the Camera was not enough: while a camera re-enumerates it
    is briefly absent from the worker list, and the caller still needs its id
    so it can serve that camera's last good frame instead of a placeholder.
    """
    cams = registry()
    live = {c.cid: c for c in cams}
    slots = [e["cid"] for e in roster_slots()]

    if key in (None, ""):
        if slots:
            return live.get(slots[0]), slots[0]
        return (cams[0], cams[0].cid) if cams else (None, None)

    k = str(key).strip()
    if k.isdigit():
        i = int(k)
        if 0 <= i < len(slots):
            return live.get(slots[i]), slots[i]
        return (None, None)

    kl = k.lower()
    for c in cams:
        if kl in (c.cid + " " + c.name + " " + c.node).lower():
            return c, c.cid
    for cid in slots:
        if kl in cid.lower():
            return live.get(cid), cid
    return None, None


def camera_list():
    """
    One entry per stable slot, in slot order - including a camera that is
    mid-reconnect. The HMI keys its tiles on this, so entries must not come
    and go every few seconds or it rebuilds them and the panel blinks.
    """
    live = {c.cid: c for c in registry()}
    now = time.time()
    out = []
    for e in roster_slots():
        c = live.get(e["cid"])
        if c is not None:
            out.append(c.status())
            continue
        with _last_good_lock:
            _, ts = _last_good.get(e["cid"], (None, 0.0))
        gap = (now - ts) if ts else None
        out.append({
            "name": e["name"], "id": e["cid"], "node": "", "online": False,
            "fps": 0.0, "age": round(gap, 1) if gap is not None else None,
            "error": "reconnecting" if gap is not None and gap <= LAST_GOOD_HOLD
                     else "no signal",
        })
    return out




def supervisor():
    """Keep one worker per attached camera, and restart stalled captures."""
    global _cams
    while True:
        found = list_cameras()
        by_node = {c["node"]: c for c in found}
        with _cams_lock:
            alive = [c for c in _cams if c.node in by_node and c.is_alive()]
            have = {c.node for c in alive}
            for node, info in by_node.items():
                if node not in have:
                    w = Camera(info)
                    w.start()
                    alive.append(w)
                    print("[camera] added %s (%s)" % (info["name"], node), flush=True)
            for c in _cams:
                if c not in alive:
                    c.stop_flag = True
                    print("[camera] removed %s" % c.node, flush=True)
            # Ordered by slot, not by node name: sorting on "/dev/videoN" as a
            # string put video34 before video9, so indices - and therefore the
            # panel's tiles - silently swapped cameras as nodes climbed.
            order = touch_roster(alive)
            _cams = sorted(alive, key=lambda c: order.index(c.cid)
                           if c.cid in order else len(order))

        # A blocking read cannot be interrupted from here, so a stalled capture
        # is cleared by killing its child; the worker then reopens the device.
        for c in registry():
            with c.cond:
                age = (time.time() - c.stamp) if c.stamp else 0
                streaming = c.online
            if streaming and age > WATCHDOG_SECONDS and c.proc is not None:
                print("[camera] %s stalled %.0fs - restarting" % (c.node, age), flush=True)
                try:
                    c.proc.kill()
                except Exception:
                    pass
        time.sleep(RESCAN_SECONDS)


# ---------------------------------------------------------------------- http
# Browser landing page. Built from /cameras at load time so it shows however
# many are attached rather than assuming a fixed number.
PAGE = b"""<!doctype html><meta charset="utf-8"><title>ProInspect cameras</title>
<style>
 :root{color-scheme:dark}
 body{margin:0;background:#0d1922;color:#cfe6f2;
      font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
 h1{font-size:15px;font-weight:600;margin:14px 16px 4px;color:#8fb6cc}
 .grid{display:grid;gap:10px;padding:10px;
       grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
 .cam{background:#0b1620;border:1px solid #1e2a33;border-radius:10px;overflow:hidden}
 .cam img{width:100%;display:block;background:#08121a}
 .bar{display:flex;gap:10px;align-items:center;padding:8px 12px;font-size:12px}
 .d{width:8px;height:8px;border-radius:50%;background:#9fb0bc}
 .up .d{background:#4fc08a} .down .d{background:#e2796e}
 .n{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .m{color:#6f8698}
</style>
<h1>ProInspect &middot; camera feeds</h1>
<div class="grid" id="g">loading&hellip;</div>
<script>
function render(cams){
  var g = document.getElementById('g');
  if (!cams.length){ g.textContent = 'No cameras detected.'; return; }
  g.innerHTML = cams.map(function(c,i){
    return '<div class="cam"><img src="/stream.mjpg?cam='+i+'" alt="">' +
           '<div class="bar '+(c.online?'up':'down')+'" id="b'+i+'">' +
           '<span class="d"></span><span class="n">'+c.name+'</span>' +
           '<span class="m" id="m'+i+'"></span></div></div>';
  }).join('');
}
var sig='';
function poll(){
  fetch('/cameras',{cache:'no-store'}).then(function(r){return r.json();}).then(function(cams){
    var s = cams.map(function(c){return c.node;}).join(',');
    if (s!==sig){ sig=s; render(cams); }
    cams.forEach(function(c,i){
      var b=document.getElementById('b'+i), m=document.getElementById('m'+i);
      if(!b) return;
      b.className='bar '+(c.online?'up':'down');
      m.textContent = c.online ? (c.fps.toFixed(1)+' fps  '+c.node)
                               : (c.error||'no signal');
    });
  }).catch(function(){});
}
poll(); setInterval(poll,2000);
</script>"""


# ------------------------------------------------------------------ roi config
# The inspection window is set on the panel by dragging it over the live view,
# so it has to outlive the page and the service. Kept as a file rather than in
# the recipe because it is a property of how the camera is mounted, not of the
# product.
ROI_FILE = pathlib.Path(__file__).resolve().parent / "config" / "roi.json"
ROI_DEFAULT = {"rx": 0.28, "ry": 0.42, "rw": 0.44, "rh": 0.20,
               "gx": 0.28, "gy": 0.22, "gw": 0.44, "gh": 0.56,
               # How far the code must be turned to read upright. A pouch laid
               # flat on a belt presents its code sideways.
               "rotate": 0}


def roi_get():
    try:
        d = json.loads(ROI_FILE.read_text())
        return {k: float(d.get(k, v)) for k, v in ROI_DEFAULT.items()}
    except (OSError, ValueError, TypeError):
        return dict(ROI_DEFAULT)


def roi_set(params):
    cur = roi_get()
    for k in ROI_DEFAULT:
        v = params.get(k)
        if v is None:
            continue
        try:
            cur[k] = float(v) % 360 if k == "rotate" else min(max(float(v), 0.0), 1.0)
        except ValueError:
            pass
    # Keep the box on screen and big enough to hold a code.
    cur["rw"] = min(max(cur["rw"], 0.06), 1.0 - cur["rx"])
    cur["rh"] = min(max(cur["rh"], 0.04), 1.0 - cur["ry"])
    cur["gw"] = min(max(cur["gw"], 0.06), 1.0 - cur["gx"])
    cur["gh"] = min(max(cur["gh"], 0.04), 1.0 - cur["gy"])
    ROI_FILE.parent.mkdir(parents=True, exist_ok=True)
    ROI_FILE.write_text(json.dumps(cur, indent=1))
    return cur


def roi_probe(key, r):
    """
    Is there anything readable inside the window, right now?

    This exists because a whole teach session was run against a camera pointed
    at a blank table. Every threshold came out of noise, every good product
    failed, and nothing in the pipeline said so. Edge density is the honest test:
    a printed code puts edges in the window; a blank surface does not.
    """
    raw = live_jpeg(key, timeout=1.5)
    if raw is None:
        return {"ok": False, "error": "no frame"}

    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"ok": False, "error": "undecodable frame"}
    h, w = img.shape
    x0, y0 = int(r["rx"] * w), int(r["ry"] * h)
    x1, y1 = int((r["rx"] + r["rw"]) * w), int((r["ry"] + r["rh"]) * h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {"ok": False, "error": "window too small"}
    win = img[y0:y1, x0:x1]

    edges = cv2.Canny(win, 50, 150)
    edge_pct = 100.0 * float((edges > 0).sum()) / edges.size
    lap = float(cv2.Laplacian(win, cv2.CV_64F).var())
    std = float(win.std())

    # Thresholds from the measured blank-table case: edge 0.00%, laplacian 4.3,
    # std 13.3. Anything at that level cannot be taught from.
    if edge_pct < 0.15 or lap < 20:
        verdict, advice = "featureless", "Nothing to read here - aim or focus the camera, or move the window onto the code"
    elif edge_pct < 0.8 or lap < 120:
        verdict, advice = "weak", "Some detail, but faint - check focus and lighting"
    else:
        verdict, advice = "good", "Readable detail in the window"
    return {"ok": True, "verdict": verdict, "advice": advice,
            "edge_pct": round(edge_pct, 3), "laplacian": round(lap, 1),
            "std": round(std, 1), "mean": round(float(win.mean()), 1),
            "px": [x1 - x0, y1 - y0], "frame": [w, h]}


# ------------------------------------------------------------------- sessions
# One teach-or-verify session at a time. The HMI drives it and polls
# /teach/state; nothing about the sequence lives in the page.
_session = None
_session_lock = threading.Lock()


def live_jpeg(key, timeout=1.0):
    """
    Newest REAL frame for a slot, or its last good one, or None.

    Never the "NO SIGNAL" placeholder. A worker whose camera has dropped
    publishes that placeholder through the same channel as real frames, so
    taking wait_frame's result at face value handed a dark synthetic image to
    the trigger - which saw it as a transit and taught it as a sample.
    """
    cam, cid = resolve_slot(key)
    if cam is not None and cam.online:
        got = cam.wait_frame(-1, timeout=timeout)
        if got and cam.online:
            return got[0]
    return last_good(cid)


def _frame_getter(key):
    """Frame source for a session: real frames only."""
    return lambda: live_jpeg(key)


_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")


def safe_id(value):
    """
    An identifier that is safe to use as part of a filename.

    Product and recipe ids come straight off the query string and become paths
    under recipes/, and this service listens on 0.0.0.0. Unfiltered, a request
    for recipe=../config/roi.json read outside the directory and
    product=../../tmp/x wrote outside it.
    """
    v = _SAFE_ID.sub("", value or "")
    v = v.strip(".")
    return v[:80]


def session_start(mode, params):
    global _session
    import teach_session
    from inspect_core import Roi, load, RECIPES
    from trigger import Gate

    params = dict(params)
    for k in ("product", "recipe"):
        if params.get(k):
            params[k] = safe_id(params[k])

    golden = None
    if mode == "verify":
        name = params.get("recipe") or ""
        path = (RECIPES / name).resolve() if name else None
        if path is None or not path.exists() or path.parent != RECIPES.resolve():
            raise FileNotFoundError(f"no such recipe: {name!r}")
        golden = load(path)

    def f(name, default):
        try:
            return float(params.get(name) or default)
        except ValueError:
            return default

    cfg = roi_get()
    roi = Roi(f("rx", cfg["rx"]), f("ry", cfg["ry"]), f("rw", cfg["rw"]), f("rh", cfg["rh"]))
    gate = Gate(f("gx", cfg["gx"]), f("gy", cfg["gy"]), f("gw", cfg["gw"]), f("gh", cfg["gh"]))
    rotate = int(f("rotate", cfg.get("rotate", 0)))
    relearn = params.get("relearn") == "1"

    # The recipe's own batch-match threshold, from the catalogue.
    ocr_min = None
    try:
        cat = json.loads(CATALOGUE.read_text())
        for prod in cat.get("products", []):
            want_p = golden.product if golden else params.get("product")
            want_r = golden.recipe if golden else params.get("recipe")
            if prod.get("id") != want_p:
                continue
            for rec in prod.get("recipes", []):
                if rec.get("id") == want_r:
                    ocr_min = rec.get("min_ocv_score")
    except (OSError, ValueError):
        pass

    with _session_lock:
        if _session is not None and _session.is_alive():
            _session.stop()
        sess = teach_session.Session(
            _frame_getter(params.get("cam")), mode=mode,
            product=params.get("product") or (golden.product if golden else ""),
            recipe=params.get("recipe") or (golden.recipe if golden else ""),
            expected=params.get("expected") or (golden.expected if golden else ""),
            samples=int(f("samples", 8)), golden=golden, roi=roi, gate=gate,
            rotate=rotate, relearn=relearn, ocr_min_ratio=ocr_min)
        _session = sess
    sess.start()
    return sess


def session_learn(cam_key):
    """Relearn the empty field on demand: after moving the camera or changing the belt."""
    global _session
    import teach_session
    with _session_lock:
        if _session is not None and _session.is_alive():
            _session.stop()
        sess = teach_session.Session(_frame_getter(cam_key), mode="learn", relearn=True)
        _session = sess
    sess.start()
    return sess


def session_state():
    with _session_lock:
        sess = _session
    if sess is None:
        return {"phase": "idle", "message": "Not started", "mode": "", "hint": "",
                "progress": 0.0, "samples": 0, "want": 0, "error": "",
                "counts": {"pass": 0, "fail": 0}, "verdicts": []}
    return sess.state()


CATALOGUE = pathlib.Path(__file__).resolve().parent / "ui" / "data" / "products.json"


def _taught_index():
    """Taught goldens, keyed product/recipe, so the catalogue can show status."""
    from inspect_core import RECIPES
    out = {}
    for q in RECIPES.glob("*.json"):
        try:
            d = json.loads(q.read_text())
        except (OSError, ValueError):
            continue
        out[(d.get("product", ""), d.get("recipe", ""))] = {
            "file": q.name, "samples": d.get("samples", 0),
            "expected": d.get("expected", ""), "taught_at": d.get("taught_at", 0),
            "rotate": d.get("rotate", 0), "roi": d.get("roi", {}),
            "ocr_agreement": d.get("ocr_agreement", 0),
        }
    return out


def product_list():
    """
    The catalogue, each recipe marked with whether it has been taught.

    Teaching is per product AND per recipe: a batch code is a property of the
    run, not of the product, so one pack can have several taught batches and the
    operator has to say which one is on the line right now. Without that the
    machine cannot tell a wrong batch from a right one - which is the entire
    point of it.
    """
    try:
        cat = json.loads(CATALOGUE.read_text())
    except (OSError, ValueError) as exc:
        return {"products": [], "error": str(exc)}
    idx = _taught_index()
    for prod in cat.get("products", []):
        pid = prod.get("id", "")
        for rec in prod.get("recipes", []):
            t = idx.get((pid, rec.get("id", "")))
            rec["taught"] = bool(t)
            rec["golden"] = t or {}
        prod["taught_count"] = sum(1 for r in prod.get("recipes", []) if r["taught"])
    return {"products": cat.get("products", []),
            "taught_total": len(idx)}


def detect_code(key):
    """Find the printed code in the live frame, for one-tap setup."""
    raw = live_jpeg(key, timeout=2.0)
    if raw is None:
        return {"ok": False, "error": "no frame"}
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "error": "undecodable frame"}
    try:
        import autoroi
        box = autoroi.find_code(img)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not box:
        return {"ok": False, "error": "no printed code found - is the product in view?"}
    box.update(autoroi.suggest_gate(box))
    box["ok"] = True
    return box


def recipe_list():
    from inspect_core import RECIPES
    out = []
    for q in sorted(RECIPES.glob("*.json")):
        try:
            d = json.loads(q.read_text())
            out.append({"file": q.name, "product": d.get("product", ""),
                        "recipe": d.get("recipe", ""),
                        "expected": d.get("expected", ""),
                        "samples": d.get("samples", 0),
                        "taught_at": d.get("taught_at", 0)})
        except Exception as exc:
            out.append({"file": q.name, "error": str(exc)})
    return out


# --------------------------------------------------------------------------- gpu
# The HMI needs to show whether the inference engine is actually up, and an
# operator needs to see that without SSH. Kept here rather than in gpu.py so a
# missing or broken TensorRT can never stop cameras from streaming: the import
# is lazy and every failure becomes a reported string.
_GPU = {"probed": False, "data": None}
_GPU_LOCK = threading.Lock()

GPU_DEVFREQ = "/sys/class/devfreq/17000000.gpu"
GPU_LOAD = "/sys/devices/platform/gpu.0/load"


def _read_int(path):
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def gpu_status():
    """
    Inference-engine health. The static half (device count, TensorRT version,
    which engines are built) is probed once - enumerating CUDA is slow enough
    to notice on a 2s HMI poll. Clock and load are read fresh every call, since
    they are two sysfs reads and they are the half that actually changes.
    """
    with _GPU_LOCK:
        if not _GPU["probed"]:
            d = {"available": False, "devices": 0, "trt": "", "engines": [], "error": ""}
            try:
                import gpu as _g
                d["devices"] = _g.cuda().device_count()
                d["available"] = d["devices"] > 0
                import tensorrt as trt
                d["trt"] = trt.__version__
                d["engines"] = sorted(q.name for q in _g.MODELS.glob("*.engine"))
            except Exception as exc:
                d["error"] = f"{type(exc).__name__}: {exc}"
            _GPU.update(probed=True, data=d)
        out = dict(_GPU["data"])

    mhz = _read_int(f"{GPU_DEVFREQ}/cur_freq")
    out["clock_mhz"] = mhz // 1000000 if mhz else None
    load = _read_int(GPU_LOAD)
    # Tegra reports load in per-mille, not percent.
    out["load_pct"] = round(load / 10.0, 1) if load is not None else None
    # No DLA and no PVA on this module - both are `disabled` in the device
    # tree - so the GPU is the only accelerator there is. Stated explicitly
    # because every Orin NX/AGX example assumes a DLA to offload to.
    out["dla_cores"] = 0
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _param(self, name):
        if "?" not in self.path:
            return None
        q = self.path.split("?", 1)[1]
        for part in q.split("&"):
            if part.startswith(name + "="):
                return unquote_plus(part.split("=", 1)[1])
        return None

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/cameras":
            self._send(json.dumps(camera_list()).encode(), "application/json")

        elif path == "/status":
            cam, _cid = resolve_slot(self._param("cam"))
            body = json.dumps(cam.status() if cam else
                              {"online": False, "error": "no camera detected",
                               "fps": 0.0, "age": None, "name": "", "node": ""})
            self._send(body.encode(), "application/json")

        elif path == "/snapshot.jpg":
            # Short timeout: the panel polls this on a 60ms tick, so blocking
            # for the old 10s default stalled the whole tile.
            jpg = live_jpeg(self._param("cam"), timeout=1.5)
            if jpg is None:
                self._send(_offline_frame("NO CAMERA", "nothing attached"), "image/jpeg")
                return
            self._send(jpg, "image/jpeg")

        elif path == "/stream.mjpg":
            key = self._param("cam")
            cam, cid = resolve_slot(key)
            if cam is None and last_good(cid) is None:
                self._send(_offline_frame("NO CAMERA", "nothing attached"), "image/jpeg")
                return
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            seq = -1
            try:
                while True:
                    # Re-resolved every frame: the worker object is replaced
                    # when the device re-enumerates, and holding the old one
                    # would block here until the 10s timeout.
                    cam, cid = resolve_slot(key)
                    jpg = None
                    if cam is not None:
                        got = cam.wait_frame(seq, timeout=1.0)
                        if got:
                            jpg, seq = got
                    if jpg is None:
                        jpg = last_good(cid)
                        if jpg is None:
                            # Nothing at all: send the placeholder at 2 fps.
                            # `continue` here spun a thread at 100% and, with
                            # nothing ever written, never learned the browser
                            # had gone.
                            jpg = _offline_frame("NO SIGNAL", "camera not responding")
                            time.sleep(0.5)
                        else:
                            time.sleep(1.0 / TARGET_FPS)
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        elif path == "/roi/get":
            self._send(json.dumps(roi_get()).encode(), "application/json")

        elif path == "/roi/set":
            params = {k: self._param(k) for k in ROI_DEFAULT}
            self._send(json.dumps(roi_set(params)).encode(), "application/json")

        elif path == "/roi/probe":
            params = {k: self._param(k) for k in ROI_DEFAULT}
            r = roi_get()
            for k, v in params.items():
                if v is not None:
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            self._send(json.dumps(roi_probe(self._param("cam"), r)).encode(),
                       "application/json")

        elif path == "/products":
            self._send(json.dumps(product_list()).encode(), "application/json")

        elif path == "/detect":
            d = detect_code(self._param("cam"))
            if d.get("ok") and self._param("apply") == "1":
                # One tap: find it, and adopt it as the live window.
                d["applied"] = roi_set({k: d[k] for k in
                                        ("rx", "ry", "rw", "rh", "gx", "gy", "gw", "gh")}
                                       | {"rotate": d.get("suggest_rotate", 0)})
            self._send(json.dumps(d).encode(), "application/json")

        elif path == "/recipes":
            self._send(json.dumps(recipe_list()).encode(), "application/json")

        elif path in ("/teach/start", "/verify/start"):
            mode = "teach" if path == "/teach/start" else "verify"
            params = {k: self._param(k) for k in
                      ("cam", "product", "recipe", "expected", "samples", "relearn",
                       "rx", "ry", "rw", "rh", "gx", "gy", "gw", "gh")}
            try:
                session_start(mode, params)
                body = json.dumps({"ok": True, "mode": mode})
            except Exception as exc:
                body = json.dumps({"ok": False,
                                   "error": f"{type(exc).__name__}: {exc}"})
            self._send(body.encode(), "application/json")

        elif path == "/trigger/learn":
            # Runs as a tiny session so the panel shows the same countdown.
            try:
                session_learn(self._param("cam"))
                body = json.dumps({"ok": True})
            except Exception as exc:
                body = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            self._send(body.encode(), "application/json")

        elif path == "/teach/state":
            self._send(json.dumps(session_state()).encode(), "application/json")

        elif path == "/teach/stop":
            with _session_lock:
                if _session is not None:
                    _session.stop()
            self._send(json.dumps({"ok": True}).encode(), "application/json")

        elif path == "/slots":
            # Why a tile went blank, without guessing: what slots exist, which
            # have a live worker, and how stale each held frame is.
            live = {c.cid: c for c in registry()}
            now = time.time()
            rows = []
            for i, e in enumerate(roster_slots()):
                with _last_good_lock:
                    jpg, ts = _last_good.get(e["cid"], (None, 0.0))
                w = live.get(e["cid"])
                rows.append({
                    "slot": i, "id": e["cid"], "name": e["name"],
                    "worker": w.node if w else None,
                    "worker_alive": bool(w and w.is_alive()),
                    "worker_has_frame": bool(w and w.jpg is not None),
                    "held_frame": jpg is not None,
                    "held_age_s": round(now - ts, 2) if ts else None,
                    "would_serve": ("live" if w and w.jpg is not None else
                                    "held" if last_good(e["cid"]) is not None
                                    else "PLACEHOLDER"),
                    "slot_age_s": round(now - e["seen"], 2),
                })
            self._send(json.dumps(rows).encode(), "application/json")

        elif path == "/gpu":
            self._send(json.dumps(gpu_status()).encode(), "application/json")

        elif path == "/":
            self._send(PAGE, "text/html; charset=utf-8")
        else:
            self.send_error(404)


if __name__ == "__main__":
    threading.Thread(target=supervisor, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print("[camera] serving on http://0.0.0.0:%d/" % PORT, flush=True)
    srv.serve_forever()
