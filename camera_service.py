#!/usr/bin/env python3
"""
ProInspect camera service.

Serves the AR0234 as MJPEG over localhost so the HMI (and later the LAN
dashboard) can show a live view with a plain <img>. WebKit cannot open V4L2
itself, and the sensor's format is not something a browser understands.

The sensor delivers 10-bit Bayer (BA10) left-aligned in 16-bit words, so the
conversion here is deliberate: >>6 to recover the true 10-bit value, auto
levels, GRBG debayer, gray-world white balance, then JPEG.

    http://127.0.0.1:8080/stream.mjpg   live MJPEG
    http://127.0.0.1:8080/snapshot.jpg  single frame
    http://127.0.0.1:8080/status        JSON: is the camera actually there
"""

import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# /dev/videoN numbering shuffles every time a camera is replugged, so the
# device is resolved by stable identity instead. PROINSPECT_CAMERA may hold a
# substring of a /dev/v4l/by-id name to pin a particular camera; otherwise the
# first node that actually offers a capture format wins.
BY_ID = "/dev/v4l/by-id"
CAMERA_PREF = os.environ.get("PROINSPECT_CAMERA", "").strip()

# The CSI Arducam and a UVC webcam both land on /dev/video0 depending on what
# is plugged in, and they need completely different handling, so the source is
# probed rather than assumed. Guessing wrong just yields "no signal".
BAYER_W, BAYER_H = 1920, 1200      # AR0234 over CSI, 10-bit Bayer
MJPEG_W, MJPEG_H = 1280, 720       # UVC webcam, already-compressed frames
OUT_W, OUT_H = BAYER_W // 2, BAYER_H // 2
PORT = 8080
# An operator lining a pack up against the ROI does not need a high frame rate,
# and every frame costs twice: once here to convert, once in WebKit to decode
# and paint in software. 6 fps measured about half the CPU of 12 for no
# practical loss on the panel.
TARGET_FPS = 6
SENSOR_FPS = 8                  # ask the sensor for roughly what we consume
JPEG_QUALITY = 78

_state = {"jpg": None, "seq": 0, "online": False, "fps": 0.0,
          "error": "starting", "stamp": 0.0, "camera": "", "node": ""}
_lock = threading.Condition()
# Temporally smoothed levels and white balance, so the picture does not flicker.
_lo = _hi = _wb = None
_proc = None                    # current v4l2-ctl child, for the watchdog


def _offline_frame(msg):
    """A labelled placeholder beats a broken <img> on a factory panel."""
    img = np.full((OUT_H, OUT_W, 3), 24, np.uint8)
    cv2.rectangle(img, (2, 2), (OUT_W - 3, OUT_H - 3), (60, 70, 78), 1)
    cv2.putText(img, "NO CAMERA SIGNAL", (OUT_W // 2 - 190, OUT_H // 2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (150, 170, 185), 2, cv2.LINE_AA)
    cv2.putText(img, msg[:64], (OUT_W // 2 - 190, OUT_H // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 128, 142), 1, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpg.tobytes() if ok else None


def _publish(jpg, online, error="", fps=0.0):
    with _lock:
        _state["jpg"] = jpg
        _state["seq"] += 1
        _state["online"] = online
        _state["error"] = error
        _state["fps"] = fps
        _state["stamp"] = time.time()
        _lock.notify_all()


def _process(raw16):
    """
    10-bit left-aligned Bayer -> white-balanced 8-bit BGR at OUT_W x OUT_H.

    Half-resolution demosaic by plane extraction. A GRBG 2x2 block already
    holds one R, one B and two G samples, so a 1920x1200 frame collapses
    straight to the 960x600 we serve with no interpolation and no
    full-resolution intermediate. Debayering at full size and then resizing
    costs several times more for a preview nobody views at 1:1.
    """
    global _lo, _hi, _wb

    # Slice first, shift after: a quarter as many pixels get the >>6.
    g1 = (raw16[0::2, 0::2] >> 6).astype(np.float32)   # row0: G R
    r  = (raw16[0::2, 1::2] >> 6).astype(np.float32)
    b  = (raw16[1::2, 0::2] >> 6).astype(np.float32)   # row1: B G
    g2 = (raw16[1::2, 1::2] >> 6).astype(np.float32)
    g  = (g1 + g2) * 0.5

    # Auto levels off a subsample of green, which carries most of the luminance.
    lo, hi = np.percentile(g[::4, ::4], [1.0, 99.0])
    if hi - lo < 1:
        hi = lo + 1
    _lo = lo if _lo is None else 0.9 * _lo + 0.1 * lo
    _hi = hi if _hi is None else 0.9 * _hi + 0.1 * hi
    alpha = 255.0 / (_hi - _lo)

    bgr = np.dstack((b, g, r))
    bgr = np.clip((bgr - _lo) * alpha, 0, 255)

    # Gray-world white balance, estimated from a subsample and ignoring clipped
    # pixels: once a channel saturates it stops reporting scene colour, and
    # including it drags the gains so highlights come out tinted.
    sub = bgr[::4, ::4].reshape(-1, 3)
    usable = sub[sub.max(1) < 245]
    if usable.shape[0] < 200:                          # almost everything clipped
        usable = sub
    means = usable.mean(0) + 1e-6
    gains = means.mean() / means
    _wb = gains if _wb is None else 0.9 * _wb + 0.1 * gains

    top = bgr.max(2, keepdims=True)
    out = bgr * _wb
    # Fade toward neutral near the top of the range: a gain applied to an
    # already-clipped pixel can only invent colour, which turned blown
    # highlights pink.
    t = np.clip((top - 230.0) * (1.0 / 25.0), 0, 1)
    out = out * (1 - t) + out.mean(2, keepdims=True) * t
    return np.clip(out, 0, 255).astype(np.uint8)


def watchdog():
    """
    Restart capture if frames stop arriving.

    A blocking read on the child's stdout cannot be interrupted from here, so
    the child is killed instead: that ends the read, the capture loop falls
    through its error path and reopens the device. An inspection station has to
    recover on its own rather than sit on a frozen picture.
    """
    while True:
        time.sleep(2.0)
        with _lock:
            streaming = _state["online"]
            age = time.time() - (_state["stamp"] or 0)
        if streaming and age > 6.0 and _proc is not None:
            print("[camera] no frame for %.0fs - restarting capture" % age, flush=True)
            try:
                _proc.kill()
            except Exception:
                pass


def list_cameras():
    """Every video node that really captures, newest-stable-name first."""
    found, seen = [], set()
    try:
        names = sorted(os.listdir(BY_ID))
    except OSError:
        names = []
    nodes = [(n, os.path.realpath(os.path.join(BY_ID, n))) for n in names]
    # Fall back to a raw scan if by-id is missing (older udev, odd drivers).
    if not nodes:
        nodes = [("", "/dev/video%d" % i) for i in range(10)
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
            continue                      # metadata node, not a capture node
        try:
            info = subprocess.run(["v4l2-ctl", "-d", node, "--info"],
                                  capture_output=True, text=True, timeout=6).stdout
            card = [l.split(":", 1)[1].strip() for l in info.splitlines()
                    if "Card type" in l][0]
        except Exception:
            card = name or node
        found.append({"node": node, "id": name, "name": card, "formats": fmts})
    return found


def pick_camera():
    """Resolve which camera to stream, honouring PROINSPECT_CAMERA if set."""
    cams = list_cameras()
    if not cams:
        return None
    if CAMERA_PREF:
        for c in cams:
            if CAMERA_PREF.lower() in (c["id"] + " " + c["name"]).lower():
                return c
        print("[camera] preferred %r not found; using %s"
              % (CAMERA_PREF, cams[0]["node"]), flush=True)
    return cams[0]


def probe_source(dev):
    """
    Work out what is on the device: ('bayer'|'mjpeg'|None, width, height).

    MJPEG is preferred when offered - a UVC camera has already done the
    debayer, exposure and white balance in hardware, and its frames can be
    passed straight through without a decode/encode round trip.
    """
    try:
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, 0, 0
    if "MJPG" in out:
        return "mjpeg", MJPEG_W, MJPEG_H
    if "BA10" in out:
        return "bayer", BAYER_W, BAYER_H
    return None, 0, 0


def stream_mjpeg(proc, min_dt):
    """
    Pass UVC frames through untouched.

    The camera already emits JPEG, so the frames are split on their own
    SOI/EOI markers and re-served as-is. No decode, no re-encode.
    """
    buf = bytearray()
    last_proc, last_tick, count = 0.0, time.time(), 0
    got_any = False
    while True:
        chunk = proc.stdout.read(65536)
        if not chunk:
            return got_any
        buf += chunk
        while True:
            start = buf.find(b"\xff\xd8")
            if start < 0:
                del buf[:-1]
                break
            end = buf.find(b"\xff\xd9", start + 2)
            if end < 0:
                if start:
                    del buf[:start]
                break
            frame = bytes(buf[start:end + 2])
            del buf[:end + 2]
            got_any = True
            now = time.time()
            if now - last_proc < min_dt:
                continue
            last_proc = now
            count += 1
            fps = count / (now - last_tick) if now > last_tick else 0.0
            if now - last_tick > 3.0:
                last_tick, count = now, 0
            _publish(frame, True, "", fps)


def capture_loop():
    min_dt = 1.0 / TARGET_FPS
    global _proc
    while True:
        cam = pick_camera()
        if cam is None:
            _publish(_offline_frame("no camera detected"), False, "no camera detected")
            time.sleep(2.0)
            continue

        dev = cam["node"]
        kind, w, h = probe_source(dev)
        if kind is None:
            _publish(_offline_frame("no usable format on %s" % dev),
                     False, "no usable format")
            time.sleep(2.0)
            continue

        fmt = "MJPG" if kind == "mjpeg" else "BA10"
        with _lock:
            _state["camera"] = cam["name"]
            _state["node"] = dev
        print("[camera] %s (%s) %dx%d %s" % (cam["name"], dev, w, h, fmt), flush=True)
        proc = subprocess.Popen(
            ["v4l2-ctl", "-d", dev,
             "--set-fmt-video=width=%d,height=%d,pixelformat=%s" % (w, h, fmt),
             "--stream-mmap", "--stream-to=-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
        )
        _proc = proc
        # v4l2-ctl emits a progress byte per frame on stderr. An undrained pipe
        # fills in seconds at sensor rate, blocks its writes, and silently stops
        # the video stream - so stderr MUST be consumed continuously.
        tail = []

        def _drain(pipe, sink):
            try:
                for line in iter(pipe.readline, b""):
                    t = line.decode(errors="replace").strip()
                    if t and not set(t) <= set("<>"):    # ignore progress marks
                        sink.append(t)
                        del sink[:-5]
            except Exception:
                pass
        threading.Thread(target=_drain, args=(proc.stderr, tail), daemon=True).start()

        got_any = False
        try:
            if kind == "mjpeg":
                got_any = stream_mjpeg(proc, min_dt)
            else:
                got_any = stream_bayer(proc, min_dt, w, h)
        finally:
            try:
                proc.kill()
            except Exception:
                pass
            err = tail[-1] if tail else ""
            if not got_any:
                _publish(_offline_frame(err or "no frames"), False, err or "no frames")
        time.sleep(1.5)                                 # hiccup -> reopen


def stream_bayer(proc, min_dt, w, h):
    """CSI path: raw 10-bit Bayer needs the full conversion before it is JPEG."""
    frame_bytes = w * h * 2
    buf = bytearray(frame_bytes)
    mv = memoryview(buf)
    last_proc, last_tick, count = 0.0, time.time(), 0
    got_any = False
    while True:
        got = 0
        while got < frame_bytes:
            n = proc.stdout.readinto(mv[got:])
            if not n:
                return got_any
            got += n
        got_any = True
        now = time.time()
        if now - last_proc < min_dt:
            continue                                    # drained, but skipped
        last_proc = now
        raw = np.frombuffer(buf, dtype=np.uint16).reshape(h, w)
        ok, jpg = cv2.imencode(".jpg", _process(raw),
                               [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            continue
        count += 1
        fps = count / (now - last_tick) if now > last_tick else 0.0
        if now - last_tick > 3.0:
            last_tick, count = now, 0
        _publish(jpg.tobytes(), True, "", fps)


PAGE = b"""<!doctype html><meta charset="utf-8"><title>ProInspect camera</title>
<style>body{margin:0;background:#0d1922;display:grid;place-items:center;height:100vh}
img{max-width:100%;max-height:100vh}</style><img src="/stream.mjpg">"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _wait(self, seq):
        with _lock:
            while _state["seq"] == seq or _state["jpg"] is None:
                if not _lock.wait(timeout=10.0):
                    return None
            return dict(_state)

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/status":
            with _lock:
                stamp = _state["stamp"]
                age = (time.time() - stamp) if stamp else None
                # A panel showing LIVE over a frozen image is worse than one
                # that admits it has stalled.
                stale = _state["online"] and age is not None and age > 3.0
                body = json.dumps({
                    "online": _state["online"] and not stale,
                    "fps": 0.0 if stale else round(_state["fps"], 1),
                    "age": round(age, 1) if age is not None else None,
                    "error": "stalled - no frame for %.0fs" % age if stale
                             else _state["error"],
                    "camera": _state["camera"],
                    "node": _state["node"],
                }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        elif path == "/cameras":
            body = json.dumps(list_cameras()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        elif path == "/snapshot.jpg":
            f = self._wait(-1)
            if not f:
                self.send_error(503, "no frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(f["jpg"])))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(f["jpg"])

        elif path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            seq = -1
            try:
                while True:
                    f = self._wait(seq)
                    if not f:
                        continue
                    seq = f["seq"]
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(f["jpg"]))
                    self.wfile.write(f["jpg"])
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        elif path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            self.send_error(404)


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print("[camera] serving on http://0.0.0.0:%d/" % PORT, flush=True)
    srv.serve_forever()
