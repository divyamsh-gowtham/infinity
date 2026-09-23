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

DEV = "/dev/video0"
W, H = 1920, 1200
FRAME_BYTES = W * H * 2
OUT_W, OUT_H = 960, 600
PORT = 8080
TARGET_FPS = 12                 # processing budget; extra frames are drained
JPEG_QUALITY = 78

_state = {"jpg": None, "seq": 0, "online": False, "fps": 0.0, "error": "starting"}
_lock = threading.Condition()
# Temporally smoothed levels and white balance, so the picture does not flicker.
_lo = _hi = _wb = None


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
        _lock.notify_all()


def _read_exact(stream, n):
    """Pipes return short reads; keep pulling until a whole frame is present."""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def _process(raw16):
    """10-bit left-aligned Bayer -> white-balanced 8-bit BGR."""
    global _lo, _hi, _wb
    r10 = raw16 >> 6                                   # true 10-bit, 0..1023

    small = r10[::8, ::8]
    lo, hi = np.percentile(small, [1.0, 99.0])
    if hi - lo < 1:
        hi = lo + 1
    _lo = lo if _lo is None else 0.9 * _lo + 0.1 * lo
    _hi = hi if _hi is None else 0.9 * _hi + 0.1 * hi

    alpha = 255.0 / (_hi - _lo)
    mono8 = cv2.convertScaleAbs(r10, alpha=alpha, beta=-_lo * alpha)

    bgr = cv2.cvtColor(mono8, cv2.COLOR_BayerGR2BGR)   # BA10 == SGRBG -> GRBG
    bgr = cv2.resize(bgr, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    # Gray-world white balance. Raw Bayer skews green (twice the photosites),
    # but clipped pixels must be excluded from the estimate: once a channel
    # saturates it no longer reports scene colour, and including it drags the
    # gains so highlights come out tinted.
    flat = bgr.reshape(-1, 3)
    usable = flat[flat.max(1) < 245]
    if usable.shape[0] < 500:                          # almost everything clipped
        usable = flat
    means = usable.mean(0) + 1e-6
    gains = means.mean() / means
    _wb = gains if _wb is None else 0.9 * _wb + 0.1 * gains

    out = np.clip(bgr.astype(np.float32) * _wb, 0, 255)
    # Near the top of the range, fade toward neutral. Gains applied to an
    # already-clipped pixel can only invent colour, which is what turned blown
    # highlights pink.
    top = bgr.max(2, keepdims=True).astype(np.float32)
    t = np.clip((top - 230.0) / 25.0, 0, 1)
    out = out * (1 - t) + out.mean(2, keepdims=True) * t
    return out.astype(np.uint8)


def capture_loop():
    min_dt = 1.0 / TARGET_FPS
    while True:
        if not os.path.exists(DEV):
            _publish(_offline_frame("%s not present - check the ribbon cable" % DEV),
                     False, "no such device")
            time.sleep(2.0)
            continue

        proc = subprocess.Popen(
            ["v4l2-ctl", "-d", DEV,
             "--set-fmt-video=width=%d,height=%d,pixelformat=BA10" % (W, H),
             "--stream-mmap", "--stream-to=-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
        )
        last_proc, last_tick, count = 0.0, time.time(), 0
        got_any = False
        try:
            while True:
                buf = _read_exact(proc.stdout, FRAME_BYTES)
                if buf is None:
                    break
                got_any = True
                now = time.time()
                if now - last_proc < min_dt:
                    continue                            # drained, but skipped
                last_proc = now

                raw = np.frombuffer(bytes(buf), dtype=np.uint16).reshape(H, W)
                ok, jpg = cv2.imencode(".jpg", _process(raw),
                                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    continue
                count += 1
                fps = count / (now - last_tick) if now > last_tick else 0.0
                if now - last_tick > 3.0:
                    last_tick, count = now, 0
                _publish(jpg.tobytes(), True, "", fps)
        finally:
            err = ""
            try:
                proc.kill()
                err = (proc.stderr.read() or b"").decode(errors="replace").strip()
            except Exception:
                pass
            if not got_any:
                _publish(_offline_frame(err.splitlines()[0] if err else "no frames"),
                         False, err or "no frames")
        time.sleep(1.5)                                 # hiccup -> reopen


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
                body = json.dumps({"online": _state["online"],
                                   "fps": round(_state["fps"], 1),
                                   "error": _state["error"]}).encode()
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
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print("[camera] serving on http://0.0.0.0:%d/" % PORT, flush=True)
    srv.serve_forever()
