#!/usr/bin/env python3
"""Tiny frame viewer, localhost only: shows the camera service's latest frame.

    python3 scripts/frame_viewer.py [--port 8090] [--camera http://127.0.0.1:8080]

From another PC use an SSH tunnel:  ssh -L 8090:localhost:8090 jark@<jetson>
then open http://localhost:8090/ . Read-only: it only fetches images.
"""
import argparse, http.server, urllib.request

PAGE = b"""<!doctype html><meta charset=utf-8><title>Frame viewer</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui;display:flex;flex-direction:column;height:100vh}
#bar{display:flex;gap:8px;align-items:center;padding:8px 12px;background:#1c1c1c;flex-wrap:wrap}
button,select{background:#333;color:#eee;border:1px solid #555;border-radius:6px;padding:6px 12px;font:inherit}
#wrap{flex:1;overflow:auto;display:flex;justify-content:center;align-items:flex-start}
img{display:block;max-width:100%;max-height:calc(100vh - 56px);object-fit:contain}
img.full{max-width:none;max-height:none}
#info{margin-left:auto;color:#999}
</style>
<div id=bar>
<button id=pause>Pause</button>
<select id=src><option value=frame.jpg>Full frame</option><option value=snapshot.jpg>Panel view</option><option value=ocr/frame.jpg>Last read (boxes)</option><option value=ocr/pack.jpg>Last pack (raw)</option></select>
<button id=zoom>100%</button><a id=save download=frame.jpg><button>Save</button></a>
<span id=info></span></div>
<div id=wrap><img id=im></div>
<script>
var im=document.getElementById('im'),paused=false,busy=false,n=0;
function tick(){if(paused||busy)return;busy=true;var s=document.getElementById('src').value;
var u='/img/'+s+'?t='+Date.now(),t=new Image();
t.onload=function(){im.src=u;document.getElementById('save').href=u;
document.getElementById('info').textContent=t.naturalWidth+'x'+t.naturalHeight+'  #'+(++n);busy=false};
t.onerror=function(){document.getElementById('info').textContent='no image';busy=false};t.src=u}
setInterval(tick,500);tick();
pause.onclick=function(){paused=!paused;pause.textContent=paused?'Resume':'Pause'};
zoom.onclick=function(){im.classList.toggle('full');zoom.textContent=im.classList.contains('full')?'Fit':'100%'};
</script>"""

ALLOWED = ("frame.jpg", "snapshot.jpg", "ocr/frame.jpg", "ocr/pack.jpg")

class H(http.server.BaseHTTPRequestHandler):
    cam = "http://127.0.0.1:8080"
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body, ctype = PAGE, "text/html"
        elif path.startswith("/img/") and path[5:] in ALLOWED:
            try:
                with urllib.request.urlopen(self.cam + "/" + path[5:], timeout=5) as r:
                    body, ctype = r.read(), r.headers.get("Content-Type", "image/jpeg")
            except Exception:
                self.send_error(502, "camera service not reachable"); return
        else:
            self.send_error(404); return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to share on the network")
    ap.add_argument("--camera", default="http://127.0.0.1:8080")
    a = ap.parse_args()
    H.cam = a.camera.rstrip("/")
    http.server.ThreadingHTTPServer((a.host, a.port), H).serve_forever()
