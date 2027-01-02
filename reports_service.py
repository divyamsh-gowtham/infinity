#!/usr/bin/env python3
"""Reports storage service. Runs on the HMI Pi, owns the reports database.

The Jetson (inspection) sends results here over the direct Ethernet link; the
Reports page reads them back through the Jetson, which forwards /api/reports/*.

    reports_service.py [--bind 192.168.50.2] [--port 8095] [--data ~/proinspect-data]
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from reports_auth import AdminAuth
from reports_db import ReportsDB

WRITE_OPS = ("create_batch", "close_batch", "upsert_inspection", "fill_unread")
DB = AUTH = None
PEERS = ("192.168.50.1", "127.0.0.1")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, d, code=200):
        b = json.dumps(d).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= 2_000_000:
            return {}
        d = json.loads(self.rfile.read(n).decode())
        return d if isinstance(d, dict) else {}

    def _ok_peer(self):
        if self.client_address[0] in PEERS:
            return True
        self._json({"ok": False, "error": "forbidden"}, 403)
        return False

    def do_GET(self):
        if not self._ok_peer():
            return
        path = self.path.split("?")[0]
        if path == "/health":
            return self._json({"ok": True})
        if path == "/api/reports/auth_status":
            return self._json({"ok": True, "has_password": AUTH.has_password()})
        if path == "/api/reports/batches":
            try:
                return self._json({"ok": True, "batches": DB.list_batches(limit=500)})
            except Exception as exc:
                return self._json({"ok": False, "error": str(exc)}, 503)
        self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        if not self._ok_peer():
            return
        path = self.path.split("?")[0]
        try:
            b = self._body()
        except ValueError:
            return self._json({"ok": False, "error": "bad json"}, 400)
        client = self.headers.get("X-Client") or self.client_address[0]
        try:
            if path == "/rpc":
                op, args = b.get("op"), b.get("args") or {}
                if op == "ping":
                    return self._json({"ok": True})
                if op not in WRITE_OPS:
                    return self._json({"ok": False, "error": "unknown op"}, 400)
                if op == "close_batch":
                    try:
                        getattr(DB, op)(**args)
                    except ValueError:      # replay of an already-closed batch is fine
                        pass
                    return self._json({"ok": True})
                if op == "create_batch":
                    # The Jetson is the only writer. If an older batch is still open here
                    # (e.g. the Jetson restarted mid-run), close it so the new one can start.
                    act = DB.get_active_batch()
                    if act and act["id"] != args.get("batch_id"):
                        DB.close_batch(act["id"], actor_id="auto", ended_at=args.get("started_at"))
                return self._json({"ok": True, "result": getattr(DB, op)(**args)})
            if path == "/api/reports/password/set":
                AUTH.set_initial(str(b.get("new", "")))
                return self._json({"ok": True})
            if path == "/api/reports/password/change":
                if not AUTH.change(str(b.get("old", "")), str(b.get("new", "")), client):
                    return self._json({"ok": False, "error": "Wrong password"}, 403)
                return self._json({"ok": True})
            if path == "/api/reports/delete":
                if not AUTH.has_password():
                    return self._json({"ok": False, "error": "no_password", "need_password": True}, 403)
                if not AUTH.check(str(b.get("password", "")), client):
                    return self._json({"ok": False, "error": "Wrong password"}, 403)
                packs = DB.delete_batch(str(b.get("batch_id", "")), actor_id="admin")
                print("[reports] batch %s deleted (%d packs) from %s" % (b.get("batch_id"), packs, client), flush=True)
                return self._json({"ok": True, "packs": packs})
        except PermissionError as exc:
            return self._json({"ok": False, "error": str(exc)}, 429)
        except (ValueError, TypeError) as exc:
            return self._json({"ok": False, "error": str(exc)}, 400)
        except Exception as exc:
            return self._json({"ok": False, "error": str(exc)}, 503)
        self._json({"ok": False, "error": "not found"}, 404)


def main():
    global DB, AUTH
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="192.168.50.2")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--data", default=str(Path.home() / "proinspect-data"))
    a = ap.parse_args()
    data = Path(a.data).expanduser()
    data.mkdir(parents=True, exist_ok=True)
    DB = ReportsDB(str(data / "proinspect.db"))
    DB.initialize()
    AUTH = AdminAuth(data / "reports_admin.json")
    srv = ThreadingHTTPServer((a.bind, a.port), H)
    print("[reports] serving %s on http://%s:%d/" % (data, a.bind, a.port), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
