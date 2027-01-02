"""Reports storage on another machine (the HMI Pi), written from the Jetson.

Same write interface as ReportsDB, so ReportsIntegration does not change. Every
write goes into a disk-backed outbox and a background thread delivers it, in
order, to the Pi's reports_service.py. Inspection therefore never waits on the
Pi, and nothing is lost if the Pi or the cable is down: the outbox survives a
restart and drains when the link returns. Only the Jetson writes, so the active
batch is tracked in a small local state file.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


class RemoteReportsDB:
    def __init__(self, base_url, spool_dir, timeout=4.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.dir = Path(spool_dir)
        self.outbox = self.dir / "outbox.jsonl"
        self.state = self.dir / "state.json"
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self.last_error = ""
        self.dir.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._drain, daemon=True, name="reports-outbox").start()

    # ---------------------------------------------------------------- outbox
    def _read_ops(self):
        try:
            return [json.loads(l) for l in self.outbox.read_text().splitlines() if l.strip()]
        except OSError:
            return []

    def _write_ops(self, ops):
        tmp = self.outbox.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(o) + "\n" for o in ops))
        os.replace(str(tmp), str(self.outbox))

    def _enqueue(self, op, args):
        with self._lock:
            with open(self.outbox, "a") as f:
                f.write(json.dumps({"op": op, "args": args}) + "\n")
        self._wake.set()

    def pending(self):
        with self._lock:
            return len(self._read_ops())

    def _post(self, path, body, timeout=None):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read().decode())

    def _drain(self):
        while True:
            self._wake.wait(5.0)
            self._wake.clear()
            while True:
                with self._lock:
                    ops = self._read_ops()
                if not ops:
                    break
                op = ops[0]
                try:
                    self._post("/rpc", op)
                    self.last_error = ""
                except urllib.error.HTTPError as exc:
                    if exc.code < 500:           # the Pi refused this op for good: drop it, keep going
                        print("[reports] Pi rejected %s: %s (dropped)" % (op["op"], exc.read()[:200]), flush=True)
                    else:
                        self.last_error = "Pi error %d" % exc.code
                        break
                except Exception as exc:         # link down / Pi off: keep the op, retry later
                    self.last_error = "Pi unreachable: %s" % exc
                    break
                with self._lock:                 # pop only what was delivered; appends may have happened
                    cur = self._read_ops()
                    self._write_ops(cur[1:])

    # ----------------------------------------------------------------- state
    def _load_state(self):
        try:
            return json.loads(self.state.read_text())
        except (OSError, ValueError):
            return {}

    def _save_state(self, d):
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        os.replace(str(tmp), str(self.state))

    # ------------------------------------------------- ReportsDB write API
    def initialize(self):
        try:
            self._post("/rpc", {"op": "ping", "args": {}})
        except Exception as exc:
            self.last_error = "Pi unreachable: %s" % exc   # not fatal: the outbox will catch up
        self._wake.set()

    def get_active_batch(self):
        return self._load_state().get("active")

    def create_batch(self, product_id, recipe_id, physical_batch_number="",
                     operator_id="", started_at=None, notes=""):
        if not product_id or not recipe_id:
            raise ValueError("product_id and recipe_id are required")
        now = time.time() if started_at is None else float(started_at)
        bid = str(uuid.uuid4())
        self._enqueue("create_batch", dict(
            batch_id=bid, product_id=product_id, recipe_id=recipe_id,
            physical_batch_number=str(physical_batch_number or ""),
            operator_id=str(operator_id or ""), started_at=now, notes=str(notes or "")))
        self._save_state({"active": {"id": bid, "product_id": product_id, "recipe_id": recipe_id}})
        return bid

    def close_batch(self, batch_id, actor_id="", ended_at=None):
        self._enqueue("close_batch", dict(
            batch_id=batch_id, actor_id=str(actor_id or ""),
            ended_at=time.time() if ended_at is None else float(ended_at)))
        st = self._load_state()
        if (st.get("active") or {}).get("id") == batch_id:
            self._save_state({})

    def fill_unread(self, batch_id, count, inspected_at=None):
        self._enqueue("fill_unread", dict(
            batch_id=batch_id, count=int(count),
            inspected_at=time.time() if inspected_at is None else float(inspected_at)))
        return 0

    def upsert_inspection(self, batch_id, pack_number, verdict, product_id, recipe_id, **kw):
        self._enqueue("upsert_inspection", dict(
            batch_id=batch_id, pack_number=int(pack_number), verdict=verdict,
            product_id=product_id, recipe_id=recipe_id, **kw))
        return 0

    # ------------------------------------------------- read/admin proxying
    def proxy(self, method, path, body=None, client=""):
        """Forward a /api/reports/* request to the Pi. Returns (status, dict)."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json", "X-Client": client})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode())
            except ValueError:
                return exc.code, {"ok": False, "error": "Pi error %d" % exc.code}
        except Exception as exc:
            return 503, {"ok": False, "error": "Reports storage (Pi) unreachable: %s" % exc}
