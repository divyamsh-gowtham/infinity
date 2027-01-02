"""Shared admin password for destructive Reports actions (deleting batches).

Stored as a salted PBKDF2 hash in config/reports_admin.json (never the
password itself). Wrong guesses are rate limited per client.
"""
import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path

ITERATIONS = 200_000
MIN_LENGTH = 4
MAX_FAILS = 5                 # wrong passwords in a row ...
LOCKOUT_SECONDS = 60          # ... lock that client out this long


class AdminAuth:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._fails = {}      # client -> (count, locked_until)

    def has_password(self):
        try:
            d = json.loads(self.path.read_text())
            return bool(d.get("hash") and d.get("salt"))
        except (OSError, ValueError):
            return False

    @staticmethod
    def _hash(password, salt, iterations):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)

    def _write(self, password):
        salt = os.urandom(16)
        data = {"salt": salt.hex(), "iterations": ITERATIONS,
                "hash": self._hash(password, salt, ITERATIONS).hex(), "changed_at": time.time()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(str(tmp), str(self.path))

    def locked_for(self, client):
        with self._lock:
            n, until = self._fails.get(client, (0, 0.0))
            return max(0.0, until - time.time())

    def check(self, password, client=""):
        """True when the password is right. Raises PermissionError while locked out."""
        wait = self.locked_for(client)
        if wait > 0:
            raise PermissionError("Too many wrong passwords. Try again in %d s." % int(wait + 0.5))
        ok = False
        try:
            d = json.loads(self.path.read_text())
            want = bytes.fromhex(d["hash"])
            got = self._hash(str(password or ""), bytes.fromhex(d["salt"]), int(d["iterations"]))
            ok = hmac.compare_digest(want, got)
        except (OSError, ValueError, KeyError):
            ok = False
        with self._lock:
            if ok:
                self._fails.pop(client, None)
            else:
                n, _ = self._fails.get(client, (0, 0.0))
                n += 1
                self._fails[client] = (n, time.time() + LOCKOUT_SECONDS if n >= MAX_FAILS else 0.0)
                if n >= MAX_FAILS:
                    self._fails[client] = (0, time.time() + LOCKOUT_SECONDS)
        return ok

    def set_initial(self, new):
        if self.has_password():
            raise ValueError("A password is already set")
        self._validate(new)
        self._write(new)

    def change(self, old, new, client=""):
        if not self.check(old, client):
            return False
        self._validate(new)
        self._write(new)
        return True

    @staticmethod
    def _validate(new):
        if len(str(new or "")) < MIN_LENGTH:
            raise ValueError("Password must be at least %d characters" % MIN_LENGTH)
