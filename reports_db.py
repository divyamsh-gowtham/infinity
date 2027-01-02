"""Standalone SQLite persistence for PROINSPECT reporting.

This module is intentionally independent of counter_service.py.
The caller supplies already-computed inspection verdicts; this module
does not perform or change OCR, counting, or pass/fail decisions.
"""
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path


SCHEMA_VERSION = 1


class ReportsDB:
    def __init__(self, path, timeout=5.0):
        self.path = Path(path)
        self.timeout = float(timeout)

    def _connect(self):
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=self.timeout)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self):
        """Create or validate the schema in one explicit transaction."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            statements = [
                """CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS production_batches (
                    id TEXT PRIMARY KEY,
                    physical_batch_number TEXT NOT NULL DEFAULT '',
                    product_id TEXT NOT NULL,
                    recipe_id TEXT NOT NULL,
                    operator_id TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    status TEXT NOT NULL CHECK (
                        status IN ('active', 'closed', 'archived')
                    ),
                    notes TEXT NOT NULL DEFAULT ''
                )""",
                """CREATE UNIQUE INDEX IF NOT EXISTS one_active_batch
                    ON production_batches(status)
                    WHERE status = 'active'""",
                """CREATE TABLE IF NOT EXISTS pack_inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL REFERENCES production_batches(id),
                    pack_number INTEGER NOT NULL CHECK (pack_number >= 0),
                    inspected_at REAL NOT NULL,
                    verdict TEXT NOT NULL CHECK (
                        verdict IN ('pass', 'fail', 'none')
                    ),
                    product_id TEXT NOT NULL,
                    recipe_id TEXT NOT NULL,
                    expected_fields TEXT NOT NULL DEFAULT '{}',
                    actual_fields TEXT NOT NULL DEFAULT '{}',
                    ocr_text TEXT NOT NULL DEFAULT '',
                    confidence REAL,
                    rejection_reason TEXT NOT NULL DEFAULT '',
                    evidence TEXT NOT NULL DEFAULT '',
                    engine TEXT NOT NULL DEFAULT '',
                    duration_ms INTEGER,
                    image_path TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    UNIQUE(batch_id, pack_number)
                )""",
                """CREATE INDEX IF NOT EXISTS inspection_time_idx
                    ON pack_inspections(inspected_at)""",
                """CREATE INDEX IF NOT EXISTS inspection_verdict_idx
                    ON pack_inspections(verdict)""",
                """CREATE TABLE IF NOT EXISTS deleted_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    deleted_at REAL NOT NULL,
                    batch_id TEXT NOT NULL,
                    physical_batch_number TEXT NOT NULL DEFAULT '',
                    product_id TEXT NOT NULL DEFAULT '',
                    packs INTEGER NOT NULL DEFAULT 0,
                    actor_id TEXT NOT NULL DEFAULT ''
                )""",
                """CREATE TABLE IF NOT EXISTS inspection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT REFERENCES production_batches(id),
                    event_at REAL NOT NULL,
                    actor_id TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '{}'
                )""",
            ]
            for statement in statements:
                conn.execute(statement)

            versions = conn.execute(
                "SELECT version FROM schema_version"
            ).fetchall()
            if not versions:
                conn.execute(
                    "INSERT INTO schema_version(version) VALUES (?)",
                    (SCHEMA_VERSION,),
                )
            elif len(versions) != 1 or versions[0]["version"] != SCHEMA_VERSION:
                raise RuntimeError("Unsupported Reports database schema version")

            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def create_batch(self, product_id, recipe_id, physical_batch_number="",
                     operator_id="", started_at=None, notes="", batch_id=None):
        """batch_id lets a remote caller pick the id so a replayed call is idempotent."""
        if not product_id or not recipe_id:
            raise ValueError("product_id and recipe_id are required")
        now = time.time() if started_at is None else float(started_at)
        batch_id = str(batch_id) if batch_id else str(uuid.uuid4())
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM production_batches WHERE id=?",
                            (batch_id,)).fetchone():
                conn.rollback()
                return batch_id
            active = conn.execute(
                "SELECT id FROM production_batches WHERE status='active'"
            ).fetchone()
            if active:
                raise RuntimeError("An active production batch already exists")
            conn.execute("""
                INSERT INTO production_batches
                (id, physical_batch_number, product_id, recipe_id, operator_id,
                 started_at, status, notes)
                VALUES (?, ?, ?, ?, ?, ?, 'active', ?)
            """, (batch_id, str(physical_batch_number or ""), product_id,
                  recipe_id, str(operator_id or ""), now, str(notes or "")))
            self._event(conn, batch_id, operator_id, "batch_created", {
                "product_id": product_id, "recipe_id": recipe_id
            }, now)
            conn.commit()
            return batch_id
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _event(conn, batch_id, actor_id, action, details, event_at=None):
        conn.execute("""
            INSERT INTO inspection_events
            (batch_id, event_at, actor_id, action, details)
            VALUES (?, ?, ?, ?, ?)
        """, (batch_id, time.time() if event_at is None else float(event_at),
              str(actor_id or ""), action,
              json.dumps(details or {}, ensure_ascii=False, sort_keys=True)))

    def close_batch(self, batch_id, actor_id="", ended_at=None):
        now = time.time() if ended_at is None else float(ended_at)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("""
                UPDATE production_batches
                SET status='closed', ended_at=?
                WHERE id=? AND status='active'
            """, (now, batch_id))
            if cur.rowcount != 1:
                raise ValueError("Batch not found or is not active")
            self._event(conn, batch_id, actor_id, "batch_closed", {}, now)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def upsert_inspection(self, batch_id, pack_number, verdict, product_id,
                          recipe_id, inspected_at=None, expected_fields=None,
                          actual_fields=None, ocr_text="", confidence=None,
                          rejection_reason="", evidence="", engine="",
                          duration_ms=None, image_path=""):
        if verdict not in ("pass", "fail", "none"):
            raise ValueError("Invalid inspection verdict")
        if int(pack_number) < 0:
            raise ValueError("pack_number must be non-negative")
        now = time.time() if inspected_at is None else float(inspected_at)
        expected_json = json.dumps(expected_fields or {}, ensure_ascii=False,
                                   sort_keys=True)
        actual_json = json.dumps(actual_fields or {}, ensure_ascii=False,
                                 sort_keys=True)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            batch = conn.execute("""
                SELECT product_id, recipe_id, status
                FROM production_batches WHERE id=?
            """, (batch_id,)).fetchone()
            if batch is None:
                raise ValueError("Unknown batch")
            if batch["status"] != "active":
                raise ValueError("Cannot add inspections to a closed batch")
            if batch["product_id"] != product_id or batch["recipe_id"] != recipe_id:
                raise ValueError("Inspection product/recipe does not match batch")
            conn.execute("""
                INSERT INTO pack_inspections (
                    batch_id, pack_number, inspected_at, verdict, product_id,
                    recipe_id, expected_fields, actual_fields, ocr_text,
                    confidence, rejection_reason, evidence, engine, duration_ms,
                    image_path, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, pack_number) DO UPDATE SET
                    inspected_at=excluded.inspected_at,
                    verdict=excluded.verdict,
                    expected_fields=excluded.expected_fields,
                    actual_fields=excluded.actual_fields,
                    ocr_text=excluded.ocr_text,
                    confidence=excluded.confidence,
                    rejection_reason=excluded.rejection_reason,
                    evidence=excluded.evidence,
                    engine=excluded.engine,
                    duration_ms=excluded.duration_ms,
                    image_path=excluded.image_path,
                    updated_at=excluded.updated_at
            """, (batch_id, int(pack_number), now, verdict, product_id,
                  recipe_id, expected_json, actual_json, str(ocr_text or ""),
                  confidence, str(rejection_reason or ""), str(evidence or ""),
                  str(engine or ""), duration_ms, str(image_path or ""), time.time()))
            row = conn.execute("""
                SELECT id FROM pack_inspections
                WHERE batch_id=? AND pack_number=?
            """, (batch_id, int(pack_number))).fetchone()
            self._event(conn, batch_id, "", "inspection_upserted", {
                "pack_number": int(pack_number), "verdict": verdict
            }, now)
            conn.commit()
            return row["id"]
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def fill_unread(self, batch_id, count, inspected_at=None):
        """
        Record every pack 1..count that has no result as verdict 'none' (counted
        by the camera, never read). Packs that already have a result are left
        alone, so it is safe to call more than once. Returns how many were added.
        """
        count = max(0, min(int(count or 0), 1_000_000))
        now = time.time() if inspected_at is None else float(inspected_at)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            b = conn.execute("SELECT product_id, recipe_id FROM production_batches WHERE id=?",
                             (batch_id,)).fetchone()
            if b is None:
                raise ValueError("Unknown batch")
            before = conn.total_changes
            conn.executemany("""
                INSERT OR IGNORE INTO pack_inspections
                (batch_id, pack_number, inspected_at, verdict, product_id, recipe_id,
                 rejection_reason, evidence, updated_at)
                VALUES (?, ?, ?, 'none', ?, ?, 'Not read',
                        'Counted by the camera but no result was read for this pack', ?)
            """, [(batch_id, n, now, b["product_id"], b["recipe_id"], now)
                  for n in range(1, count + 1)])
            added = conn.total_changes - before
            if added:
                self._event(conn, batch_id, "", "unread_packs_recorded",
                            {"count": added, "pack_total": count}, now)
            conn.commit()
            return added
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_active_batch(self):
        """Return the single active batch, or None if no batch is active."""
        conn = self._connect()
        try:
            row = conn.execute("""
                SELECT * FROM production_batches
                WHERE status='active'
                LIMIT 1
            """).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_batches(self, limit=100):
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute("""
                SELECT b.*,
                    COUNT(i.id) AS inspected_packs,
                    SUM(CASE WHEN i.verdict='pass' THEN 1 ELSE 0 END) AS passed,
                    SUM(CASE WHEN i.verdict='fail' THEN 1 ELSE 0 END) AS failed,
                    SUM(CASE WHEN i.verdict='none' THEN 1 ELSE 0 END) AS not_read
                FROM production_batches b
                LEFT JOIN pack_inspections i ON i.batch_id=b.id
                GROUP BY b.id
                ORDER BY b.started_at DESC LIMIT ?
            """, (max(1, min(int(limit), 1000)),))]
        finally:
            conn.close()

    def list_inspections(self, batch_id, limit=1000):
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute("""
                SELECT * FROM pack_inspections
                WHERE batch_id=? ORDER BY pack_number LIMIT ?
            """, (batch_id, max(1, min(int(limit), 10000))))]
        finally:
            conn.close()

    def audit_events(self, batch_id):
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute("""
                SELECT * FROM inspection_events
                WHERE batch_id=? ORDER BY id
            """, (batch_id,))]
        finally:
            conn.close()

    def archive_batch(self, batch_id, actor_id=""):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("""
                UPDATE production_batches SET status='archived'
                WHERE id=? AND status='closed'
            """, (batch_id,))
            if cur.rowcount != 1:
                raise ValueError("Only a closed batch can be archived")
            self._event(conn, batch_id, actor_id, "batch_archived", {})
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_batch(self, batch_id, actor_id=""):
        """Permanently remove a finished batch with its packs and events.

        The active batch cannot be deleted. A one-line record of the deletion
        (who, when, how many packs) is kept in deleted_batches.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM production_batches WHERE id=?",
                               (batch_id,)).fetchone()
            if row is None:
                raise ValueError("Batch not found")
            if row["status"] == "active":
                raise ValueError("The running batch cannot be deleted. Stop the run first.")
            packs = conn.execute("SELECT COUNT(*) FROM pack_inspections WHERE batch_id=?",
                                 (batch_id,)).fetchone()[0]
            conn.execute("DELETE FROM pack_inspections WHERE batch_id=?", (batch_id,))
            conn.execute("DELETE FROM inspection_events WHERE batch_id=?", (batch_id,))
            conn.execute("DELETE FROM production_batches WHERE id=?", (batch_id,))
            conn.execute("""INSERT INTO deleted_batches
                (deleted_at, batch_id, physical_batch_number, product_id, packs, actor_id)
                VALUES (?,?,?,?,?,?)""",
                (time.time(), batch_id, row["physical_batch_number"], row["product_id"],
                 packs, actor_id))
            conn.commit()
            return packs
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
