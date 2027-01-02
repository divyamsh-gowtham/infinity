"""Explicit Reports lifecycle and persistence adapter.

This module does not decide inspection verdicts. The caller supplies the
already-computed verdict and evidence. No database is opened on import.
"""
import threading
import time

from reports_db import ReportsDB


class ReportsIntegration:
    """Manage one active Reports batch and accepted pack results."""

    def __init__(self, database_path, db=None):
        # db: any object with ReportsDB's write interface (e.g. the Pi-backed one).
        self.db = db if db is not None else ReportsDB(database_path)
        self._lock = threading.RLock()
        self._batch_id = None
        self._product_id = None
        self._recipe_id = None
        self._initialized = False

    @property
    def active_batch_id(self):
        with self._lock:
            return self._batch_id

    def initialize(self):
        """Explicitly initialize/validate the configured database schema."""
        with self._lock:
            self.db.initialize()
            active = self.db.get_active_batch()
            if active is not None:
                self._batch_id = active["id"]
                self._product_id = active["product_id"]
                self._recipe_id = active["recipe_id"]
            self._initialized = True

    def _require_initialized(self):
        if not self._initialized:
            raise RuntimeError("ReportsIntegration.initialize() must be called first")

    def start_batch(self, product_id, recipe_id, physical_batch_number="",
                    operator_id="", started_at=None):
        """Idempotent for the same active product/recipe; otherwise rotate batch."""
        if not product_id or not recipe_id:
            raise ValueError("product_id and recipe_id are required")
        now = time.time() if started_at is None else float(started_at)

        with self._lock:
            self._require_initialized()
            if (self._batch_id is not None
                    and self._product_id == product_id
                    and self._recipe_id == recipe_id):
                return self._batch_id

            # Close the old batch before creating the new one. If closing fails,
            # do not create another batch or change the in-memory active ID.
            if self._batch_id is not None:
                self.db.close_batch(self._batch_id, actor_id=operator_id,
                                    ended_at=now)

            self._batch_id = None
            self._product_id = None
            self._recipe_id = None

            new_id = self.db.create_batch(
                product_id=product_id,
                recipe_id=recipe_id,
                physical_batch_number=physical_batch_number,
                operator_id=operator_id,
                started_at=now,
            )
            self._batch_id = new_id
            self._product_id = product_id
            self._recipe_id = recipe_id
            return new_id

    def record_accepted_result(self, pack_number, verdict, product_id,
                               recipe_id, inspected_at=None,
                               expected_fields=None, actual_fields=None,
                               ocr_text="", confidence=None,
                               rejection_reason="", evidence="", engine="",
                               duration_ms=None, image_path=""):
        """Persist an already-accepted result; never computes pass/fail itself."""
        with self._lock:
            self._require_initialized()
            if self._batch_id is None:
                raise RuntimeError("No active Reports batch")
            if product_id != self._product_id or recipe_id != self._recipe_id:
                raise ValueError("Result product/recipe does not match active Reports batch")

            return self.db.upsert_inspection(
                batch_id=self._batch_id,
                pack_number=pack_number,
                verdict=verdict,
                product_id=product_id,
                recipe_id=recipe_id,
                inspected_at=inspected_at,
                expected_fields=expected_fields,
                actual_fields=actual_fields,
                ocr_text=ocr_text,
                confidence=confidence,
                rejection_reason=rejection_reason,
                evidence=evidence,
                engine=engine,
                duration_ms=duration_ms,
                image_path=image_path,
            )

    def fill_unread(self, count, at=None):
        """Mark packs counted but never read in the active batch as 'not read'."""
        with self._lock:
            self._require_initialized()
            if self._batch_id is None or not count:
                return 0
            return self.db.fill_unread(self._batch_id, int(count), at)

    def close_batch(self, actor_id="", ended_at=None):
        with self._lock:
            self._require_initialized()
            if self._batch_id is None:
                return False
            batch_id = self._batch_id
            self.db.close_batch(batch_id, actor_id=actor_id, ended_at=ended_at)
            self._batch_id = None
            self._product_id = None
            self._recipe_id = None
            return True
