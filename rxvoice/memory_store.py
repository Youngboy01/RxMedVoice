"""
memory_store.py
Off-critical-path memory pre-loader and atomic BEGIN IMMEDIATE SQLite store.
Implements Manthan Gupta's Voice Agent Memory architecture:
- Pre-load patient profiles & ontology into RAM before the turn starts (<1 ms lookup).
- Indexed SQLite freshness sync (< 0.5 ms) before clinical safety gates.
- Atomic BEGIN IMMEDIATE refill commit with Pro-DUR 75%/90% early-refill guard.
- Write audit logs off the critical path in a daemon thread.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from .knowledge_graph import PharmacyKG

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_DOB_ORDINAL_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
_DOB_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %b %Y",
)


def normalize_name(name: Optional[str]) -> str:
    """Normalize a caller/patient full name for case-insensitive comparison."""
    if not name or not isinstance(name, str):
        return ""
    cleaned = re.sub(r"[^a-zA-Z\s'-]", " ", name)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def normalize_dob(raw_dob: Optional[str]) -> Optional[str]:
    """Normalize a DOB string (YYYY-MM-DD, MM/DD/YYYY, 'April 12, 1985', etc.) to ISO YYYY-MM-DD."""
    if not raw_dob or not isinstance(raw_dob, str):
        return None
    s = raw_dob.strip()
    if not s:
        return None
    # Strip ordinal suffixes ("12th" -> "12") and commas ("April 12, 1985" -> "April 12 1985")
    s = _DOB_ORDINAL_RE.sub(r"\1", s)
    s = re.sub(r",", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    for fmt in _DOB_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


@dataclass
class PatientContext:
    patient_id: str
    full_name: str
    allergies: str
    dob: str = ""
    prescriptions: List[dict] = field(default_factory=list)


class PharmacyMemoryStore:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or DATA_DIR
        self.db_path = self.data_dir / "pharmacy.db"
        self.patients: Dict[str, PatientContext] = {}
        self.kg: Optional[PharmacyKG] = None
        self.preload_ms: float = 0.0
        self._audit_threads: List[threading.Thread] = []
        self._cache_lock = threading.Lock()
        self._audit_lock = threading.Lock()

    @staticmethod
    def _snapshot_patient(ctx: PatientContext) -> PatientContext:
        """Return an isolated copy of PatientContext so concurrent readers never race with writers."""
        return PatientContext(
            patient_id=ctx.patient_id,
            full_name=ctx.full_name,
            allergies=ctx.allergies,
            dob=ctx.dob,
            prescriptions=[dict(rx) for rx in ctx.prescriptions],
        )

    def preload(self) -> float:
        """Hydrate all patient state and the compiled PharmacyKG off the critical path."""
        t0 = time.perf_counter()

        self.kg = PharmacyKG.load(self.data_dir / "pharmacy_kg.json")

        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        patients: Dict[str, PatientContext] = {}
        for row in cur.execute("SELECT patient_id, full_name, dob, allergies FROM patients"):
            patients[row["patient_id"]] = PatientContext(
                patient_id=row["patient_id"],
                full_name=row["full_name"],
                allergies=row["allergies"],
                dob=row["dob"] or "",
            )

        for row in cur.execute("SELECT * FROM prescriptions"):
            pid = row["patient_id"]
            if pid in patients:
                patients[pid].prescriptions.append(dict(row))

        conn.close()
        with self._cache_lock:
            self.patients = patients
        self.preload_ms = (time.perf_counter() - t0) * 1000.0
        return self.preload_ms

    def get_patient(self, patient_id: str) -> Optional[PatientContext]:
        """O(1) in-memory snapshot lookup on the critical path."""
        with self._cache_lock:
            ctx = self.patients.get(patient_id)
            return self._snapshot_patient(ctx) if ctx is not None else None

    def verify_patient_identity(
        self,
        patient_id: str,
        full_name: Optional[str],
        dob: Optional[str],
    ) -> bool:
        """Verify caller identity via case-insensitive normalized name + normalized ISO DOB."""
        ctx = self.get_patient(patient_id)
        if ctx is None or not ctx.dob:
            return False
        norm_input_name = normalize_name(full_name)
        norm_stored_name = normalize_name(ctx.full_name)
        if not norm_input_name or norm_input_name != norm_stored_name:
            return False
        norm_input_dob = normalize_dob(dob)
        norm_stored_dob = normalize_dob(ctx.dob)
        if not norm_input_dob or not norm_stored_dob:
            return False
        return norm_input_dob == norm_stored_dob

    def refresh_patient(self, patient_id: str) -> Optional[PatientContext]:
        """< 0.5 ms indexed SQLite read updating ctx.allergies, ctx.dob, and ctx.prescriptions."""
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            p_row = cur.execute(
                "SELECT patient_id, full_name, dob, allergies FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            if p_row is None:
                return None

            rx_rows = [
                dict(r)
                for r in cur.execute(
                    "SELECT * FROM prescriptions WHERE patient_id = ?",
                    (patient_id,),
                ).fetchall()
            ]
        finally:
            conn.close()

        ctx = PatientContext(
            patient_id=p_row["patient_id"],
            full_name=p_row["full_name"],
            allergies=p_row["allergies"],
            dob=p_row["dob"] or "",
            prescriptions=rx_rows,
        )
        with self._cache_lock:
            self.patients[patient_id] = ctx
            return self._snapshot_patient(ctx)

    def commit_refill(
        self,
        patient_id: str,
        rx_id: str,
        min_elapsed_ratio: float = 0.75,
    ) -> dict:
        """
        Atomic BEGIN IMMEDIATE SQLite refill commit with Pro-DUR early-refill guard:
        1. Acquire write lock via BEGIN IMMEDIATE (isolation_level=None).
        2. Verify active status, refills_remaining > 0, and days_elapsed >= days_supply * min_elapsed_ratio.
        3. Execute guarded UPDATE + rowcount == 1 + re-SELECT verification before COMMIT.
        4. Sync in-memory cache.
        """
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        in_tx = False
        try:
            cur = conn.cursor()
            cur.execute("PRAGMA busy_timeout = 5000;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("BEGIN IMMEDIATE;")
            in_tx = True

            cur.execute(
                """
                SELECT refills_remaining,
                       status,
                       last_filled,
                       COALESCE(days_supply, 30) AS days_supply,
                       CASE
                           WHEN last_filled IS NULL OR last_filled = '' THEN NULL
                           ELSE (julianday(date('now')) - julianday(last_filled))
                       END AS days_elapsed
                FROM prescriptions
                WHERE rx_id = ? AND patient_id = ?
                """,
                (rx_id, patient_id),
            )
            before = cur.fetchone()
            if not before:
                cur.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "prescription_not_found"}

            before_count = before["refills_remaining"]
            if before["status"] != "active":
                cur.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "prescription_expired"}
            if before_count <= 0:
                cur.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "no_refills_remaining"}

            last_filled = before["last_filled"]
            days_supply = int(before["days_supply"] or 30)
            days_elapsed = before["days_elapsed"]
            min_days = days_supply * float(min_elapsed_ratio)

            if last_filled not in (None, "") and days_elapsed is not None and days_elapsed < min_days:
                try:
                    eligible_date = (
                        date.fromisoformat(str(last_filled))
                        + timedelta(days=math.ceil(min_days))
                    ).isoformat()
                except ValueError:
                    eligible_date = ""
                cur.execute("ROLLBACK;")
                in_tx = False
                return {
                    "ok": False,
                    "reason": "early_refill",
                    "eligible_date": eligible_date,
                }

            cur.execute(
                """
                UPDATE prescriptions
                SET refills_remaining = refills_remaining - 1,
                    last_filled = date('now')
                WHERE rx_id = ?
                  AND patient_id = ?
                  AND status = 'active'
                  AND refills_remaining > 0
                  AND (
                      last_filled IS NULL
                      OR last_filled = ''
                      OR (julianday(date('now')) - julianday(last_filled)) >= (COALESCE(days_supply, 30) * ?)
                  )
                """,
                (rx_id, patient_id, float(min_elapsed_ratio)),
            )
            if cur.rowcount != 1:
                cur.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "db_verification_failed"}

            cur.execute(
                "SELECT * FROM prescriptions WHERE rx_id = ? AND patient_id = ?",
                (rx_id, patient_id),
            )
            after = cur.fetchone()
            if not after or after["refills_remaining"] != before_count - 1:
                cur.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "db_verification_failed"}

            cur.execute("COMMIT;")
            in_tx = False
            after_dict = dict(after)
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            raise
        finally:
            conn.close()

        # Sync in-memory cache via copy-on-write so concurrent readers never observe partial mutations
        with self._cache_lock:
            ctx = self.patients.get(patient_id)
            if ctx is not None:
                updated_rxs = [
                    {
                        **rx,
                        "refills_remaining": after_dict["refills_remaining"],
                        "last_filled": after_dict["last_filled"],
                    }
                    if rx["rx_id"] == rx_id
                    else dict(rx)
                    for rx in ctx.prescriptions
                ]
                self.patients[patient_id] = PatientContext(
                    patient_id=ctx.patient_id,
                    full_name=ctx.full_name,
                    allergies=ctx.allergies,
                    dob=ctx.dob,
                    prescriptions=updated_rxs,
                )

        return {"ok": True, "rx": after_dict}

    def _write_audit_log_sync(self, patient_id: str, rx_id: str, action: str, details: str) -> None:
        """Execute the audit log SQLite insert on a background thread."""
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            conn.execute(
                "INSERT INTO refill_audit_log (rx_id, patient_id, action, details) VALUES (?, ?, ?, ?)",
                (rx_id, patient_id, action, details),
            )
            conn.commit()
        except Exception:
            # Background audit failures must never crash a turn.
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def write_audit_log_async(self, patient_id: str, rx_id: str, action: str, details: str) -> None:
        """Post-turn audit write (runs off the critical path in a daemon thread)."""
        t = threading.Thread(
            target=self._write_audit_log_sync,
            args=(patient_id, rx_id, action, details),
            daemon=True,
        )
        with self._audit_lock:
            self._audit_threads = [th for th in self._audit_threads if th.is_alive()]
            t.start()
            self._audit_threads.append(t)

    def flush_audit_logs(self, timeout: float = 2.0) -> None:
        """Join pending background audit threads and prune finished ones without holding locks across join."""
        with self._audit_lock:
            pending = list(self._audit_threads)
        for t in pending:
            t.join(timeout=timeout)
        with self._audit_lock:
            self._audit_threads = [t for t in self._audit_threads if t.is_alive()]

    def build_stt_keywords(self, patient_id: Optional[str] = None, max_variants: int = 500) -> List[str]:
        """Build a two-tier Gradium STT keyword list from RAM (<1 ms) via PharmacyKG."""
        if self.kg is None:
            return []
        ctx = self.get_patient(patient_id) if patient_id else None
        return self.kg.get_stt_boost_terms(ctx, max_variants=max_variants)
