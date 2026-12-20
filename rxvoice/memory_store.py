"""
memory_store.py
Off-critical-path memory pre-loader, bounded opaque call auth registry,
single-snapshot OCC SQLite store, durable refill_requests + PMS callback
state machine, and Windows-safe lazy audit worker.
"""

from __future__ import annotations

import hashlib
import json
import queue
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from .knowledge_graph import PharmacyKG

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_SCHEMA_VERSION = 2
_VALID_RX_STATUSES = frozenset({"active", "expired", "held", "discontinued", "cancelled"})
_VALID_REQUEST_STATES = frozenset({"pending", "accepted", "uncertain", "filled", "rejected", "cancelled"})
_LEGAL_REQUEST_TRANSITIONS: Dict[str, frozenset] = {
    "pending": frozenset({"accepted", "rejected", "cancelled", "uncertain"}),
    "accepted": frozenset({"filled", "rejected", "cancelled", "uncertain"}),
    "uncertain": frozenset({"accepted", "filled", "rejected", "cancelled"}),
    "filled": frozenset(),
    "rejected": frozenset(),
    "cancelled": frozenset(),
}

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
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

_MAX_AUTH_RECORDS = 4096
_MAX_AUTH_FAILURE_KEYS = 4096
_AUDIT_QUEUE_MAXSIZE = 1024
_AUDIT_BATCH_SIZE = 32


class StoreBusyError(RuntimeError):
    """Raised when SQLite experiences transient SQLITE_BUSY / SQLITE_LOCKED contention."""


def _is_sqlite_busy_or_locked(exc: sqlite3.OperationalError) -> bool:
    errcode = getattr(exc, "sqlite_errorcode", None)
    if errcode is not None:
        return (errcode & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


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
    s = _DOB_ORDINAL_RE.sub(r"\1", s)
    s = re.sub(r",", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    for fmt in _DOB_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def compute_identity_digest(full_name: str, dob: str) -> str:
    """Deterministic SHA-256 identity digest over normalized full_name and DOB."""
    norm_n = normalize_name(full_name)
    norm_d = normalize_dob(dob) or str(dob or "").strip()
    return hashlib.sha256(f"{norm_n}|{norm_d}".encode("utf-8")).hexdigest()


def _strict_sig_reviewed_flag(rx_row: Mapping[str, Any]) -> Optional[bool]:
    if "sig_reviewed" not in rx_row:
        return None
    raw = rx_row["sig_reviewed"]
    return (type(raw) is int and raw == 1) or (raw is True)


def _normalize_rx_row(row: sqlite3.Row | Mapping[str, Any]) -> dict:
    d = dict(row)
    if "sig_reviewed" in d:
        d["sig_reviewed"] = _strict_sig_reviewed_flag(d)
    return d


def compute_profile_digest(
    p_row: Mapping[str, Any],
    rx_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Compute deterministic SHA-256 digest over patient + all prescription fields for C7 OCC."""
    rx_canon = []
    for rx in sorted(rx_rows, key=lambda r: str(r["rx_id"])):
        sig_rev = _strict_sig_reviewed_flag(rx)
        rx_canon.append([
            str(rx["rx_id"]),
            str(rx["drug_name"]),
            str(rx["strength"]),
            str(rx["sig"]),
            int(rx["refills_remaining"]) if isinstance(rx["refills_remaining"], int) else str(rx["refills_remaining"]),
            str(rx["status"]),
            str(rx["last_filled"]) if rx["last_filled"] is not None else "",
            rx["days_supply"] if isinstance(rx["days_supply"], int) else str(rx["days_supply"]),
            sig_rev,
            rx.get("expires_on"),
            rx.get("product_code"),
            rx.get("route"),
        ])
    payload = {
        "patient_id": str(p_row["patient_id"]),
        "full_name": str(p_row["full_name"]),
        "dob": str(p_row["dob"] or ""),
        "allergies": str(p_row["allergies"]),
        "profile_rev": int(p_row["profile_rev"]) if "profile_rev" in p_row and p_row["profile_rev"] is not None else 1,
        "prescriptions": rx_canon,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _resolve_min_elapsed_pct(
    min_elapsed_pct: Optional[int],
    min_elapsed_ratio: Optional[float],
) -> int:
    """Enforce exact integer Pro-DUR percentage (75 or 90) with strict type check (H3)."""
    if min_elapsed_pct is not None:
        if type(min_elapsed_pct) is not int or not (0 <= min_elapsed_pct <= 100):
            raise ValueError(f"min_elapsed_pct must be an exact int in 0..100, got {min_elapsed_pct!r}")
        return min_elapsed_pct
    if min_elapsed_ratio is not None:
        if isinstance(min_elapsed_ratio, bool) or not isinstance(min_elapsed_ratio, (int, float)):
            raise ValueError(f"Invalid min_elapsed_ratio: {min_elapsed_ratio!r}")
        if min_elapsed_ratio == 0.75:
            return 75
        if min_elapsed_ratio == 0.90:
            return 90
        raise ValueError(f"Unsupported min_elapsed_ratio {min_elapsed_ratio!r}; pass exact integer min_elapsed_pct")
    return 75


@dataclass
class PatientContext:
    patient_id: str
    full_name: str
    allergies: str
    dob: str = ""
    prescriptions: List[dict] = field(default_factory=list)
    profile_rev: int = 1
    profile_digest: str = ""
    identity_digest: str = ""
    db_rev: int = 0


@dataclass(frozen=True)
class AuthRecord:
    call_id: str
    patient_id: str
    identity_digest: str
    scope: str
    expires_at_mono: float


class PharmacyMemoryStore:
    def __init__(
        self,
        data_dir: Optional[Path] = None,
        db_path: Optional[Path] = None,
        kg: Optional[PharmacyKG] = None,
        pharmacy_tz: str = "UTC",
        allow_empty_last_filled: bool = True,
        max_patients: int = 1000,
    ):
        if not pharmacy_tz or not isinstance(pharmacy_tz, str):
            raise ValueError("pharmacy_tz must be a valid IANA timezone string")
        try:
            self._tz = ZoneInfo(pharmacy_tz)
        except Exception as exc:
            raise ValueError(f"Invalid pharmacy_tz {pharmacy_tz!r}: {exc}") from exc
        self.pharmacy_tz: str = pharmacy_tz
        self.allow_empty_last_filled: bool = bool(allow_empty_last_filled)
        self.max_patients: int = max(1, int(max_patients))

        self.data_dir: Path = Path(data_dir) if data_dir is not None else Path(DATA_DIR)
        self._db_path: Path = Path(db_path) if db_path is not None else (self.data_dir / "pharmacy.db")
        self.patients: OrderedDict[str, PatientContext] = OrderedDict()
        self._cache_versions: Dict[str, Tuple[int, int]] = {}  # (db_rev, is_tombstone)
        self._evicted_rev_floor: int = 0

        self.kg: Optional[PharmacyKG] = kg
        self.preload_ms: float = 0.0
        self._cache_lock = threading.Lock()
        self._schema_lock = threading.Lock()

        # Server-side bounded LRU auth registry & non-DoS failure throttle (C6)
        self._auth_lock = threading.Lock()
        self._auth_records: OrderedDict[str, AuthRecord] = OrderedDict()
        self._auth_failures: OrderedDict[str, List[float]] = OrderedDict()

        # Windows-safe lazy zero-idle-handle bounded audit worker (H4)
        self._audit_lock = threading.Lock()
        self._audit_queue: Optional[queue.Queue] = None
        self._audit_worker: Optional[threading.Thread] = None
        self._audit_stop = threading.Event()
        self.audit_write_failures: int = 0
        self.audit_dropped_count: int = 0

    @property
    def db_path(self) -> Path:
        """Immutably bound SQLite database path for this store instance (M4)."""
        return self._db_path

    def __enter__(self) -> PharmacyMemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _business_date(self) -> date:
        return datetime.now(self._tz).date()

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        """Idempotently ensure Cluster 3 schema tables, columns, indexes, and CRUD triggers."""
        uv = conn.execute("PRAGMA user_version;").fetchone()[0]
        if uv >= _SCHEMA_VERSION:
            return
        with self._schema_lock:
            uv = conn.execute("PRAGMA user_version;").fetchone()[0]
            if uv >= _SCHEMA_VERSION:
                return
            has_patients = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='patients'"
            ).fetchone()
            if not has_patients:
                return

            in_tx = False
            try:
                conn.execute("BEGIN IMMEDIATE;")
                in_tx = True
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS db_meta (key TEXT PRIMARY KEY, val INTEGER NOT NULL);"
                )
                conn.execute("INSERT OR IGNORE INTO db_meta (key, val) VALUES ('rev', 1);")

                p_cols = {r[1] for r in conn.execute("PRAGMA table_info(patients);").fetchall()}
                if "profile_rev" not in p_cols:
                    conn.execute("ALTER TABLE patients ADD COLUMN profile_rev INTEGER NOT NULL DEFAULT 1;")

                rx_cols = {r[1] for r in conn.execute("PRAGMA table_info(prescriptions);").fetchall()}
                if "sig_reviewed" not in rx_cols:
                    conn.execute(
                        "ALTER TABLE prescriptions ADD COLUMN sig_reviewed INTEGER NOT NULL DEFAULT 0 CHECK(sig_reviewed IN (0, 1));"
                    )
                if "expires_on" not in rx_cols:
                    conn.execute("ALTER TABLE prescriptions ADD COLUMN expires_on TEXT;")
                if "product_code" not in rx_cols:
                    conn.execute("ALTER TABLE prescriptions ADD COLUMN product_code TEXT;")
                if "route" not in rx_cols:
                    conn.execute("ALTER TABLE prescriptions ADD COLUMN route TEXT;")

                a_cols = {r[1] for r in conn.execute("PRAGMA table_info(refill_audit_log);").fetchall()}
                if "event_id" not in a_cols:
                    conn.execute("ALTER TABLE refill_audit_log ADD COLUMN event_id TEXT;")
                if "payload_sha256" not in a_cols:
                    conn.execute("ALTER TABLE refill_audit_log ADD COLUMN payload_sha256 TEXT;")
                if "outbox_status" not in a_cols:
                    conn.execute(
                        "ALTER TABLE refill_audit_log ADD COLUMN outbox_status TEXT NOT NULL DEFAULT 'recorded';"
                    )
                if "created_at_utc" not in a_cols:
                    conn.execute(
                        "ALTER TABLE refill_audit_log ADD COLUMN created_at_utc TEXT NOT NULL DEFAULT '';"
                    )

                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_refill_audit_event_id
                    ON refill_audit_log(event_id)
                    WHERE event_id IS NOT NULL;
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS refill_requests (
                        request_key TEXT PRIMARY KEY,
                        patient_id TEXT NOT NULL,
                        rx_id TEXT NOT NULL,
                        product_fingerprint TEXT NOT NULL,
                        profile_digest TEXT NOT NULL,
                        kg_version_sha256 TEXT NOT NULL,
                        state TEXT NOT NULL CHECK(state IN ('pending','accepted','uncertain','filled','rejected','cancelled')),
                        last_event_seq INTEGER NOT NULL DEFAULT 0,
                        created_at_utc TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL,
                        FOREIGN KEY(patient_id) REFERENCES patients(patient_id),
                        FOREIGN KEY(rx_id) REFERENCES prescriptions(rx_id)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_refill_request
                    ON refill_requests(patient_id, rx_id)
                    WHERE state IN ('pending', 'accepted', 'uncertain');
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_prescriptions_patient_status
                    ON prescriptions(patient_id, status);
                    """
                )

                # Complete CRUD triggers bumping db_meta.val and affected patient profile_rev (C7, M4)
                for trigger_sql in (
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_patients_ai AFTER INSERT ON patients
                    BEGIN
                        UPDATE db_meta SET val = val + 1 WHERE key = 'rev';
                        UPDATE patients SET profile_rev = (SELECT val FROM db_meta WHERE key = 'rev')
                        WHERE patient_id = NEW.patient_id;
                    END;
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_patients_au AFTER UPDATE ON patients
                    WHEN NEW.profile_rev = OLD.profile_rev
                    BEGIN
                        UPDATE db_meta SET val = val + 1 WHERE key = 'rev';
                        UPDATE patients SET profile_rev = (SELECT val FROM db_meta WHERE key = 'rev')
                        WHERE patient_id = NEW.patient_id;
                    END;
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_patients_ad AFTER DELETE ON patients
                    BEGIN
                        UPDATE db_meta SET val = val + 1 WHERE key = 'rev';
                    END;
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_rx_ai AFTER INSERT ON prescriptions
                    BEGIN
                        UPDATE db_meta SET val = val + 1 WHERE key = 'rev';
                        UPDATE patients SET profile_rev = (SELECT val FROM db_meta WHERE key = 'rev')
                        WHERE patient_id = NEW.patient_id;
                    END;
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_rx_au AFTER UPDATE ON prescriptions
                    BEGIN
                        UPDATE db_meta SET val = val + 1 WHERE key = 'rev';
                        UPDATE patients SET profile_rev = (SELECT val FROM db_meta WHERE key = 'rev')
                        WHERE patient_id IN (OLD.patient_id, NEW.patient_id);
                    END;
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_rx_ad AFTER DELETE ON prescriptions
                    BEGIN
                        UPDATE db_meta SET val = val + 1 WHERE key = 'rev';
                        UPDATE patients SET profile_rev = (SELECT val FROM db_meta WHERE key = 'rev')
                        WHERE patient_id = OLD.patient_id;
                    END;
                    """,
                ):
                    conn.execute(trigger_sql)
                conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION};")
                conn.execute("COMMIT;")
                in_tx = False
            except Exception:
                if in_tx:
                    try:
                        conn.execute("ROLLBACK;")
                    except Exception:
                        pass
                raise

    def _connect(
        self,
        *,
        busy_timeout_ms: int = 1000,
        ensure_schema: bool = True,
    ) -> sqlite3.Connection:
        """Open a centralized SQLite connection with FK enforcement and bounded busy timeout (M4)."""
        conn = sqlite3.connect(
            self._db_path,
            timeout=max(0.1, busy_timeout_ms / 1000.0),
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)};")
            if ensure_schema:
                self._ensure_schema(conn)
        except sqlite3.OperationalError as exc:
            conn.close()
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy: {exc}") from exc
            raise
        except Exception:
            conn.close()
            raise
        return conn

    @staticmethod
    def _snapshot_patient(ctx: PatientContext) -> PatientContext:
        """Return an isolated copy of PatientContext so concurrent readers never race with writers."""
        return PatientContext(
            patient_id=ctx.patient_id,
            full_name=ctx.full_name,
            allergies=ctx.allergies,
            dob=ctx.dob,
            prescriptions=[dict(rx) for rx in ctx.prescriptions],
            profile_rev=ctx.profile_rev,
            profile_digest=ctx.profile_digest,
            identity_digest=ctx.identity_digest,
            db_rev=ctx.db_rev,
        )

    def _publish_cache_entry(
        self,
        patient_id: str,
        db_rev: int,
        ctx: Optional[PatientContext],
    ) -> None:
        """Compare-and-publish under _cache_lock using lexicographic (db_rev, is_tombstone) ordering (M4)."""
        is_tombstone = 1 if ctx is None else 0
        new_ver = (db_rev, is_tombstone)
        with self._cache_lock:
            cur_ver = self._cache_versions.get(patient_id, (self._evicted_rev_floor, 0))
            if new_ver < cur_ver:
                return
            self._cache_versions[patient_id] = new_ver
            if ctx is None:
                self.patients.pop(patient_id, None)
            else:
                self.patients[patient_id] = ctx
                self.patients.move_to_end(patient_id)
                while len(self.patients) > self.max_patients:
                    evicted_pid, evicted_ctx = self.patients.popitem(last=False)
                    ev_rev = self._cache_versions.get(evicted_pid, (evicted_ctx.db_rev, 0))[0]
                    self._evicted_rev_floor = max(self._evicted_rev_floor, ev_rev)
                    self._cache_versions.pop(evicted_pid, None)

    def preload(self, max_patients: Optional[int] = None) -> float:
        """Hydrate PharmacyKG and bounded patient LRU cache off the critical path."""
        t0 = time.perf_counter()
        if max_patients is not None:
            self.max_patients = max(1, int(max_patients))

        if self.kg is None:
            self.kg = PharmacyKG.load(self.data_dir / "pharmacy_kg.json")

        conn = self._connect(busy_timeout_ms=1000)
        try:
            conn.execute("BEGIN DEFERRED;")
            rev_row = conn.execute("SELECT val FROM db_meta WHERE key = 'rev'").fetchone()
            db_rev = int(rev_row[0]) if rev_row else 0

            p_rows = conn.execute(
                "SELECT patient_id, full_name, dob, allergies, COALESCE(profile_rev, 1) AS profile_rev "
                "FROM patients ORDER BY patient_id LIMIT ?",
                (self.max_patients,),
            ).fetchall()

            rx_by_pid: Dict[str, List[dict]] = {}
            if p_rows:
                pids = [r["patient_id"] for r in p_rows]
                placeholders = ",".join("?" for _ in pids)
                for row in conn.execute(
                    f"SELECT * FROM prescriptions WHERE patient_id IN ({placeholders}) ORDER BY rx_id",
                    pids,
                ):
                    rx_by_pid.setdefault(row["patient_id"], []).append(_normalize_rx_row(row))
            conn.execute("COMMIT;")
        except sqlite3.OperationalError as exc:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during preload: {exc}") from exc
            raise
        finally:
            conn.close()

        loaded: OrderedDict[str, PatientContext] = OrderedDict()
        loaded_vers: Dict[str, Tuple[int, int]] = {}
        for row in p_rows:
            pid = row["patient_id"]
            rxs = rx_by_pid.get(pid, [])
            p_dict = dict(row)
            loaded[pid] = PatientContext(
                patient_id=pid,
                full_name=row["full_name"],
                allergies=row["allergies"],
                dob=row["dob"] or "",
                prescriptions=rxs,
                profile_rev=int(p_dict.get("profile_rev", 1)),
                profile_digest=compute_profile_digest(p_dict, rxs),
                identity_digest=compute_identity_digest(row["full_name"], row["dob"] or ""),
                db_rev=db_rev,
            )
            loaded_vers[pid] = (db_rev, 0)

        with self._cache_lock:
            self.patients = loaded
            self._cache_versions = loaded_vers
            self._evicted_rev_floor = db_rev

        self.preload_ms = (time.perf_counter() - t0) * 1000.0
        return self.preload_ms

    def get_patient(self, patient_id: str) -> Optional[PatientContext]:
        """O(1) in-memory snapshot lookup (LRU touch)."""
        with self._cache_lock:
            ctx = self.patients.get(patient_id)
            if ctx is None:
                return None
            self.patients.move_to_end(patient_id)
            return self._snapshot_patient(ctx)

    def _read_patient_snapshot_tx(
        self,
        conn: sqlite3.Connection,
        patient_id: str,
    ) -> Tuple[int, Optional[PatientContext]]:
        rev_row = conn.execute("SELECT val FROM db_meta WHERE key = 'rev'").fetchone()
        db_rev = int(rev_row[0]) if rev_row else 0
        p_row = conn.execute(
            "SELECT patient_id, full_name, dob, allergies, COALESCE(profile_rev, 1) AS profile_rev "
            "FROM patients WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
        if p_row is None:
            return db_rev, None
        rx_rows = [
            _normalize_rx_row(r)
            for r in conn.execute(
                "SELECT * FROM prescriptions WHERE patient_id = ? ORDER BY rx_id",
                (patient_id,),
            ).fetchall()
        ]
        p_dict = dict(p_row)
        ctx = PatientContext(
            patient_id=p_row["patient_id"],
            full_name=p_row["full_name"],
            allergies=p_row["allergies"],
            dob=p_row["dob"] or "",
            prescriptions=rx_rows,
            profile_rev=int(p_dict.get("profile_rev", 1)),
            profile_digest=compute_profile_digest(p_dict, rx_rows),
            identity_digest=compute_identity_digest(p_row["full_name"], p_row["dob"] or ""),
            db_rev=db_rev,
        )
        return db_rev, ctx

    def refresh_patient(self, patient_id: str) -> Optional[PatientContext]:
        """< 0.5 ms single-snapshot BEGIN DEFERRED read updating cache with tombstone ordering (C7, M4)."""
        conn = self._connect(busy_timeout_ms=1000)
        in_tx = False
        try:
            conn.execute("BEGIN DEFERRED;")
            in_tx = True
            db_rev, ctx = self._read_patient_snapshot_tx(conn, patient_id)
            conn.execute("COMMIT;")
            in_tx = False
        except sqlite3.OperationalError as exc:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during refresh_patient: {exc}") from exc
            raise
        finally:
            conn.close()

        self._publish_cache_entry(patient_id, db_rev, ctx)
        return self._snapshot_patient(ctx) if ctx is not None else None

    # -----------------------------------------------------------------------
    # C6: Server-Side Bounded Opaque Call Auth Registry (Zero In-Process Crypto)
    # -----------------------------------------------------------------------

    def verify_patient_identity(
        self,
        patient_id: str,
        full_name: Optional[str],
        dob: Optional[str],
    ) -> bool:
        """Verify caller identity via fresh single-PK SQLite query (never stale RAM, C6)."""
        norm_input_name = normalize_name(full_name)
        norm_input_dob = normalize_dob(dob)
        if not norm_input_name or not norm_input_dob:
            return False

        conn = self._connect(busy_timeout_ms=1000)
        try:
            row = conn.execute(
                "SELECT full_name, dob FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during identity verification: {exc}") from exc
            raise
        finally:
            conn.close()

        if row is None or not row["dob"]:
            return False
        stored_name = normalize_name(row["full_name"])
        stored_dob = normalize_dob(row["dob"])
        return bool(stored_name and stored_dob and norm_input_name == stored_name and norm_input_dob == stored_dob)

    def record_auth_failure(self, patient_id: str, window_sec: float = 900.0) -> int:
        now = time.monotonic()
        with self._auth_lock:
            hist = [ts for ts in self._auth_failures.get(patient_id, []) if (now - ts) <= window_sec]
            hist.append(now)
            self._auth_failures[patient_id] = hist
            self._auth_failures.move_to_end(patient_id)
            while len(self._auth_failures) > _MAX_AUTH_FAILURE_KEYS:
                self._auth_failures.popitem(last=False)
            return len(hist)

    def get_recent_auth_failures(self, patient_id: str, window_sec: float = 900.0) -> int:
        now = time.monotonic()
        with self._auth_lock:
            hist = [ts for ts in self._auth_failures.get(patient_id, []) if (now - ts) <= window_sec]
            if hist:
                self._auth_failures[patient_id] = hist
            else:
                self._auth_failures.pop(patient_id, None)
            return len(hist)

    def authenticate_call(
        self,
        call_id: str,
        patient_id: str,
        full_name: Optional[str],
        dob: Optional[str],
        *,
        scope: str = "voice_call",
        ttl_sec: float = 900.0,
    ) -> bool:
        """Authenticate caller against SQLite PK and bind opaque AuthRecord to call_id (C6)."""
        if not call_id or not patient_id:
            return False
        norm_input_name = normalize_name(full_name)
        norm_input_dob = normalize_dob(dob)
        if not norm_input_name or not norm_input_dob:
            self.record_auth_failure(patient_id)
            return False

        conn = self._connect(busy_timeout_ms=1000)
        try:
            row = conn.execute(
                "SELECT full_name, dob FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during authenticate_call: {exc}") from exc
            raise
        finally:
            conn.close()

        if row is None or not row["dob"]:
            self.record_auth_failure(patient_id)
            return False

        stored_name = normalize_name(row["full_name"])
        stored_dob = normalize_dob(row["dob"])
        if not stored_name or not stored_dob or norm_input_name != stored_name or norm_input_dob != stored_dob:
            self.record_auth_failure(patient_id)
            return False

        rec = AuthRecord(
            call_id=call_id,
            patient_id=patient_id,
            identity_digest=compute_identity_digest(row["full_name"], row["dob"]),
            scope=scope,
            expires_at_mono=time.monotonic() + float(ttl_sec),
        )
        with self._auth_lock:
            self._auth_records[call_id] = rec
            self._auth_records.move_to_end(call_id)
            while len(self._auth_records) > _MAX_AUTH_RECORDS:
                self._auth_records.popitem(last=False)
            self._auth_failures.pop(patient_id, None)
        return True

    def is_call_authorized(
        self,
        call_id: Optional[str],
        patient_id: str,
        fresh_ctx: Optional[PatientContext],
        *,
        scope: str = "voice_call",
    ) -> bool:
        """Verify opaque server-side AuthRecord against fresh SQLite identity_digest (C6)."""
        if not call_id or fresh_ctx is None or fresh_ctx.patient_id != patient_id:
            return False
        now = time.monotonic()
        with self._auth_lock:
            rec = self._auth_records.get(call_id)
            if rec is None:
                return False
            if (
                rec.patient_id != patient_id
                or rec.scope != scope
                or now >= rec.expires_at_mono
                or rec.identity_digest != fresh_ctx.identity_digest
            ):
                self._auth_records.pop(call_id, None)
                return False
            self._auth_records.move_to_end(call_id)
            return True

    def revoke_call(self, call_id: Optional[str]) -> None:
        if not call_id:
            return
        with self._auth_lock:
            self._auth_records.pop(call_id, None)

    # -----------------------------------------------------------------------
    # C7 / C10 / C16 / H2 / H3 / H4: Transactional Eligibility & Writes
    # -----------------------------------------------------------------------

    def _validate_rx_eligibility_in_tx(
        self,
        before: dict,
        *,
        business_date: date,
        min_elapsed_pct: int,
        dea_schedule: Optional[str],
    ) -> Optional[dict]:
        """Enforce H2, H3, and C10 checks inside BEGIN IMMEDIATE."""
        status = before.get("status")
        if status not in _VALID_RX_STATUSES:
            return {"ok": False, "reason": "invalid_rx_state"}
        if status != "active":
            return {"ok": False, "reason": "prescription_expired"}

        expires_on = before.get("expires_on")
        if expires_on is not None and str(expires_on).strip():
            exp_str = str(expires_on).strip()
            if not _ISO_DATE_RE.match(exp_str):
                return {"ok": False, "reason": "invalid_expiration_date"}
            try:
                if business_date > date.fromisoformat(exp_str):
                    return {"ok": False, "reason": "prescription_expired"}
            except ValueError:
                return {"ok": False, "reason": "invalid_expiration_date"}

        if before.get("sig_reviewed") is not True:
            return {"ok": False, "reason": "sig_unreviewed"}

        sched = dea_schedule
        if sched is None and self.kg is not None:
            sched = self.kg.get_schedule_status(before["drug_name"], before.get("strength"))
        if sched == "C-II":
            return {"ok": False, "reason": "controlled_substance_blocked"}
        if sched == "UNKNOWN":
            return {"ok": False, "reason": "unknown_schedule"}

        refills_rem = before.get("refills_remaining")
        if type(refills_rem) is not int or refills_rem < 0:
            return {"ok": False, "reason": "invalid_refills_count"}
        if refills_rem == 0:
            return {"ok": False, "reason": "no_refills_remaining"}

        raw_ds = before.get("days_supply")
        if type(raw_ds) is not int or not (0 < raw_ds <= 365):
            return {"ok": False, "reason": "invalid_days_supply"}

        last_filled = before.get("last_filled")
        if last_filled is None or str(last_filled).strip() == "":
            if not self.allow_empty_last_filled:
                return {"ok": False, "reason": "missing_fill_history"}
            return None

        lf_str = str(last_filled).strip()
        if not _ISO_DATE_RE.match(lf_str):
            return {"ok": False, "reason": "invalid_fill_history"}
        try:
            lf_date = date.fromisoformat(lf_str)
        except ValueError:
            return {"ok": False, "reason": "invalid_fill_history"}
        if lf_date > business_date:
            return {"ok": False, "reason": "invalid_fill_history"}

        elapsed_days = (business_date - lf_date).days
        if elapsed_days * 100 < raw_ds * min_elapsed_pct:
            eligible_date = (lf_date + timedelta(days=(raw_ds * min_elapsed_pct + 99) // 100)).isoformat()
            return {
                "ok": False,
                "reason": "early_refill",
                "eligible_date": eligible_date,
            }
        return None

    @staticmethod
    def _review_pending(conn, patient_id, rx_id):
        return conn.execute(
            "SELECT 1 FROM refill_requests WHERE patient_id=? AND rx_id=? "
            "AND state IN ('pending', 'accepted', 'uncertain')", (patient_id, rx_id)
        ).fetchone() is not None

    def review_pending(self, patient_id, rx_id):
        conn = self._connect(ensure_schema=False)
        try:
            return self._review_pending(conn, patient_id, rx_id)
        finally:
            conn.close()

    def commit_refill(
        self,
        patient_id: str,
        rx_id: str,
        min_elapsed_ratio: Optional[float] = None,
        *,
        min_elapsed_pct: Optional[int] = None,
        expected_profile_digest: Optional[str] = None,
        expected_kg_version: Optional[str] = None,
        dea_schedule: Optional[str] = None,
    ) -> dict:
        """Atomic BEGIN IMMEDIATE direct refill commit (LegacyDirectSink) with OCC, C10, H3 & H4."""
        pct = _resolve_min_elapsed_pct(min_elapsed_pct, min_elapsed_ratio)
        business_date = self._business_date()
        business_date_iso = business_date.isoformat()
        now_utc = self._utc_now_iso()

        conn = self._connect(busy_timeout_ms=1000)
        in_tx = False
        try:
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True

            db_rev, snap_ctx = self._read_patient_snapshot_tx(conn, patient_id)
            if snap_ctx is None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "patient_not_found"}

            if expected_profile_digest is not None and snap_ctx.profile_digest != expected_profile_digest:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "profile_changed"}

            if (
                expected_kg_version is not None
                and self.kg is not None
                and self.kg.version_sha256 != expected_kg_version
            ):
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "kg_version_changed"}

            before = next((r for r in snap_ctx.prescriptions if r["rx_id"] == rx_id), None)
            if before is None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "prescription_not_found"}

            err = self._validate_rx_eligibility_in_tx(
                before,
                business_date=business_date,
                min_elapsed_pct=pct,
                dea_schedule=dea_schedule,
            )
            if err is not None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return err

            # The pending and direct paths must be mutually exclusive across calls.
            if self._review_pending(conn, patient_id, rx_id):
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "pending_review"}
            before_count = before["refills_remaining"]
            cur = conn.execute(
                """
                UPDATE prescriptions
                SET refills_remaining = refills_remaining - 1,
                    last_filled = ?
                WHERE rx_id = ?
                  AND patient_id = ?
                  AND status = 'active'
                  AND refills_remaining > 0
                """,
                (business_date_iso, rx_id, patient_id),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "db_verification_failed"}

            after_row = conn.execute(
                "SELECT * FROM prescriptions WHERE rx_id = ? AND patient_id = ?",
                (rx_id, patient_id),
            ).fetchone()
            if not after_row or after_row["refills_remaining"] != before_count - 1:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "db_verification_failed"}

            # H4: Same-transaction audit insert under synchronous=FULL
            audit_payload = f"{before['drug_name']} {before['strength']}"
            payload_sha = hashlib.sha256(
                f"{patient_id}|{rx_id}|REFILL_CONFIRMED|{audit_payload}".encode("utf-8")
            ).hexdigest()
            conn.execute(
                """
                INSERT INTO refill_audit_log
                    (rx_id, patient_id, action, details, event_id, payload_sha256, outbox_status, created_at_utc)
                VALUES (?, ?, 'REFILL_CONFIRMED', ?, ?, ?, 'recorded', ?)
                """,
                (rx_id, patient_id, audit_payload, str(uuid.uuid4()), payload_sha, now_utc),
            )

            # Re-read updated snapshot inside transaction for cache & return parity
            post_rev, post_ctx = self._read_patient_snapshot_tx(conn, patient_id)
            conn.execute("COMMIT;")
            in_tx = False
            after_dict = _normalize_rx_row(after_row)
        except sqlite3.OperationalError as exc:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during commit_refill: {exc}") from exc
            raise
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            raise
        finally:
            conn.close()

        self._publish_cache_entry(patient_id, post_rev, post_ctx)
        return {"ok": True, "rx": after_dict, "profile_digest": post_ctx.profile_digest if post_ctx else ""}

    def submit_refill_request(
        self,
        *,
        request_key: str,
        patient_id: str,
        rx_id: str,
        product_fingerprint: str,
        expected_profile_digest: Optional[str] = None,
        expected_kg_version: Optional[str] = None,
        min_elapsed_pct: int = 75,
        dea_schedule: Optional[str] = None,
    ) -> dict:
        """Persist idempotent refill_request + same-tx outbox audit row (PendingRequestSink, C7/C16/H4)."""
        if type(min_elapsed_pct) is not int or not (0 <= min_elapsed_pct <= 100):
            raise ValueError(f"min_elapsed_pct must be exact int, got {min_elapsed_pct!r}")
        business_date = self._business_date()
        now_utc = self._utc_now_iso()
        kg_ver = expected_kg_version or (self.kg.version_sha256 if self.kg is not None else "")

        conn = self._connect(busy_timeout_ms=1000)
        in_tx = False
        try:
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True

            # C7: Check patient existence & OCC digest STRICTLY BEFORE checking open requests
            db_rev, snap_ctx = self._read_patient_snapshot_tx(conn, patient_id)
            if snap_ctx is None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "patient_not_found"}

            if expected_profile_digest is not None and snap_ctx.profile_digest != expected_profile_digest:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "profile_changed"}

            if expected_kg_version is not None and self.kg is not None and self.kg.version_sha256 != expected_kg_version:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "kg_version_changed"}

            # Idempotent replay on identical request_key
            existing_by_key = conn.execute(
                "SELECT * FROM refill_requests WHERE request_key = ?",
                (request_key,),
            ).fetchone()
            if existing_by_key is not None:
                conn.execute("COMMIT;")
                in_tx = False
                return {"ok": True, "idempotent_replay": True, "request": dict(existing_by_key)}

            # Check existing open request for (patient_id, rx_id)
            existing_open = conn.execute(
                "SELECT * FROM refill_requests WHERE patient_id = ? AND rx_id = ? AND state IN ('pending', 'accepted', 'uncertain')",
                (patient_id, rx_id),
            ).fetchone()
            if existing_open is not None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {
                    "ok": False,
                    "reason": "duplicate_open_request",
                    "existing_request": dict(existing_open),
                }

            before = next((r for r in snap_ctx.prescriptions if r["rx_id"] == rx_id), None)
            if before is None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return {"ok": False, "reason": "prescription_not_found"}

            err = self._validate_rx_eligibility_in_tx(
                before,
                business_date=business_date,
                min_elapsed_pct=min_elapsed_pct,
                dea_schedule=dea_schedule,
            )
            if err is not None:
                conn.execute("ROLLBACK;")
                in_tx = False
                return err

            conn.execute(
                """
                INSERT INTO refill_requests
                    (request_key, patient_id, rx_id, product_fingerprint, profile_digest,
                     kg_version_sha256, state, last_event_seq, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                """,
                (
                    request_key,
                    patient_id,
                    rx_id,
                    product_fingerprint,
                    snap_ctx.profile_digest,
                    kg_ver,
                    now_utc,
                    now_utc,
                ),
            )

            audit_details = f"request_key={request_key} {before['drug_name']} {before['strength']}"
            payload_sha = hashlib.sha256(
                json.dumps(
                    {
                        "request_key": request_key,
                        "patient_id": patient_id,
                        "rx_id": rx_id,
                        "product_fingerprint": product_fingerprint,
                        "profile_digest": snap_ctx.profile_digest,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            conn.execute(
                """
                INSERT INTO refill_audit_log
                    (rx_id, patient_id, action, details, event_id, payload_sha256, outbox_status, created_at_utc)
                VALUES (?, ?, 'REFILL_REQUESTED', ?, ?, ?, 'pending', ?)
                """,
                (rx_id, patient_id, audit_details, f"req:{request_key}", payload_sha, now_utc),
            )

            created_row = conn.execute(
                "SELECT * FROM refill_requests WHERE request_key = ?",
                (request_key,),
            ).fetchone()
            conn.execute("COMMIT;")
            in_tx = False
        except sqlite3.IntegrityError:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            return {"ok": False, "reason": "duplicate_open_request"}
        except sqlite3.OperationalError as exc:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during submit_refill_request: {exc}") from exc
            raise
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            raise
        finally:
            conn.close()

        return {"ok": True, "request": dict(created_row), "rx": before}

    def apply_pms_callback(
        self,
        *,
        request_key: str,
        event_id: str,
        event_seq: int,
        target_state: str,
        trusted_source: bool,
        authoritative_refills_remaining: Optional[int] = None,
        authoritative_last_filled: Optional[str] = None,
    ) -> dict:
        """Ordered, idempotent, authenticated PMS callback state machine (C16, H4)."""
        if trusted_source is not True:
            return {"ok": False, "reason": "untrusted_callback"}
        if not event_id or not isinstance(event_id, str):
            return {"ok": False, "reason": "missing_event_id"}
        if target_state not in _VALID_REQUEST_STATES:
            return {"ok": False, "reason": "invalid_target_state"}
        if type(event_seq) is not int or event_seq <= 0:
            return {"ok": False, "reason": "invalid_event_seq"}

        now_utc = self._utc_now_iso()
        business_date_iso = self._business_date().isoformat()
        canonical_payload = {
            "request_key": request_key,
            "event_id": event_id,
            "event_seq": event_seq,
            "target_state": target_state,
            "authoritative_refills_remaining": authoritative_refills_remaining,
            "authoritative_last_filled": authoritative_last_filled,
        }
        incoming_sha = hashlib.sha256(
            json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        quarantine_needed = False
        quarantine_rx_id = ""
        quarantine_pid = ""
        post_pid: Optional[str] = None
        post_rev = 0
        post_ctx: Optional[PatientContext] = None

        conn = self._connect(busy_timeout_ms=1000)
        in_tx = False
        try:
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True

            # 1. Deduplication check on event_id
            dup_row = conn.execute(
                "SELECT rx_id, patient_id, payload_sha256 FROM refill_audit_log WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if dup_row is not None:
                if dup_row["payload_sha256"] == incoming_sha:
                    conn.execute("ROLLBACK;")
                    in_tx = False
                    return {"ok": True, "idempotent_replay": True}
                # Mutated replay: rollback state tx and quarantine in a SEPARATE commit with event_id=NULL
                quarantine_needed = True
                quarantine_rx_id = dup_row["rx_id"]
                quarantine_pid = dup_row["patient_id"]
                conn.execute("ROLLBACK;")
                in_tx = False
            else:
                req_row = conn.execute(
                    "SELECT * FROM refill_requests WHERE request_key = ?",
                    (request_key,),
                ).fetchone()
                if req_row is None:
                    conn.execute("ROLLBACK;")
                    in_tx = False
                    return {"ok": False, "reason": "request_not_found"}

                cur_state = req_row["state"]
                cur_seq = int(req_row["last_event_seq"])
                if event_seq != cur_seq + 1:
                    conn.execute("ROLLBACK;")
                    in_tx = False
                    return {"ok": False, "reason": "out_of_order_event"}

                if target_state not in _LEGAL_REQUEST_TRANSITIONS.get(cur_state, frozenset()):
                    conn.execute("ROLLBACK;")
                    in_tx = False
                    return {"ok": False, "reason": "illegal_state_transition"}

                conn.execute(
                    """
                    UPDATE refill_requests
                    SET state = ?, last_event_seq = ?, updated_at_utc = ?
                    WHERE request_key = ?
                    """,
                    (target_state, event_seq, now_utc, request_key),
                )

                rx_id = req_row["rx_id"]
                pid = req_row["patient_id"]
                if target_state == "filled":
                    if authoritative_refills_remaining is not None:
                        if type(authoritative_refills_remaining) is not int or authoritative_refills_remaining < 0:
                            conn.execute("ROLLBACK;")
                            in_tx = False
                            return {"ok": False, "reason": "invalid_authoritative_refills"}
                        new_last_filled = authoritative_last_filled or business_date_iso
                        conn.execute(
                            """
                            UPDATE prescriptions
                            SET refills_remaining = ?, last_filled = ?
                            WHERE rx_id = ? AND patient_id = ?
                            """,
                            (authoritative_refills_remaining, new_last_filled, rx_id, pid),
                        )
                    else:
                        new_last_filled = authoritative_last_filled or business_date_iso
                        conn.execute(
                            """
                            UPDATE prescriptions
                            SET refills_remaining = MAX(refills_remaining - 1, 0),
                                last_filled = ?
                            WHERE rx_id = ? AND patient_id = ?
                            """,
                            (new_last_filled, rx_id, pid),
                        )

                conn.execute(
                    """
                    INSERT INTO refill_audit_log
                        (rx_id, patient_id, action, details, event_id, payload_sha256, outbox_status, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, 'applied', ?)
                    """,
                    (
                        rx_id,
                        pid,
                        f"PMS_CALLBACK_{target_state.upper()}",
                        f"request_key={request_key} seq={event_seq}",
                        event_id,
                        incoming_sha,
                        now_utc,
                    ),
                )
                post_pid = pid
                post_rev, post_ctx = self._read_patient_snapshot_tx(conn, pid)
                conn.execute("COMMIT;")
                in_tx = False
        except sqlite3.OperationalError as exc:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            if _is_sqlite_busy_or_locked(exc):
                raise StoreBusyError(f"SQLite busy during apply_pms_callback: {exc}") from exc
            raise
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            raise
        finally:
            conn.close()

        if quarantine_needed:
            q_conn = self._connect(busy_timeout_ms=1000)
            q_in_tx = False
            try:
                q_conn.execute("PRAGMA synchronous = FULL;")
                q_conn.execute("BEGIN IMMEDIATE;")
                q_in_tx = True
                q_conn.execute(
                    """
                    INSERT INTO refill_audit_log
                        (rx_id, patient_id, action, details, event_id, payload_sha256, outbox_status, created_at_utc)
                    VALUES (?, ?, 'CALLBACK_QUARANTINE', ?, NULL, ?, 'quarantined', ?)
                    """,
                    (
                        quarantine_rx_id,
                        quarantine_pid,
                        f"mutated_replay request_key={request_key} orig_event_id={event_id}",
                        incoming_sha,
                        now_utc,
                    ),
                )
                q_conn.execute("COMMIT;")
                q_in_tx = False
            finally:
                if q_in_tx:
                    try:
                        q_conn.execute("ROLLBACK;")
                    except Exception:
                        pass
                q_conn.close()
            return {"ok": False, "reason": "mutated_callback_replay"}

        if post_pid is not None:
            self._publish_cache_entry(post_pid, post_rev, post_ctx)
        return {"ok": True, "state": target_state, "request_key": request_key}

    def reconcile_stale_requests(
        self,
        pms_lookup: Callable[[str], Optional[dict]],
        stale_after_sec: int = 900,
    ) -> List[dict]:
        """Reconcile stale 'uncertain' refill_requests against authoritative PMS status (C16)."""
        cutoff_utc = (datetime.now(timezone.utc) - timedelta(seconds=max(0, int(stale_after_sec)))).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        conn = self._connect(busy_timeout_ms=1000)
        try:
            stale_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM refill_requests WHERE state = 'uncertain' AND updated_at_utc <= ?",
                    (cutoff_utc,),
                ).fetchall()
            ]
        finally:
            conn.close()

        outcomes: List[dict] = []
        for row in stale_rows:
            rk = row["request_key"]
            pms_res = pms_lookup(rk)
            if not pms_res or not isinstance(pms_res, dict):
                continue
            target_state = pms_res.get("state")
            if target_state not in ("accepted", "filled", "rejected", "cancelled"):
                continue
            outcomes.append(
                self.apply_pms_callback(
                    request_key=rk,
                    event_id=str(pms_res.get("event_id") or f"reconcile:{rk}:{row['last_event_seq'] + 1}"),
                    event_seq=int(row["last_event_seq"]) + 1,
                    target_state=str(target_state),
                    trusted_source=True,
                    authoritative_refills_remaining=pms_res.get("authoritative_refills_remaining"),
                    authoritative_last_filled=pms_res.get("authoritative_last_filled"),
                )
            )
        return outcomes

    # -----------------------------------------------------------------------
    # H4: Windows-Safe Lazy Zero-Idle-Handle Bounded Audit Worker
    # -----------------------------------------------------------------------

    def _audit_worker_loop(self, q: queue.Queue) -> None:
        while True:
            try:
                first = q.get(timeout=0.2)
            except queue.Empty:
                if self._audit_stop.is_set() and q.empty():
                    return
                continue

            if first is None:
                q.task_done()
                return

            batch = [first]
            while len(batch) < _AUDIT_BATCH_SIZE:
                try:
                    nxt = q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    q.task_done()
                    # Flush current batch then exit
                    self._flush_audit_batch(batch, q)
                    return
                batch.append(nxt)

            self._flush_audit_batch(batch, q)

    def _flush_audit_batch(self, batch: List[Tuple[str, str, str, str, str]], q: queue.Queue) -> None:
        conn: Optional[sqlite3.Connection] = None
        in_tx = False
        try:
            conn = self._connect(busy_timeout_ms=1000)
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True
            conn.executemany(
                """
                INSERT INTO refill_audit_log
                    (rx_id, patient_id, action, details, event_id, payload_sha256, outbox_status, created_at_utc)
                VALUES (?, ?, ?, ?, NULL, NULL, 'recorded', ?)
                """,
                batch,
            )
            conn.execute("COMMIT;")
            in_tx = False
        except Exception:
            if conn is not None and in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            self.audit_write_failures += len(batch)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            for _ in batch:
                q.task_done()

    def _ensure_audit_worker(self) -> queue.Queue:
        with self._audit_lock:
            if self._audit_queue is None:
                self._audit_queue = queue.Queue(maxsize=_AUDIT_QUEUE_MAXSIZE)
                self._audit_stop.clear()
                self._audit_worker = threading.Thread(
                    target=self._audit_worker_loop,
                    args=(self._audit_queue,),
                    daemon=True,
                    name="rxvoice-audit-worker",
                )
                self._audit_worker.start()
            elif self._audit_worker is None or not self._audit_worker.is_alive():
                self._audit_stop.clear()
                self._audit_worker = threading.Thread(
                    target=self._audit_worker_loop,
                    args=(self._audit_queue,),
                    daemon=True,
                    name="rxvoice-audit-worker",
                )
                self._audit_worker.start()
            return self._audit_queue

    def write_audit_log_async(self, patient_id: str, rx_id: str, action: str, details: str) -> None:
        """Enqueue non-mutating/read-only audit write to bounded lazy worker (zero idle handles, H4)."""
        q = self._ensure_audit_worker()
        item = (rx_id, patient_id, action, details, self._utc_now_iso())
        try:
            q.put_nowait(item)
        except queue.Full:
            self.audit_dropped_count += 1

    def flush_audit_logs(self, timeout: float = 2.0) -> None:
        """Wait for all queued background audit events to finish committing and close handles."""
        with self._audit_lock:
            q = self._audit_queue
        if q is None:
            return
        deadline = time.monotonic() + max(0.0, float(timeout))
        while q.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.005)

    def close(self, wait: bool = True) -> None:
        """Drain audit worker and truncate WAL cleanly via short-lived connection (Windows-safe, H4)."""
        with self._audit_lock:
            q = self._audit_queue
            worker = self._audit_worker
            self._audit_stop.set()
            if q is not None:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
        if wait and worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        with self._audit_lock:
            self._audit_worker = None
            self._audit_queue = None

        if self._db_path.exists():
            conn: Optional[sqlite3.Connection] = None
            try:
                conn = sqlite3.connect(self._db_path, timeout=1.0, isolation_level=None)
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def build_stt_keywords(self, patient_id: Optional[str] = None, max_variants: int = 500) -> List[str]:
        """Build formulary-only Gradium STT keyword list from RAM (< 0.01 ms, zero PHI, C5)."""
        del patient_id
        if self.kg is None:
            return []
        return self.kg.get_stt_boost_terms(None, max_variants=max_variants)


__all__ = [
    "AuthRecord",
    "DATA_DIR",
    "PatientContext",
    "PharmacyMemoryStore",
    "StoreBusyError",
    "compute_identity_digest",
    "compute_profile_digest",
    "normalize_dob",
    "normalize_name",
]
