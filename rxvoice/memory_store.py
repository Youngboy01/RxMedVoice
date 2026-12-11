"""
memory_store.py
Off-critical-path memory pre-loader and two-phase commit SQLite store.
Implements Manthan Gupta's Voice Agent Memory architecture:
- Pre-load patient profiles & ontology into RAM before the turn starts (<1 ms lookup).
- Verify state writes before generating speech (eliminates silent failures).
- Write audit logs after the fact.
"""

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class PatientContext:
    patient_id: str
    full_name: str
    allergies: str
    prescriptions: List[dict] = field(default_factory=list)


class PharmacyMemoryStore:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or DATA_DIR
        self.db_path = self.data_dir / "pharmacy.db"
        self.patients: Dict[str, PatientContext] = {}
        self.drugs_cache: Dict[str, dict] = {}
        self.brand_to_generic: Dict[str, str] = {}
        self.lasa_pairs: List[dict] = []
        self.lasa_index: Dict[str, List[dict]] = {}
        self.preload_ms: float = 0.0
        self._audit_threads: List[threading.Thread] = []

    def preload(self) -> float:
        """Hydrate all patient state, drug metadata, and LASA pairs off the critical path."""
        t0 = time.perf_counter()

        self.drugs_cache = json.loads((self.data_dir / "drugs_cache.json").read_text(encoding="utf-8"))
        self.brand_to_generic = {}
        for generic, meta in self.drugs_cache.items():
            for bn in meta.get("brand_names", []):
                self.brand_to_generic[bn.lower()] = generic.lower()
        self.lasa_pairs = json.loads((self.data_dir / "lasa_pairs.json").read_text(encoding="utf-8"))

        self.lasa_index = {}

        def _add_lasa_edge(x: str, y: str, risk: str) -> None:
            if not x or not y or x == y:
                return
            bucket = self.lasa_index.setdefault(x, [])
            if not any(entry["other"] == y for entry in bucket):
                bucket.append({"other": y, "risk": risk})

        for pair in self.lasa_pairs:
            a, b = pair["drug_a"].lower(), pair["drug_b"].lower()
            risk = pair["risk"]
            _add_lasa_edge(a, b, risk)
            _add_lasa_edge(b, a, risk)
            canon_a = self.brand_to_generic.get(a, a)
            canon_b = self.brand_to_generic.get(b, b)
            if (canon_a, canon_b) != (a, b):
                _add_lasa_edge(canon_a, canon_b, risk)
                _add_lasa_edge(canon_b, canon_a, risk)

        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        self.patients = {}
        for row in cur.execute("SELECT patient_id, full_name, allergies FROM patients"):
            self.patients[row["patient_id"]] = PatientContext(
                patient_id=row["patient_id"],
                full_name=row["full_name"],
                allergies=row["allergies"],
            )

        for row in cur.execute("SELECT * FROM prescriptions"):
            pid = row["patient_id"]
            if pid in self.patients:
                self.patients[pid].prescriptions.append(dict(row))

        conn.close()
        self.preload_ms = (time.perf_counter() - t0) * 1000.0
        return self.preload_ms

    def get_patient(self, patient_id: str) -> Optional[PatientContext]:
        """O(1) in-memory lookup on the critical path."""
        return self.patients.get(patient_id)

    def commit_refill(self, patient_id: str, rx_id: str) -> dict:
        """
        Two-phase commit:
        1. Execute atomic SQLite decrement where refills_remaining > 0 and status = 'active'.
        2. Re-read row from SQLite to verify persistence before returning confirmation.
        3. Sync in-memory cache.
        """
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        cur.execute("SELECT refills_remaining, status FROM prescriptions WHERE rx_id = ? AND patient_id = ?", (rx_id, patient_id))
        before = cur.fetchone()
        if not before:
            conn.close()
            return {"ok": False, "reason": "prescription_not_found"}

        before_count = before["refills_remaining"]
        if before["status"] != "active":
            conn.close()
            return {"ok": False, "reason": "prescription_expired"}
        if before_count <= 0:
            conn.close()
            return {"ok": False, "reason": "no_refills_remaining"}

        cur.execute(
            """
            UPDATE prescriptions
            SET refills_remaining = refills_remaining - 1,
                last_filled = date('now')
            WHERE rx_id = ? AND patient_id = ? AND refills_remaining > 0 AND status = 'active'
            """,
            (rx_id, patient_id),
        )
        conn.commit()

        # Verify persisted state
        cur.execute("SELECT * FROM prescriptions WHERE rx_id = ? AND patient_id = ?", (rx_id, patient_id))
        after = cur.fetchone()
        conn.close()

        if not after or after["refills_remaining"] != before_count - 1:
            return {"ok": False, "reason": "db_verification_failed"}

        # Sync in-memory cache
        ctx = self.patients.get(patient_id)
        if ctx:
            for rx in ctx.prescriptions:
                if rx["rx_id"] == rx_id:
                    rx["refills_remaining"] = after["refills_remaining"]
                    rx["last_filled"] = after["last_filled"]

        return {"ok": True, "rx": dict(after)}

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
        self._audit_threads = [t for t in self._audit_threads if t.is_alive()]
        t = threading.Thread(
            target=self._write_audit_log_sync,
            args=(patient_id, rx_id, action, details),
            daemon=True,
        )
        self._audit_threads.append(t)
        t.start()

    def flush_audit_logs(self, timeout: float = 2.0) -> None:
        """Join pending background audit threads and prune finished ones."""
        for t in list(self._audit_threads):
            t.join(timeout=timeout)
        self._audit_threads = [t for t in self._audit_threads if t.is_alive()]

    def build_stt_keywords(self, patient_id: Optional[str] = None, max_variants: int = 500) -> List[str]:
        """Build a two-tier Gradium STT keyword list from RAM (<1 ms).

        Tier 1: Patient's active Rx drugs, allergies, and symmetric LASA pairs.
        Tier 2: Cached formulary & common OTC interaction drugs up to Gradium's 500-variant cap.
        Multi-word/hyphenated names are split into single tokens with lowercase + Title-case forms.
        """
        tier1_names: List[str] = []
        ctx = self.get_patient(patient_id) if patient_id else None
        if ctx:
            for rx in ctx.prescriptions:
                drug = rx.get("drug_name", "")
                if drug:
                    tier1_names.append(drug)
                    for bn in self.drugs_cache.get(drug.lower(), {}).get("brand_names", []):
                        tier1_names.append(bn)
                    for entry in self.lasa_index.get(drug.lower(), []):
                        tier1_names.append(entry["other"])
            raw_allergies = (
                re.split(r"[,;]+", ctx.allergies)
                if isinstance(ctx.allergies, str)
                else list(ctx.allergies)
            )
            for allergy in raw_allergies:
                allergy = allergy.strip()
                if allergy and allergy.lower() != "nkda":
                    tier1_names.append(allergy)

        tier2_names: List[str] = list(self.drugs_cache.keys()) + list(self.brand_to_generic.keys()) + [
            "ibuprofen",
            "acetaminophen",
            "aspirin",
            "naproxen",
            "diphenhydramine",
        ]

        variants: List[str] = []
        seen = set()

        def _add_name(raw: str) -> None:
            for tok in re.findall(r"[a-zA-Z0-9]+", raw):
                if len(tok) < 3:
                    continue
                for form in (tok.lower(), tok.capitalize()):
                    if form not in seen:
                        seen.add(form)
                        variants.append(form)
                        if len(variants) >= max_variants:
                            return

        for name in tier1_names + tier2_names:
            _add_name(name)
            if len(variants) >= max_variants:
                break

        return variants[:max_variants]
