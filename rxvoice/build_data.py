"""
build_data.py
Entry point to build RxVoice's compiled Clinical Knowledge Graph (data/pharmacy_kg.json)
and synthetic pharmacy SQLite database (data/pharmacy.db).
"""

import sqlite3
from pathlib import Path
from typing import Optional

from .kg_builder import _clean_fda_warning, build_kg

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def init_sqlite_db(db_path: Path):
    for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if p.exists():
            p.unlink()
    conn = sqlite3.connect(db_path, timeout=5.0)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.executescript(
        """
        CREATE TABLE patients (
            patient_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            allergies TEXT NOT NULL
        );

        CREATE TABLE prescriptions (
            rx_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            drug_name TEXT NOT NULL,
            strength TEXT NOT NULL,
            sig TEXT NOT NULL,
            refills_remaining INTEGER NOT NULL,
            status TEXT NOT NULL,
            last_filled TEXT NOT NULL,
            FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
        );

        CREATE TABLE refill_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rx_id TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    patients = [
        ("P-101", "Priya Raman", "NKDA"),
        ("P-102", "Marcus Vance", "Penicillin"),
        ("P-103", "Elena Rostova", "NKDA"),
    ]
    cur.executemany("INSERT INTO patients VALUES (?, ?, ?)", patients)

    prescriptions = [
        ("RX-4092", "P-101", "apixaban", "5 mg", "Take 1 tablet PO BID", 2, "active", "2026-11-10"),
        ("RX-4093", "P-101", "atorvastatin", "20 mg", "Take 1 tablet PO nocte", 3, "active", "2026-11-05"),
        ("RX-5101", "P-102", "hydroxyzine", "25 mg", "Take 1 tablet PO PRN", 1, "active", "2026-11-12"),
        ("RX-5102", "P-102", "amoxicillin-clavulanate", "875 mg/125 mg", "Take 1 tablet PO BID x 7 days", 0, "expired", "2026-10-01"),
        ("RX-6201", "P-103", "prednisone", "10 mg", "Take 1 tablet PO QD", 1, "active", "2026-11-18"),
        ("RX-6202", "P-103", "metformin", "500 mg", "Take 1 tablet PO qHS", 0, "active", "2026-11-01"),
    ]
    cur.executemany("INSERT INTO prescriptions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", prescriptions)
    conn.commit()
    conn.close()


def build_all(fetch_live: bool = False, ddinter_dir: Optional[Path] = None):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    kg_dict = build_kg(DATA_DIR / "pharmacy_kg.json", fetch_live=fetch_live, ddinter_dir=ddinter_dir)
    init_sqlite_db(DATA_DIR / "pharmacy.db")
    print(
        f"Built RxVoice data assets in {DATA_DIR} "
        f"({len(kg_dict['nodes']['drugs'])} drugs, "
        f"{len(kg_dict['nodes']['brands'])} brands, "
        f"{len(kg_dict['edges']['interacts_with'])} DDIs, "
        f"{len(kg_dict['edges']['lasa_risk'])} LASA edges)"
    )


__all__ = ["DATA_DIR", "init_sqlite_db", "build_all", "_clean_fda_warning"]

if __name__ == "__main__":
    build_all(fetch_live=False)
