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


def _validate_db_path_containment(db_path: Path, allowed_root: Optional[Path]) -> Path:
    resolved_db = db_path.resolve()
    for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if p.is_symlink():
            raise ValueError(f"Refusing symlinked SQLite path: {p}")
    if allowed_root is not None:
        root_res = allowed_root.resolve()
        if not resolved_db.is_relative_to(root_res):
            raise ValueError(f"Database path {resolved_db} escapes allowed_root {root_res}")
        cur = db_path.parent
        while True:
            if cur.is_symlink():
                raise ValueError(f"Refusing symlinked parent directory: {cur}")
            if cur.resolve() == root_res or cur == cur.parent:
                break
            cur = cur.parent
    return resolved_db


def init_sqlite_db(
    db_path: Path,
    *,
    allow_overwrite: bool = False,
    allowed_root: Optional[Path] = None,
):
    db_path = Path(db_path)
    _validate_db_path_containment(db_path, allowed_root)
    if not allow_overwrite and db_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing database at {db_path}")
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
            dob TEXT NOT NULL DEFAULT '',
            allergies TEXT NOT NULL
        );

        CREATE TABLE prescriptions (
            rx_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            drug_name TEXT NOT NULL,
            strength TEXT NOT NULL,
            sig TEXT NOT NULL,
            refills_remaining INTEGER NOT NULL CHECK(refills_remaining >= 0),
            status TEXT NOT NULL CHECK(status IN ('active','expired','held','discontinued','cancelled')),
            last_filled TEXT NOT NULL,
            days_supply INTEGER NOT NULL DEFAULT 30 CHECK(days_supply > 0 AND days_supply <= 365),
            sig_reviewed INTEGER NOT NULL DEFAULT 0 CHECK(sig_reviewed IN (0, 1)),
            expires_on TEXT,
            product_code TEXT,
            route TEXT,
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
        ("P-101", "Priya Raman", "1985-04-12", "NKDA"),
        ("P-102", "Marcus Vance", "1978-09-23", "Penicillin"),
        ("P-103", "Elena Rostova", "1962-11-30", "NKDA"),
    ]
    cur.executemany(
        "INSERT INTO patients (patient_id, full_name, dob, allergies) VALUES (?, ?, ?, ?)",
        patients,
    )

    prescriptions = [
        ("RX-4092", "P-101", "apixaban", "5 mg", "Take 1 tablet PO BID", 2, "active", "-28 days", 30),
        ("RX-4093", "P-101", "atorvastatin", "20 mg", "Take 1 tablet PO nocte", 3, "active", "-28 days", 30),
        ("RX-5101", "P-102", "hydroxyzine", "25 mg", "Take 1 tablet PO PRN", 1, "active", "-28 days", 30),
        ("RX-5102", "P-102", "amoxicillin-clavulanate", "875 mg/125 mg", "Take 1 tablet PO BID x 7 days", 0, "expired", "-60 days", 30),
        ("RX-6201", "P-103", "prednisone", "10 mg", "Take 1 tablet PO QD", 1, "active", "-28 days", 30),
        ("RX-6202", "P-103", "metformin", "500 mg", "Take 1 tablet PO qHS", 0, "active", "-28 days", 30),
    ]
    cur.executemany(
        """
        INSERT INTO prescriptions
            (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed)
        VALUES (?, ?, ?, ?, ?, ?, ?, date('now', ?), ?, 1)
        """,
        prescriptions,
    )
    conn.commit()
    conn.close()


def build_kg_artifact(
    data_dir: Optional[Path] = None,
    fetch_live: bool = False,
    ddinter_dir: Optional[Path] = None,
) -> dict:
    """Build and validate pharmacy_kg.json without modifying pharmacy.db."""
    target_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return build_kg(target_dir / "pharmacy_kg.json", fetch_live=fetch_live, ddinter_dir=ddinter_dir)


def build_all(
    fetch_live: bool = False,
    ddinter_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    reset_db: bool = False,
):
    target_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    kg_dict = build_kg(target_dir / "pharmacy_kg.json", fetch_live=fetch_live, ddinter_dir=ddinter_dir)
    db_path = target_dir / "pharmacy.db"
    if reset_db or not db_path.exists():
        init_sqlite_db(db_path, allow_overwrite=reset_db, allowed_root=target_dir)
    print(
        f"Built RxVoice data assets in {target_dir} "
        f"({len(kg_dict['nodes']['drugs'])} drugs, "
        f"{len(kg_dict['nodes']['brands'])} brands, "
        f"{len(kg_dict['edges']['interacts_with'])} DDIs, "
        f"{len(kg_dict['edges']['lasa_risk'])} LASA edges)"
    )


__all__ = ["DATA_DIR", "init_sqlite_db", "build_kg_artifact", "build_all", "_clean_fda_warning"]

if __name__ == "__main__":
    build_all(fetch_live=False)
