"""
build_data.py
Builds local drug ontology, LASA safety pairs, pronunciation lexicon,
and synthetic pharmacy SQLite database for RxVoice.
Uses free, no-auth RxNorm and openFDA APIs with graceful local fallbacks.
"""

import json
import sqlite3
from pathlib import Path
import urllib.request
import urllib.parse

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TARGET_DRUGS = [
    "amoxicillin-clavulanate",
    "apixaban",
    "atorvastatin",
    "metformin",
    "hydralazine",
    "hydroxyzine",
    "prednisone",
    "prednisolone",
    "glipizide",
    "glyburide",
    "celecoxib",
    "citalopram",
    "levothyroxine",
    "ibuprofen",
    "lisinopril",
]

LASA_PAIRS = [
    {"drug_a": "hydralazine", "drug_b": "hydroxyzine", "risk": "Blood pressure vs. antihistamine/anxiety"},
    {"drug_a": "prednisone", "drug_b": "prednisolone", "risk": "Prodrug vs. active corticosteroid"},
    {"drug_a": "glipizide", "drug_b": "glyburide", "risk": "Sulfonylurea hypoglycemia risk"},
    {"drug_a": "celebrex", "drug_b": "celexa", "risk": "NSAID vs. SSRI antidepressant"},
    {"drug_a": "humalog", "drug_b": "humira", "risk": "Rapid-acting insulin vs. biologic"},
    {"drug_a": "lamictal", "drug_b": "lamisil", "risk": "Anticonvulsant vs. antifungal"},
    {"drug_a": "metformin", "drug_b": "metronidazole", "risk": "Diabetes medication vs. antibiotic"},
]

PHONETIC_LEXICON = {
    "amoxicillin-clavulanate": "uh-mok-sih-sil-in klav-yoo-luh-nate",
    "apixaban": "uh-pik-suh-ban",
    "atorvastatin": "uh-tor-vuh-stat-in",
    "metformin": "met-for-min",
    "hydralazine": "hy-dral-uh-zeen",
    "hydroxyzine": "hy-drok-sih-zeen",
    "prednisone": "pred-nih-zone",
    "prednisolone": "pred-nih-soh-lone",
    "glipizide": "glip-ih-zide",
    "glyburide": "gly-byoo-ride",
    "levothyroxine": "lee-voe-thy-rok-seen",
    "lisinopril": "ly-sin-oh-pril",
    "ibuprofen": "eye-byoo-pro-fen",
}

FALLBACK_DRUGS = {
    "amoxicillin-clavulanate": {"rxcui": "617993", "warnings": "Penicillin-class antibiotic. Do not take if allergic to penicillin."},
    "apixaban": {"rxcui": "1364430", "warnings": "Anticoagulant. Avoid NSAIDs like ibuprofen due to bleeding risk."},
    "atorvastatin": {"rxcui": "83367", "warnings": "Statin lipid-lowering agent. Report unexplained muscle pain."},
    "metformin": {"rxcui": "6809", "warnings": "Take with meals to reduce gastrointestinal upset."},
    "hydralazine": {"rxcui": "5470", "warnings": "Antihypertensive vasodilator. Monitor blood pressure."},
    "hydroxyzine": {"rxcui": "5553", "warnings": "Antihistamine. May cause drowsiness."},
    "prednisone": {"rxcui": "8640", "warnings": "Corticosteroid. Take with food; do not stop abruptly."},
    "prednisolone": {"rxcui": "8638", "warnings": "Corticosteroid. Monitor blood glucose."},
    "glipizide": {"rxcui": "4821", "warnings": "Sulfonylurea. Take 30 minutes before breakfast; watch for hypoglycemia."},
    "glyburide": {"rxcui": "4815", "warnings": "Sulfonylurea. High risk of prolonged hypoglycemia in elderly."},
    "levothyroxine": {"rxcui": "10582", "warnings": "Take on an empty stomach 30 to 60 minutes before breakfast."},
    "lisinopril": {"rxcui": "29046", "warnings": "ACE inhibitor. Avoid potassium supplements without physician approval."},
    "ibuprofen": {"rxcui": "5640", "warnings": "NSAID. Increases bleeding risk when combined with anticoagulants like apixaban."},
}


def _fetch_json(url: str, timeout: int = 6):
    req = urllib.request.Request(url, headers={"User-Agent": "RxVoice/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_drug_metadata(drug_name: str) -> dict:
    entry = {"name": drug_name, "rxcui": None, "warnings": ""}
    try:
        q = urllib.parse.quote(drug_name)
        rx_data = _fetch_json(f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={q}")
        ids = rx_data.get("idGroup", {}).get("rxnormId", [])
        if ids:
            entry["rxcui"] = ids[0]
    except Exception:
        pass

    try:
        q = urllib.parse.quote(drug_name.split("-")[0])
        fda_data = _fetch_json(f"https://api.fda.gov/drug/label.json?search=openfda.generic_name:{q}&limit=1")
        results = fda_data.get("results", [])
        if results:
            warns = results[0].get("warnings") or results[0].get("boxed_warning") or []
            if warns:
                entry["warnings"] = warns[0][:300].strip()
    except Exception:
        pass

    fb = FALLBACK_DRUGS.get(drug_name, {})
    if not entry["rxcui"]:
        entry["rxcui"] = fb.get("rxcui", "unknown")
    if not entry["warnings"]:
        entry["warnings"] = fb.get("warnings", "Follow prescriber instructions carefully.")
    return entry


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


def build_all(fetch_live: bool = False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    drugs_cache = {}
    for drug in TARGET_DRUGS:
        if fetch_live:
            drugs_cache[drug] = fetch_drug_metadata(drug)
        else:
            fb = FALLBACK_DRUGS.get(drug, {"rxcui": "unknown", "warnings": "Follow prescriber instructions."})
            drugs_cache[drug] = {"name": drug, "rxcui": fb["rxcui"], "warnings": fb["warnings"]}

    (DATA_DIR / "drugs_cache.json").write_text(json.dumps(drugs_cache, indent=2), encoding="utf-8")
    (DATA_DIR / "lasa_pairs.json").write_text(json.dumps(LASA_PAIRS, indent=2), encoding="utf-8")
    (DATA_DIR / "pronunciation_lexicon.json").write_text(json.dumps(PHONETIC_LEXICON, indent=2), encoding="utf-8")
    init_sqlite_db(DATA_DIR / "pharmacy.db")
    print(f"Built RxVoice data assets in {DATA_DIR}")


if __name__ == "__main__":
    build_all(fetch_live=False)
