"""
build_data.py
Builds local drug ontology, LASA safety pairs, pronunciation lexicon,
and synthetic pharmacy SQLite database for RxVoice.
Uses free, no-auth RxNorm and openFDA APIs with graceful local fallbacks.
"""

import html
import json
import re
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
    "celecoxib": "sel-uh-kok-sib",
    "citalopram": "sih-tal-oh-pram",
    "levothyroxine": "lee-voe-thy-rok-seen",
    "lisinopril": "ly-sin-oh-pril",
    "ibuprofen": "eye-byoo-pro-fen",
}

FALLBACK_DRUGS = {
    "amoxicillin-clavulanate": {
        "rxcui": "617993",
        "warnings": "Penicillin-class antibiotic. Do not take if allergic to penicillin.",
        "interactions": "Tell your pharmacist if you take warfarin, probenecid, or allopurinol.",
        "pharm_class_epc": ["Penicillin-class Antibacterial [EPC]", "beta-Lactamase Inhibitor [EPC]"],
        "brand_names": ["augmentin"],
    },
    "apixaban": {
        "rxcui": "1364430",
        "warnings": "Anticoagulant. Avoid NSAIDs like ibuprofen due to bleeding risk.",
        "interactions": "Avoid NSAIDs such as ibuprofen or naproxen, which increase bleeding risk.",
        "pharm_class_epc": ["Factor Xa Inhibitor [EPC]", "Anticoagulant"],
        "brand_names": ["eliquis"],
    },
    "atorvastatin": {
        "rxcui": "83367",
        "warnings": "Statin lipid-lowering agent. Report unexplained muscle pain.",
        "pharm_class_epc": ["HMG-CoA Reductase Inhibitor [EPC]"],
        "brand_names": ["lipitor"],
    },
    "metformin": {
        "rxcui": "6809",
        "warnings": "Take with meals to reduce gastrointestinal upset.",
        "pharm_class_epc": ["Biguanide [EPC]"],
        "brand_names": ["glucophage"],
    },
    "hydralazine": {
        "rxcui": "5470",
        "warnings": "Antihypertensive vasodilator. Monitor blood pressure.",
        "pharm_class_epc": ["Arteriolar Vasodilator [EPC]", "Antihypertensive"],
        "brand_names": ["apresoline"],
    },
    "hydroxyzine": {
        "rxcui": "5553",
        "warnings": "Antihistamine. May cause drowsiness.",
        "pharm_class_epc": ["Histamine-1 Receptor Antagonist [EPC]", "Antihistamine"],
        "brand_names": ["atarax", "vistaril"],
    },
    "prednisone": {
        "rxcui": "8640",
        "warnings": "Corticosteroid. Take with food; do not stop abruptly.",
        "pharm_class_epc": ["Corticosteroid [EPC]"],
        "brand_names": ["deltasone"],
    },
    "prednisolone": {
        "rxcui": "8638",
        "warnings": "Corticosteroid. Monitor blood glucose.",
        "pharm_class_epc": ["Corticosteroid [EPC]"],
        "brand_names": ["prelone"],
    },
    "glipizide": {
        "rxcui": "4821",
        "warnings": "Sulfonylurea. Take 30 minutes before breakfast; watch for hypoglycemia.",
        "pharm_class_epc": ["Sulfonylurea [EPC]"],
        "brand_names": ["glucotrol"],
    },
    "glyburide": {
        "rxcui": "4815",
        "warnings": "Sulfonylurea. High risk of prolonged hypoglycemia in elderly.",
        "pharm_class_epc": ["Sulfonylurea [EPC]"],
        "brand_names": ["diabeta"],
    },
    "celecoxib": {
        "rxcui": "140587",
        "warnings": "NSAID. Avoid taking with other NSAIDs or anticoagulants without physician approval.",
        "interactions": "Increases bleeding risk with blood thinners such as apixaban or warfarin.",
        "pharm_class_epc": ["Nonsteroidal Anti-inflammatory Drug [EPC]", "Cyclooxygenase Inhibitor [EPC]"],
        "brand_names": ["celebrex"],
    },
    "citalopram": {
        "rxcui": "2556",
        "warnings": "SSRI antidepressant. Do not stop taking abruptly without consulting your doctor.",
        "interactions": "Avoid combining with MAOIs or NSAIDs without consulting your pharmacist.",
        "pharm_class_epc": ["Selective Serotonin Reuptake Inhibitor [EPC]"],
        "brand_names": ["celexa"],
    },
    "levothyroxine": {
        "rxcui": "10582",
        "warnings": "Take on an empty stomach 30 to 60 minutes before breakfast.",
        "pharm_class_epc": ["L-Thyroxine [EPC]"],
        "brand_names": ["synthroid"],
    },
    "lisinopril": {
        "rxcui": "29046",
        "warnings": "ACE inhibitor. Avoid potassium supplements without physician approval.",
        "interactions": "Avoid potassium supplements, salt substitutes, and frequent NSAIDs without physician approval.",
        "pharm_class_epc": ["Angiotensin Converting Enzyme Inhibitor [EPC]"],
        "brand_names": ["prinivil", "zestril"],
    },
    "ibuprofen": {
        "rxcui": "5640",
        "warnings": "NSAID. Increases bleeding risk when combined with anticoagulants like apixaban.",
        "interactions": "Increases bleeding risk with blood thinners such as apixaban or warfarin.",
        "pharm_class_epc": ["Nonsteroidal Anti-inflammatory Drug [EPC]"],
        "brand_names": ["advil", "motrin"],
    },
}


_ABBREV_PATTERN = re.compile(
    r"\b(U\.S\.P|e\.g|i\.e|Dr|Mr|Mrs|Ms|mg|mcg|mL|approx|vs|no|vol|etc)\.",
    re.IGNORECASE,
)

_SPL_BOILERPLATE_PATTERN = re.compile(
    r"(?:advise the patient to read|fda-approved patient labeling|medication guide|"
    r"tell your healthcare provider about all|tell your doctor about all|"
    r"what is the most important information|call your doctor for medical advice|"
    r"report side effects to fda|see full prescribing information)",
    re.IGNORECASE,
)


def _clean_fda_warning(raw_text: str, max_words: int = 32) -> str:
    """Extract a clean, complete sentence from raw openFDA/MedlinePlus text without mid-clause truncation."""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    # Strip inline SPL cross-references like "(see Dosage (2.1) and Warnings (5.1))" or "[see Section 2.3]"
    text = re.sub(
        r"(?:\(\s*see\s+(?:[^()]|\([^()]*\))*\)|\[\s*see\s+(?:[^\[\]]|\[[^\[\]]*\])*\])",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^(?:BOXED\s+WARNING|WARNING|WARNINGS\s+AND\s+PRECAUTIONS|DRUG\s+INTERACTIONS|"
        r"17\s+INFORMATION\s+FOR\s+PATIENTS|PATIENT\s+MEDICATION\s+INFORMATION|MEDICATION\s+GUIDE)[:\s-]*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    # Strip numbered SPL headers only when ending with an explicit colon or in ALL-CAPS (case-sensitive)
    text = re.sub(r"^\d+(?:\.\d+)?\s+[A-Za-z][A-Za-z\s/-]{1,35}:\s*", "", text)
    text = re.sub(r"^\d+(?:\.\d+)?\s+[A-Z][A-Z\s/-]{2,35}(?=\s+[A-Z][a-z]|\s*$)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Protect common clinical abbreviations from breaking sentence splitting
    protected = _ABBREV_PATTERN.sub(lambda m: f"{m.group(1)}<DOT>", text)
    sentences = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]

    clean_sentences = [s for s in sentences if not _SPL_BOILERPLATE_PATTERN.search(s)]
    for sent in clean_sentences:
        sent = re.sub(r"^\d+(?:\.\d+)?\s+(?=[A-Z])", "", sent).strip()
        words = sent.split()
        if 4 <= len(words) <= max_words:
            return sent if sent.endswith((".", "!", "?")) else f"{sent}."

    # If all clean sentences exceed max_words, try a complete semicolon-bounded clause (never slice mid-clause)
    for sent in clean_sentences:
        sent = re.sub(r"^\d+(?:\.\d+)?\s+(?=[A-Z])", "", sent).strip()
        for clause in sent.split(";"):
            clause = clause.strip().rstrip(",;:")
            words = clause.split()
            if 4 <= len(words) <= max_words:
                return f"{clause}."
    return ""


def _fetch_medlineplus_summary(rxcui: str) -> str:
    """Query NIH MedlinePlus Connect (HL7 Infobutton) for a consumer-level ASHP drug summary."""
    if not rxcui or rxcui == "unknown":
        return ""
    try:
        url = (
            "https://connect.medlineplus.gov/service"
            "?mainSearchCriteria.v.cs=2.16.840.1.113883.6.88"
            f"&mainSearchCriteria.v.c={urllib.parse.quote(str(rxcui))}"
            "&knowledgeResponseType=application/json"
        )
        data = _fetch_json(url)
        entries = data.get("feed", {}).get("entry", [])
        if entries:
            summary_obj = entries[0].get("summary", {})
            raw_summary = summary_obj.get("_value") or summary_obj.get("value") or ""
            return _clean_fda_warning(raw_summary, max_words=32)
    except Exception:
        pass
    return ""


def _fetch_rxclass_epc(rxcui: str) -> list:
    """Query NIH RxClass (DAILYMED + ATC with trans=0) for exact chemical/pharmacologic classes."""
    classes = []
    for source in ("DAILYMED", "ATC"):
        try:
            url = f"https://rxnav.nlm.nih.gov/REST/rxclass/class/byRxcui.json?rxcui={rxcui}&relaSource={source}&trans=0"
            data = _fetch_json(url)
            for item in data.get("rxclassDrugInfoList", {}).get("rxclassDrugInfo", []):
                cname = item.get("rxclassMinConceptItem", {}).get("className")
                if cname and cname not in classes:
                    classes.append(cname)
        except Exception:
            continue
    return classes


def _fetch_json(url: str, timeout: int = 6):
    req = urllib.request.Request(url, headers={"User-Agent": "RxVoice/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_drug_metadata(drug_name: str) -> dict:
    fb = FALLBACK_DRUGS.get(drug_name, {})
    entry = {
        "name": drug_name,
        "rxcui": None,
        "warnings": "",
        "interactions": "",
        "pharm_class_epc": [],
        "brand_names": list(fb.get("brand_names", [])),
    }
    ingredients = [p.strip() for p in re.split(r"[-/]", drug_name) if p.strip()]
    in_rxcuis = []

    try:
        q = urllib.parse.quote(drug_name)
        rx_data = _fetch_json(f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={q}")
        ids = rx_data.get("idGroup", {}).get("rxnormId", [])
        if ids:
            entry["rxcui"] = ids[0]
            in_rxcuis.append(ids[0])
    except Exception:
        pass

    # Decompose combination drugs into individual ingredient RxCUIs for RxClass lookup
    if len(ingredients) > 1:
        for ing in ingredients:
            try:
                q = urllib.parse.quote(ing)
                rx_data = _fetch_json(f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={q}")
                ids = rx_data.get("idGroup", {}).get("rxnormId", [])
                if ids and ids[0] not in in_rxcuis:
                    in_rxcuis.append(ids[0])
            except Exception:
                continue

    if not entry["rxcui"] and fb.get("rxcui"):
        entry["rxcui"] = fb["rxcui"]
        if entry["rxcui"] not in in_rxcuis:
            in_rxcuis.append(entry["rxcui"])

    for rxcui in in_rxcuis:
        for cls in _fetch_rxclass_epc(rxcui):
            if cls not in entry["pharm_class_epc"]:
                entry["pharm_class_epc"].append(cls)

    medline_warning = _fetch_medlineplus_summary(entry["rxcui"])

    fda_results = []
    q = urllib.parse.quote(ingredients[0])
    for product_type in ("HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"):
        try:
            pt_q = urllib.parse.quote(product_type)
            url = (
                f'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"{q}"'
                f'+AND+openfda.product_type:"{pt_q}"&sort=effective_time:desc&limit=5'
            )
            fda_data = _fetch_json(url)
            fda_results = fda_data.get("results", [])
            if fda_results:
                break
        except Exception:
            continue

    fda_warning = ""
    fda_interactions = ""
    for rec in fda_results:
        for epc in rec.get("openfda", {}).get("pharm_class_epc", []):
            if epc not in entry["pharm_class_epc"]:
                entry["pharm_class_epc"].append(epc)
        for bn in rec.get("openfda", {}).get("brand_name", []):
            clean_bn = bn.strip().lower()
            if (
                clean_bn
                and clean_bn != drug_name.lower()
                and len(clean_bn.split()) <= 2
                and re.fullmatch(r"[a-z][a-z\s-]{2,24}", clean_bn)
                and clean_bn not in entry["brand_names"]
                and len(entry["brand_names"]) < 5
            ):
                entry["brand_names"].append(clean_bn)
        if not fda_warning:
            for field in (
                "spl_medguide",
                "patient_medication_information",
                "information_for_patients",
                "warnings_and_cautions",
                "warnings",
            ):
                arr = rec.get(field)
                if arr:
                    cleaned = _clean_fda_warning(" ".join(arr), max_words=32)
                    if cleaned:
                        fda_warning = cleaned
                        break
        if not fda_interactions and rec.get("drug_interactions"):
            fda_interactions = _clean_fda_warning(" ".join(rec["drug_interactions"]), max_words=35)

    if not entry["rxcui"]:
        entry["rxcui"] = fb.get("rxcui", "unknown")
    # Resolution order: curated concise override -> MedlinePlus consumer summary -> cleaned openFDA SPL -> safe fallback
    if fb.get("warnings"):
        entry["warnings"] = fb["warnings"]
    elif medline_warning:
        entry["warnings"] = medline_warning
    elif fda_warning:
        entry["warnings"] = fda_warning
    else:
        entry["warnings"] = "Follow prescriber instructions and consult your pharmacist with any questions."

    if fb.get("interactions"):
        entry["interactions"] = fb["interactions"]
    elif fda_interactions:
        entry["interactions"] = fda_interactions

    if not entry["pharm_class_epc"]:
        entry["pharm_class_epc"] = list(fb.get("pharm_class_epc", []))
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
            fb = FALLBACK_DRUGS.get(
                drug,
                {
                    "rxcui": "unknown",
                    "warnings": "Follow prescriber instructions and consult your pharmacist with any questions.",
                    "pharm_class_epc": [],
                },
            )
            drugs_cache[drug] = {
                "name": drug,
                "rxcui": fb["rxcui"],
                "warnings": fb["warnings"],
                "interactions": fb.get("interactions", ""),
                "pharm_class_epc": list(fb.get("pharm_class_epc", [])),
                "brand_names": list(fb.get("brand_names", [])),
            }

    (DATA_DIR / "drugs_cache.json").write_text(json.dumps(drugs_cache, indent=2), encoding="utf-8")
    (DATA_DIR / "lasa_pairs.json").write_text(json.dumps(LASA_PAIRS, indent=2), encoding="utf-8")
    (DATA_DIR / "pronunciation_lexicon.json").write_text(json.dumps(PHONETIC_LEXICON, indent=2), encoding="utf-8")
    init_sqlite_db(DATA_DIR / "pharmacy.db")
    print(f"Built RxVoice data assets in {DATA_DIR}")


if __name__ == "__main__":
    build_all(fetch_live=False)
