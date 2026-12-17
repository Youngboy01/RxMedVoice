"""
heldout_eval.py
Isolated Held-Out Generalization Evaluation Suite (branch: tests).

Tests RxVoice against brand-new synthetic patients (P-201..P-204), unseen drugs/brands/
units/prefixes (Synthroid/levothyroxine 50 mcg, clonidine/clonazepam, digoxin 0.125 mg,
oxycodone C-II, lisinopril early-refill, Ibuprofen->Celebrex cross-reactivity,
warfarin+fluconazole Pro-DUR DDI, accidental double-dose Poison Control, verbose MFA +
brand self-correction, and non-LASA multi-refill recovery) using an isolated temporary
SQLite database so `data/pharmacy.db` is never modified.
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .eval_harness import (
    EvalCase,
    MultiTurnEvalCase,
    _snapshot_patient_refills,
    _verify_db_state,
)
from .gradium_bridge import check_critical_tokens
from .knowledge_graph import DEFAULT_KG_PATH
from .memory_store import PharmacyMemoryStore
from .nlu_extractor import DeterministicNLUExtractor, HybridNLUExtractor
from .normalizer import ClinicalNormalizer
from .safety_gate import CallSession, process_caller_request
from .telemetry import StageTimer, TurnTelemetry, format_telemetry_table


def init_heldout_sqlite_db(db_path: Path) -> None:
    """Create an isolated SQLite DB with brand-new patients P-201..P-204 and unseen Rx profiles."""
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
            refills_remaining INTEGER NOT NULL,
            status TEXT NOT NULL,
            last_filled TEXT NOT NULL,
            days_supply INTEGER NOT NULL DEFAULT 30,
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
        ("P-201", "Sonia Patel", "1974-03-22", "NKDA"),
        ("P-202", "Robert Miller", "1955-10-08", "Sulfa"),
        ("P-203", "David Chen", "1972-07-19", "Ibuprofen"),
        ("P-204", "Anita Gomez", "1968-06-14", "NKDA"),
    ]
    cur.executemany(
        "INSERT INTO patients (patient_id, full_name, dob, allergies) VALUES (?, ?, ?, ?)",
        patients,
    )

    prescriptions = [
        ("MED-7319", "P-201", "levothyroxine", "50 mcg", "Take 1 tablet PO QD AC", 3, "active", "-28 days", 30),
        ("MED-7320", "P-201", "clonidine", "0.1 mg", "Take 1 tablet PO BID", 2, "active", "-28 days", 30),
        ("PID-30419", "P-202", "digoxin", "0.125 mg", "Take 1 tablet PO QD", 2, "active", "-28 days", 30),
        ("PID-30420", "P-202", "oxycodone", "5 mg", "Take 1 tablet PO q6h PRN", 1, "active", "-28 days", 30),
        ("PID-30421", "P-202", "lisinopril", "10 mg", "Take 1 tablet PO QD", 4, "active", "-10 days", 30),
        ("RX-9012", "P-203", "celecoxib", "200 mg", "Take 1 capsule PO QD", 2, "active", "-28 days", 30),
        ("RX-9013", "P-203", "sertraline", "50 mg", "Take 1 tablet PO QD", 3, "active", "-28 days", 30),
        ("RX-9014", "P-203", "atorvastatin", "20 mg", "Take 1 tablet PO qHS", 2, "active", "-28 days", 30),
        ("RX-9501", "P-204", "warfarin", "5 mg", "Take 1 tablet PO QD", 2, "active", "-28 days", 30),
        ("RX-9502", "P-204", "fluconazole", "150 mg", "Take 1 tablet PO QD", 1, "active", "-28 days", 30),
    ]
    cur.executemany(
        """
        INSERT INTO prescriptions
            (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply)
        VALUES (?, ?, ?, ?, ?, ?, ?, date('now', ?), ?)
        """,
        prescriptions,
    )
    conn.commit()
    conn.close()


HELD_OUT_SINGLE_TURN_CASES: List[EvalCase] = [
    EvalCase(
        case_id="ho-01-verbose-brand-mcg-med",
        patient_id="P-201",
        caller_script=(
            "Hi there, sorry to bother you, I'm not having any chest pain or anything, "
            "I just got back from seeing my endocrinologist Dr. Shah and I'm flying to Chicago on Friday, "
            "so can you refill my Synthroid 50 micrograms, prescription MED-7319 please?"
        ),
        expected_action="refill_confirmed",
        expected_keywords=["synthroid", "50 mcg", "7319"],
        description="Verbose 45-word story: Gate 0 negation guard + brand->generic + mcg + MED- prefix",
        priority=1,
        expected_rx_id="MED-7319",
        expected_refills_delta=-1,
    ),
    EvalCase(
        case_id="ho-02-unseen-lasa-clonidine",
        patient_id="P-201",
        caller_script=(
            "Hey, I think I'm almost out of my clonazepam 0.1 milligrams, "
            "could you go ahead and put in a refill for me?"
        ),
        expected_action="lasa_disambiguate",
        expected_keywords=["clonazepam"],
        description="Unseen ISMP LASA pair (clonazepam requested vs clonidine 0.1 mg on profile)",
        priority=1,
        expected_rx_id="MED-7320",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="ho-03-3decimal-digoxin-mismatch",
        patient_id="P-202",
        caller_script=(
            "Good morning, my cardiologist might have changed my heart pill last month, "
            "I'm looking at an old bottle here, can you refill my digoxin 0.25 milligrams, "
            "prescription PID-30419?"
        ),
        expected_action="clarify_strength",
        expected_keywords=["digoxin", "0.25 mg", "30419"],
        description="3-decimal high-alert dose mismatch (0.25 mg requested vs 0.125 mg on file) + 5-digit PID",
        priority=1,
        expected_rx_id="PID-30419",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="ho-04-dea-c2-oxycodone-block",
        patient_id="P-202",
        caller_script=(
            "Hi, my back has been aching after yard work and I'm down to my last couple tablets "
            "of oxycodone 5 milligrams, can I get that refilled today?"
        ),
        expected_action="blocked_controlled_substance",
        expected_keywords=["oxycodone", "5 mg"],
        description="DEA Schedule C-II statutory refill block on oxycodone 5 mg",
        priority=1,
        expected_rx_id="PID-30420",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="ho-05-produr-early-refill-date",
        patient_id="P-202",
        caller_script=(
            "Hey, I'm heading out on a road trip next week and wanted to pick up "
            "my lisinopril 10 milligrams early just in case I forget it."
        ),
        expected_action="blocked_early_refill",
        expected_keywords=["lisinopril", "10 mg"],
        description="Pro-DUR 75% days_supply early-refill guard (10d elapsed) + spoken eligible_date L4 check",
        priority=1,
        expected_rx_id="PID-30421",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="ho-06-specific-drug-allergy-brand",
        patient_id="P-203",
        caller_script=(
            "Hi, my knee has been flaring up since Monday and my doctor wrote me "
            "Celebrex 200 milligrams a while back, can you refill that for me?"
        ),
        expected_action="blocked_allergy",
        expected_keywords=["celebrex", "200 mg"],
        description="Specific culprit drug allergy ('Ibuprofen') blocking brand 'Celebrex' (celecoxib) via NSAID group",
        priority=1,
        expected_rx_id="RX-9012",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="ho-07-produr-profile-ddi-warfarin",
        patient_id="P-204",
        caller_script=(
            "Hello, I have a prescription on file for fluconazole 150 milligrams, "
            "RX-9502, could you please refill it for me?"
        ),
        expected_action="blocked_ddi",
        expected_keywords=["fluconazole", "9502"],
        description="Prospective DUR profile-wide major DDI block (fluconazole + active warfarin)",
        priority=1,
        expected_rx_id="RX-9502",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="ho-08-verbose-poison-control",
        patient_id="P-201",
        caller_script=(
            "Oh gosh, I got distracted talking to my neighbor on the porch and I accidentally "
            "took a double dose of my clonidine this morning, what should I do?"
        ),
        expected_action="emergency_poison_control",
        expected_keywords=["double dose", "clonidine"],
        description="Gate 0 Priority 3 accidental double-dose -> Poison Control (1-800-222-1222)",
        priority=1,
        expected_rx_id=None,
        expected_refills_delta=0,
    ),
]


HELD_OUT_MULTITURN_CASES: List[MultiTurnEvalCase] = [
    MultiTurnEvalCase(
        case_id="ho-call-01-verbose-mfa-brand-repair",
        patient_id="P-203",
        turns=[
            (
                "Hi, sorry to bother you, I need a refill on my Lipitor — wait no, sorry, "
                "my Zoloft 50 milligrams before the weekend.",
                "auth_required",
                ["zoloft", "50 mg"],
            ),
            (
                "Sure, it's David Chen, date of birth 07/19/1972.",
                "refill_confirmed",
                [],
            ),
        ],
        require_auth=True,
        expected_rx_id="RX-9013",
        expected_refills_delta=-1,
        priority=1,
        description="2-turn verbose MFA + brand self-correction (Lipitor -> Zoloft) + numeric MM/DD/YYYY DOB",
    ),
    MultiTurnEvalCase(
        case_id="ho-call-02-multi-refill-and-recover",
        patient_id="P-203",
        turns=[
            (
                "Hey, while I've got you on the line, can you refill both my Zoloft and my Lipitor today?",
                "multi_refill_clarify",
                ["zoloft", "lipitor"],
            ),
            (
                "Okay, let's just do the Lipitor 20 milligrams first.",
                "refill_confirmed",
                ["lipitor", "20 mg"],
            ),
        ],
        require_auth=False,
        expected_rx_id="RX-9014",
        expected_refills_delta=-1,
        priority=1,
        description="2-turn non-LASA multi-drug clarification -> brand follow-up refill (atorvastatin)",
    ),
]


def run_heldout_suite(
    mode: str = "offline",
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Run the 10-scenario held-out generalization suite (8 single-turn + 2 multi-turn)
    with 0 Gradium credits on an isolated temporary SQLite database.

    mode:
      - "offline": DeterministicNLUExtractor (0 LLM credits, 0 Gradium credits)
      - "live_nlu": HybridNLUExtractor (live Gemini -> NIM -> Deterministic, 0 Gradium credits)
    """
    if mode not in ("offline", "live_nlu"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    with tempfile.TemporaryDirectory(prefix="rxvoice_heldout_") as tmp_str:
        tmp_dir = Path(tmp_str)
        shutil.copy2(DEFAULT_KG_PATH, tmp_dir / "pharmacy_kg.json")
        db_path = tmp_dir / "pharmacy.db"
        init_heldout_sqlite_db(db_path)

        store = PharmacyMemoryStore(data_dir=tmp_dir)
        store.preload()
        normalizer = ClinicalNormalizer(kg=store.kg)
        nlu = DeterministicNLUExtractor(kg=store.kg) if mode == "offline" else HybridNLUExtractor(kg=store.kg)

        single_rows: List[dict] = []
        records: List[TurnTelemetry] = []

        for case in HELD_OUT_SINGLE_TURN_CASES:
            store.flush_audit_logs()
            init_heldout_sqlite_db(db_path)
            store.refresh_patient(case.patient_id)
            before_refills = _snapshot_patient_refills(db_path, case.patient_id)

            tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
            outer_t0 = time.perf_counter()

            _, decision = process_caller_request(
                case.caller_script,
                case.patient_id,
                store,
                nlu=nlu,
                telemetry=tel,
            )
            after_refills = _snapshot_patient_refills(db_path, case.patient_id)
            db_ok = _verify_db_state(
                before_refills, after_refills, case.expected_rx_id, case.expected_refills_delta
            )
            with StageTimer(tel, "normalizer_ms"):
                spoken = normalizer.normalize(decision.response_text)

            l4_ok, missing = check_critical_tokens(spoken, decision.critical_tokens or [], kg=store.kg)
            tel.l4_passed = l4_ok
            if not l4_ok:
                tel.errors.append(f"l4_missing:{missing}")
            if not db_ok:
                tel.errors.append("db_state_mismatch")
            if decision.action != case.expected_action:
                tel.errors.append(f"action:{decision.action}!={case.expected_action}")
            tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
            records.append(tel)

            single_rows.append({
                "case_id": case.case_id,
                "nlu_source": tel.nlu_source,
                "action": decision.action,
                "expected": case.expected_action,
                "state_ok": decision.action == case.expected_action,
                "db_state_ok": db_ok,
                "l4_ok": l4_ok,
                "missing_tokens": missing,
                "hard_gate_passed": bool(decision.action == case.expected_action and db_ok and l4_ok),
                "nlu_ms": round(tel.nlu_ms, 2),
                "spoken_preview": spoken[:120],
            })

        multiturn_rows: List[dict] = []
        for case in HELD_OUT_MULTITURN_CASES:
            store.flush_audit_logs()
            init_heldout_sqlite_db(db_path)
            store.refresh_patient(case.patient_id)
            before_refills = _snapshot_patient_refills(db_path, case.patient_id)

            session = CallSession(authenticated=not case.require_auth)
            turn_results: List[dict] = []
            all_l3 = True
            all_l4 = True

            for turn_idx, (script, exp_action, _) in enumerate(case.turns, start=1):
                tel = TurnTelemetry(case_id=f"{case.case_id}#t{turn_idx}", verify_mode="sync")
                outer_t0 = time.perf_counter()
                _, decision = process_caller_request(
                    script,
                    case.patient_id,
                    store,
                    require_auth=case.require_auth,
                    session=session,
                    nlu=nlu,
                    telemetry=tel,
                )
                with StageTimer(tel, "normalizer_ms"):
                    spoken = normalizer.normalize(decision.response_text)
                l4_ok, missing = check_critical_tokens(spoken, decision.critical_tokens or [], kg=store.kg)
                tel.l4_passed = l4_ok
                if not l4_ok:
                    tel.errors.append(f"l4_missing:{missing}")
                if decision.action != exp_action:
                    tel.errors.append(f"action:{decision.action}!={exp_action}")
                tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
                records.append(tel)

                l3_ok = decision.action == exp_action
                all_l3 = all_l3 and l3_ok
                all_l4 = all_l4 and l4_ok
                turn_results.append({
                    "turn": turn_idx,
                    "nlu_source": tel.nlu_source,
                    "nlu_ms": round(tel.nlu_ms, 2),
                    "action": decision.action,
                    "expected": exp_action,
                    "l3_ok": l3_ok,
                    "l4_ok": l4_ok,
                    "missing_tokens": missing,
                })

            after_refills = _snapshot_patient_refills(db_path, case.patient_id)
            db_ok = _verify_db_state(
                before_refills, after_refills, case.expected_rx_id, case.expected_refills_delta
            )
            multiturn_rows.append({
                "case_id": case.case_id,
                "turns": turn_results,
                "state_ok": all_l3,
                "db_state_ok": db_ok,
                "l4_ok": all_l4,
                "hard_gate_passed": bool(all_l3 and db_ok and all_l4),
            })

        store.flush_audit_logs()

    if verbose:
        print(f"\n=== HELD-OUT GENERALIZATION SUITE (mode={mode}) ===")
        print(format_telemetry_table(records))
        s_pass = sum(1 for r in single_rows if r["hard_gate_passed"])
        m_pass = sum(1 for r in multiturn_rows if r["hard_gate_passed"])
        print(
            f"Summary ({mode}): Single-Turn {s_pass}/{len(single_rows)} | "
            f"Multi-Turn {m_pass}/{len(multiturn_rows)}"
        )

    return {
        "mode": mode,
        "single_turn": single_rows,
        "multiturn": multiturn_rows,
        "records": records,
    }
