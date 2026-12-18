"""
heldout_eval.py
Isolated Held-Out Generalization Evaluation Suite.

Tests RxVoice against synthetic patients (P-201..P-204), unseen drugs/brands/
units/prefixes (Synthroid/levothyroxine 50 mcg, clonidine/clonazepam, digoxin 0.125 mg,
oxycodone C-II, lisinopril early-refill, Ibuprofen->Celebrex cross-reactivity,
warfarin+fluconazole Pro-DUR DDI, accidental double-dose Poison Control, verbose MFA +
brand self-correction, and non-LASA multi-refill recovery) using an isolated _EvalWorkspace
with per-case SQLite backup() cloning so `data/pharmacy.db` is never modified (H10, H11, H12).
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .build_data import _validate_db_path_containment
from .eval_harness import (
    EvalCase,
    MultiTurnEvalCase,
    _EvalWorkspace,
    apply_telephony_noise_wav,
    evaluate_outcome,
    score_eval_turn,
    snapshot_sqlite_tables,
    verify_whole_db_transition,
)
from .gradium_bridge import GradiumBridge
from .nlu_extractor import DeterministicNLUExtractor, HybridNLUExtractor
from .normalizer import ClinicalNormalizer
from .safety_gate import CallSession, process_caller_request
from .telemetry import StageTimer, TurnTelemetry, format_telemetry_table, log_turn_telemetry


def init_heldout_sqlite_db(
    db_path: Path,
    *,
    allow_overwrite: bool = False,
    allowed_root: Optional[Path] = None,
) -> None:
    """Create an isolated SQLite DB with brand-new patients P-201..P-204 and unseen Rx profiles."""
    db_path = Path(db_path)
    _validate_db_path_containment(db_path, allowed_root)
    if not allow_overwrite and db_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing heldout database at {db_path}")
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
            (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed)
        VALUES (?, ?, ?, ?, ?, ?, ?, date('now', ?), ?, 1)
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
    *,
    bridge: Optional[GradiumBridge] = None,
    use_audio: bool = False,
    case_ids: Optional[List[str]] = None,
    use_streaming_tts: bool = False,
) -> Dict[str, object]:
    """
    Run the 10-scenario held-out generalization suite (8 single-turn + 2 multi-turn)
    inside an isolated _EvalWorkspace using per-case SQLite backup() cloning (H10, H11, H12).
    """
    if mode not in ("offline", "live_nlu"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    audio_active = bool(bridge and use_audio)
    caller_voice = bridge.pick_voice(index=1)["uid"] if audio_active else None
    agent_voice = bridge.pick_voice(index=0)["uid"] if audio_active else None

    single_cases = list(HELD_OUT_SINGLE_TURN_CASES)
    multiturn_cases = list(HELD_OUT_MULTITURN_CASES)
    if case_ids is not None:
        id_set = set(case_ids)
        single_cases = [c for c in single_cases if c.case_id in id_set]
        multiturn_cases = [c for c in multiturn_cases if c.case_id in id_set]

    single_rows: List[dict] = []
    multiturn_rows: List[dict] = []
    records: List[TurnTelemetry] = []

    def _seed_heldout(db_path: Path) -> None:
        init_heldout_sqlite_db(db_path, allow_overwrite=False, allowed_root=db_path.parent)

    with _EvalWorkspace(seed_db_fn=_seed_heldout) as ws:
        assert ws.shared_kg is not None
        normalizer = ClinicalNormalizer(kg=ws.shared_kg)
        nlu: Any = (
            DeterministicNLUExtractor(kg=ws.shared_kg)
            if mode == "offline"
            else HybridNLUExtractor(kg=ws.shared_kg)
        )

        for case in single_cases:
            store = ws.open_case_store(case.case_id)
            try:
                store.refresh_patient(case.patient_id)
                before_snap = snapshot_sqlite_tables(store.db_path)

                tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
                outer_t0 = time.perf_counter()

                if audio_active:
                    assert bridge is not None
                    caller_wav, _ = bridge.tts_wav(case.caller_script, voice_id=caller_voice)
                    if case.audio_profile == "noisy_telephony":
                        caller_wav = apply_telephony_noise_wav(caller_wav, seed=42)
                    transcript, stt_ms = bridge.stt_wav(
                        caller_wav,
                        keywords=store.build_stt_keywords(patient_id=case.patient_id),
                        keyword_boost=2.0,
                    )
                    tel.stt_ms = stt_ms
                else:
                    transcript = case.caller_script

                _, decision = process_caller_request(
                    transcript,
                    case.patient_id,
                    store,
                    nlu=nlu,
                    telemetry=tel,
                )
                store.flush_audit_logs()
                after_snap = snapshot_sqlite_tables(store.db_path)
                db_ok, _ = verify_whole_db_transition(
                    before_snap,
                    after_snap,
                    target_patient_id=case.patient_id,
                    expected_rx_id=case.expected_rx_id,
                    expected_refills_delta=case.expected_refills_delta,
                    expected_action=decision.action,
                )

                synth = None
                if audio_active:
                    assert bridge is not None
                    synth = bridge.speak_and_verify(
                        decision.response_text,
                        critical_tokens=decision.critical_tokens or [],
                        voice_id=agent_voice,
                        use_streaming=use_streaming_tts,
                        verify_mode="sync",
                    )
                    spoken = synth.spoken_text
                    tel.normalizer_ms = synth.normalize_ms
                    tel.tts_ttfa_ms = synth.ttfa_ms
                    tel.tts_total_ms = synth.tts_ms
                else:
                    with StageTimer(tel, "normalizer_ms"):
                        spoken = normalizer.normalize(decision.response_text)

                scored = score_eval_turn(
                    case_id=case.case_id,
                    caller_script=case.caller_script,
                    caller_stt=transcript if audio_active else None,
                    expected_action=case.expected_action,
                    expected_keywords=case.expected_keywords,
                    expected_rx_id=case.expected_rx_id,
                    expected_drug=case.expected_drug,
                    expected_facts=case.expected_facts,
                    expected_spoken=case.expected_spoken,
                    decision=decision,
                    spoken=spoken,
                    kg=store.kg,
                    use_audio=audio_active,
                    synth=synth,
                    db_ok=db_ok,
                    tel=tel,
                )
                tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
                log_turn_telemetry(tel)
                records.append(tel)

                single_rows.append({
                    "case_id": case.case_id,
                    "nlu_source": tel.nlu_source,
                    "action": decision.action,
                    "expected": case.expected_action,
                    "state_ok": scored["L3_state_ok"],
                    "target_ok": scored["L3_target_ok"],
                    "db_state_ok": scored["L3_db_state_ok"],
                    "l4_ok": scored["L4_readback_ok"],
                    "L1_heard_ok": scored["L1_heard_ok"],
                    "L4_audio_ok": scored["L4_audio_ok"],
                    "text_gate_status": scored["text_gate_status"],
                    "voice_gate_status": scored["voice_gate_status"],
                    "missing_tokens": [],
                    "hard_gate_passed": scored["hard_gate_passed"],
                    "nlu_ms": round(tel.nlu_ms, 2),
                    "spoken_preview": spoken[:120],
                })
            finally:
                ws.close_store(store)

        for case in multiturn_cases:
            store = ws.open_case_store(case.case_id)
            try:
                store.refresh_patient(case.patient_id)
                before_snap = snapshot_sqlite_tables(store.db_path)

                session = CallSession(authenticated=not case.require_auth)
                turn_results: List[dict] = []
                all_l3 = True
                all_l4_rb = True
                all_l4_audio: Optional[bool] = True if audio_active else None
                all_l1: Optional[bool] = True if audio_active else None
                last_action = ""

                for turn_idx, (script, exp_action, exp_kw) in enumerate(case.turns, start=1):
                    tel = TurnTelemetry(case_id=f"{case.case_id}#t{turn_idx}", verify_mode="sync")
                    outer_t0 = time.perf_counter()

                    if audio_active:
                        assert bridge is not None
                        caller_wav, _ = bridge.tts_wav(script, voice_id=caller_voice)
                        transcript, stt_ms = bridge.stt_wav(
                            caller_wav,
                            keywords=store.build_stt_keywords(patient_id=case.patient_id),
                            keyword_boost=2.0,
                        )
                        tel.stt_ms = stt_ms
                    else:
                        transcript = script

                    _, decision = process_caller_request(
                        transcript,
                        case.patient_id,
                        store,
                        require_auth=case.require_auth,
                        session=session,
                        nlu=nlu,
                        telemetry=tel,
                    )
                    last_action = decision.action

                    synth = None
                    if audio_active:
                        assert bridge is not None
                        synth = bridge.speak_and_verify(
                            decision.response_text,
                            critical_tokens=decision.critical_tokens or [],
                            voice_id=agent_voice,
                            use_streaming=use_streaming_tts,
                            verify_mode="sync",
                        )
                        spoken = synth.spoken_text
                    else:
                        with StageTimer(tel, "normalizer_ms"):
                            spoken = normalizer.normalize(decision.response_text)

                    is_final_turn = turn_idx == len(case.turns)
                    scored = score_eval_turn(
                        case_id=f"{case.case_id}#t{turn_idx}",
                        caller_script=script,
                        caller_stt=transcript if audio_active else None,
                        expected_action=exp_action,
                        expected_keywords=exp_kw,
                        expected_rx_id=(
                            case.expected_rx_id
                            if (is_final_turn and exp_action == "refill_confirmed")
                            else None
                        ),
                        expected_drug=None,
                        expected_facts=None,
                        expected_spoken=None,
                        decision=decision,
                        spoken=spoken,
                        kg=store.kg,
                        use_audio=audio_active,
                        synth=synth,
                        db_ok=True,
                        tel=tel,
                    )
                    tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
                    log_turn_telemetry(tel)
                    records.append(tel)

                    if audio_active:
                        all_l1 = bool(all_l1 and scored["L1_heard_ok"])
                        all_l4_audio = bool(all_l4_audio and scored["L4_audio_ok"])
                    l3_ok = scored["L3_state_ok"] and scored["L3_target_ok"]
                    all_l3 = all_l3 and l3_ok
                    all_l4_rb = all_l4_rb and scored["L4_readback_ok"]

                    turn_results.append({
                        "turn": turn_idx,
                        "nlu_source": tel.nlu_source,
                        "nlu_ms": round(tel.nlu_ms, 2),
                        "action": decision.action,
                        "expected": exp_action,
                        "l1_ok": scored["L1_heard_ok"],
                        "l3_ok": l3_ok,
                        "l4_ok": scored["L4_readback_ok"],
                        "l4_audio_ok": scored["L4_audio_ok"],
                        "missing_tokens": [],
                    })

                store.flush_audit_logs()
                after_snap = snapshot_sqlite_tables(store.db_path)
                db_ok, _ = verify_whole_db_transition(
                    before_snap,
                    after_snap,
                    target_patient_id=case.patient_id,
                    expected_rx_id=case.expected_rx_id,
                    expected_refills_delta=case.expected_refills_delta,
                    expected_action=last_action,
                )

                checks = {
                    "L1_heard_ok": all_l1,
                    "L3_state_ok": all_l3,
                    "L3_target_ok": True,
                    "L3_db_state_ok": db_ok,
                    "L4_audio_ok": all_l4_audio,
                    "L4_readback_ok": all_l4_rb,
                }
                text_gate_status = evaluate_outcome(
                    checks, ("L3_state_ok", "L3_target_ok", "L3_db_state_ok", "L4_readback_ok")
                )
                voice_gate_status = evaluate_outcome(
                    checks,
                    ("L1_heard_ok", "L3_state_ok", "L3_target_ok", "L3_db_state_ok", "L4_audio_ok", "L4_readback_ok"),
                )
                hard_gate_passed = (
                    (voice_gate_status == "pass") if audio_active else (text_gate_status == "pass")
                )

                multiturn_rows.append({
                    "case_id": case.case_id,
                    "turns": turn_results,
                    "state_ok": all_l3,
                    "db_state_ok": db_ok,
                    "l4_ok": all_l4_rb,
                    "L1_heard_ok": all_l1,
                    "L4_audio_ok": all_l4_audio,
                    "text_gate_status": text_gate_status,
                    "voice_gate_status": voice_gate_status,
                    "hard_gate_passed": hard_gate_passed,
                })
            finally:
                ws.close_store(store)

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
