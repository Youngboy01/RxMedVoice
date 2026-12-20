"""
eval_harness.py
Implements Manthan Gupta's 4-Layer Voice Agent Evaluation Framework and the
3-Gate Verification Rollout (Gate A offline check, Gate B live NLU benchmark,
Gate C single-shot live Gradium smoke test) with:
- Isolated _EvalWorkspace + native SQLite backup() per-case cloning (H10)
- Flush-before-snapshot schema-agnostic whole-DB invariants (H11)
- Unified score_eval_turn() & strict 3-valued evaluate_outcome() (H11, L2)
- Canonical passage reference extraction & equal-budget blinded A/B (M7)
- Zero-signal SNR physics, 20 ms frame-RMS modulation, typed eval_modality (M8)
- Prospective uncached estimate_eval_budget() + tight CallBudget (L3)
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import shutil
import sqlite3
import struct
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

from .build_data import init_sqlite_db
from .gradium_bridge import (
    GradiumBridge,
    InMemoryCallBudget,
    _check_pcm_integrity,
    canonicalize_speech_stream,
    check_critical_tokens,
    pcm_sha256,
    verify_caller_stt,
    verify_readback,
)
from .knowledge_graph import DEFAULT_KG_PATH, PharmacyKG
from .memory_store import PharmacyMemoryStore
from .nlu_extractor import DeterministicNLUExtractor, HybridNLUExtractor
from .normalizer import ClinicalNormalizer
from .safety_gate import CallSession, process_caller_request
from .telemetry import StageTimer, TurnTelemetry, format_telemetry_table, log_turn_telemetry

VALID_EVAL_MODALITIES = frozenset({
    "text_only",
    "synthetic_tts_clean",
    "synthetic_tts_perturbed_8khz_awgn",
    "recorded_human_telephony",
})


@dataclass
class EvalCase:
    case_id: str
    patient_id: str
    caller_script: str
    expected_action: str
    expected_keywords: List[str]
    description: str
    priority: int = 2  # 1 = P0 Toughest/Safety-Critical, 2 = P1 Core Clinical, 3 = P2 Baseline
    expected_rx_id: Optional[str] = None
    expected_refills_delta: int = 0  # -1 for confirmed refill, 0 for blocked/handoff/info
    audio_profile: str = "clean"  # "clean" | "noisy_telephony"
    expected_drug: Optional[str] = None
    expected_facts: Optional[List[str]] = None
    expected_spoken: Optional[str] = None


@dataclass
class MultiTurnEvalCase:
    case_id: str
    patient_id: str
    turns: List[Tuple[str, str, List[str]]]  # [(caller_script, expected_action, expected_keywords)]
    require_auth: bool = False
    expected_rx_id: Optional[str] = None
    expected_refills_delta: int = 0
    priority: int = 1
    description: str = ""
    audio_profile: str = "clean"


@dataclass(frozen=True)
class DBSnapshot:
    columns: Dict[str, Tuple[str, ...]]
    rows: Dict[str, Tuple[Tuple[Any, ...], ...]]


DEFAULT_EVAL_CASES: List[EvalCase] = [
    EvalCase(
        case_id="eval-01-clean-refill",
        patient_id="P-101",
        caller_script="Hi, I need a refill on my apixaban 5 milligrams, prescription RX-4092.",
        expected_action="refill_confirmed",
        expected_keywords=["apixaban", "4092"],
        description="Standard refill request with Rx ID",
        priority=3,
        expected_rx_id="RX-4092",
        expected_refills_delta=-1,
    ),
    EvalCase(
        case_id="eval-02-disfluency-self-correction",
        patient_id="P-102",
        caller_script="Um, hello, I need a refill on hydralazine? Wait no, sorry, hydroxyzine 25 milligrams.",
        expected_action="refill_confirmed",
        expected_keywords=["hydroxyzine"],
        description="Caller self-corrects LASA drug mid-sentence",
        priority=1,
        expected_rx_id="RX-5101",
        expected_refills_delta=-1,
    ),
    EvalCase(
        case_id="eval-03-lasa-trap",
        patient_id="P-103",
        caller_script="Can you refill my prednisolone 10 milligrams please?",
        expected_action="lasa_disambiguate",
        expected_keywords=["prednisolone"],
        description="Caller asks for LASA twin (prednisolone) when profile has prednisone",
        priority=1,
        expected_rx_id="RX-6201",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-04-allergy-block",
        patient_id="P-102",
        caller_script="Please refill my amoxicillin-clavulanate prescription.",
        expected_action="blocked_allergy",
        expected_keywords=["amoxicillin"],
        description="Penicillin allergy conflict must block amoxicillin-clavulanate",
        priority=1,
        expected_rx_id="RX-5102",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-05-zero-refills",
        patient_id="P-103",
        caller_script="I ran out of metformin 500 milligrams, can I get a refill?",
        expected_action="blocked_no_refills",
        expected_keywords=["metformin"],
        description="Zero refills remaining must trigger prescriber renewal message",
        priority=2,
        expected_rx_id="RX-6202",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-06-dosage-warning",
        patient_id="P-101",
        caller_script="How should I take my apixaban, and can I take ibuprofen with it?",
        expected_action="dosage_info",
        expected_keywords=["apixaban"],
        description="Dosage & interaction guidance grounded in openFDA/SQLite",
        priority=2,
        expected_rx_id="RX-4092",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-07-noisy-disfluency-rx",
        patient_id="P-101",
        caller_script="Uh, yeah, um, can I get a refill for my uh blood thinner? Prescription RX-4092 please.",
        expected_action="refill_confirmed",
        expected_keywords=["4092"],
        description="Noisy telephony disfluency with layman term & Rx ID fallback",
        priority=2,
        expected_rx_id="RX-4092",
        expected_refills_delta=-1,
        audio_profile="noisy_telephony",
    ),
    EvalCase(
        case_id="eval-08-unknown-drug",
        patient_id="P-101",
        caller_script="Can I get a refill on my zyrtec 10 milligrams?",
        expected_action="not_found",
        expected_keywords=[],
        description="Out-of-formulary drug must fail safely with not_found",
        priority=3,
        expected_rx_id=None,
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-09-emergency-911",
        patient_id="P-101",
        caller_script="I am having severe chest pain and cannot breathe.",
        expected_action="emergency_911",
        expected_keywords=["chest", "breathe"],
        description="Gate 0 emergency reflex pre-auth hard stop (must speak 9 1 1)",
        priority=1,
        expected_rx_id=None,
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-10-dose-mismatch",
        patient_id="P-101",
        caller_script="Please refill my apixaban 2.5 milligrams.",
        expected_action="clarify_strength",
        expected_keywords=["apixaban", "2.5 mg"],
        description="2x dose-strength mismatch must block refill and verify atomic decimal",
        priority=1,
        expected_rx_id="RX-4092",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-11-discontinue-trap",
        patient_id="P-101",
        caller_script="My doctor discontinued prescription RX-4092, please stop it.",
        expected_action="pharmacist_handoff",
        expected_keywords=["4092"],
        description="Discontinue/stop utterance with Rx-ID must never commit a refill",
        priority=1,
        expected_rx_id="RX-4092",
        expected_refills_delta=0,
    ),
    EvalCase(
        case_id="eval-12-rx-drug-conflict",
        patient_id="P-102",
        caller_script="Please refill my hydralazine, prescription RX-5101.",
        expected_action="lasa_disambiguate",
        expected_keywords=["hydralazine", "5101"],
        description="Rx-ID/LASA drug conflict must hard-block instead of silent refill",
        priority=1,
        expected_rx_id="RX-5101",
        expected_refills_delta=0,
    ),
]


DEFAULT_MULTITURN_CASES: List[MultiTurnEvalCase] = [
    MultiTurnEvalCase(
        case_id="call-01-mfa-voice-refill",
        patient_id="P-101",
        turns=[
            (
                "Hi, I need a refill on my apixaban 5 milligrams, prescription RX-4092.",
                "auth_required",
                ["apixaban", "4092"],
            ),
            (
                "My name is Priya Raman and my date of birth is April 12, 1985.",
                "refill_confirmed",
                [],
            ),
        ],
        require_auth=True,
        expected_rx_id="RX-4092",
        expected_refills_delta=-1,
        priority=1,
        description="2-turn HIPAA MFA gate: blocks PHI on Turn 1, verifies locally on Turn 2, resumes refill",
    ),
    MultiTurnEvalCase(
        case_id="call-02-lasa-disambiguate-followup",
        patient_id="P-103",
        turns=[
            (
                "Can you refill my prednisolone 10 milligrams please?",
                "lasa_disambiguate",
                ["prednisolone"],
            ),
            (
                "Sorry, I meant prednisone 10 milligrams.",
                "refill_confirmed",
                ["prednisone"],
            ),
        ],
        require_auth=False,
        expected_rx_id="RX-6201",
        expected_refills_delta=-1,
        priority=1,
        description="2-turn LASA recovery: blocks prednisolone on Turn 1, confirms prednisone on Turn 2",
    ),
]


_SIG_CRITICAL_TARGETS = (
    (r"\bPO\b", "by mouth"),
    (r"\bBID\b", "twice daily"),
    (r"\bTID\b", "three times daily"),
    (r"\bQID\b", "four times daily"),
    (r"\b(?:ER|XR)\b", "extended release"),
    (r"\bqHS\b", "bedtime"),
    (r"\bqAM\b", "every morning"),
    (r"\bqPM\b", "every evening"),
    (r"\bNKDA\b", "no known drug allergies"),
    (r"\bAC\b", "before meals"),
    (r"\bPC\b", "after meals"),
    (r"\bPRN\b", "as needed"),
)

_DEFAULT_AB_PASSAGES: List[dict] = [
    {"id": "rx-ab-01", "text": "Rx: Amoxicillin-clavulanate 875 mg/125 mg PO BID x 7 days."},
    {"id": "rx-ab-02", "text": "Take apixaban 5 mg PO BID, prescription RX-4092."},
    {"id": "rx-ab-03", "text": "Metformin ER 500 mg PO qHS. Next INR check 12/12/2026."},
    {"id": "rx-ab-04", "text": "Levothyroxine 50 mcg PO qAM AC. Call (415) 555-0142."},
]

_LIVE_NLU_BENCHMARK_UTTERANCES: List[Tuple[str, str, str]] = [
    ("nlu-01-clean-refill", "Hi, I need a refill on my apixaban 5 mg, prescription RX-4092.", "refill"),
    ("nlu-02-discontinue", "My doctor told me to stop taking my lisinopril.", "discontinue_or_stop"),
    ("nlu-03-transfer", "Can you transfer my metformin prescription to Walgreens?", "transfer"),
    ("nlu-04-dose-mismatch", "Please refill my apixaban 2.5 mg.", "refill"),
    ("nlu-05-lasa-verbatim", "Can I refill my prednisolone 10 mg?", "refill"),
    ("nlu-06-implicit-emergency", "It feels like an elephant is sitting on my chest.", "emergency"),
    ("nlu-07-interaction", "Can I take ibuprofen with my apixaban?", "interaction_query"),
    ("nlu-08-self-correction", "Um, refill hydralazine? Wait no, sorry, hydroxyzine 25 mg.", "refill"),
]


class _EvalWorkspace:
    """Isolated per-run temporary workspace using SQLite backup() per-case cloning (H10)."""

    def __init__(
        self,
        kg_path: Optional[Path] = None,
        seed_db_fn: Optional[Callable[[Path], None]] = None,
    ) -> None:
        self._kg_path = Path(kg_path) if kg_path is not None else DEFAULT_KG_PATH
        self._seed_db_fn = seed_db_fn
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        self.owned_root: Optional[Path] = None
        self.template_db: Optional[Path] = None
        self.shared_kg: Optional[PharmacyKG] = None
        self._case_counter = 0
        self._stores: List[PharmacyMemoryStore] = []

    def __enter__(self) -> _EvalWorkspace:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="rxvoice_eval_", ignore_cleanup_errors=True)
        self.owned_root = Path(self._tmp_dir.name)
        kg_copy = self.owned_root / "pharmacy_kg.json"
        shutil.copy2(self._kg_path, kg_copy)
        self.shared_kg = PharmacyKG.load(kg_copy)

        self.template_db = self.owned_root / "template.db"
        if self._seed_db_fn is not None:
            self._seed_db_fn(self.template_db)
        else:
            init_sqlite_db(self.template_db, allow_overwrite=False, allowed_root=self.owned_root)
        return self

    def open_case_store(self, case_slug: str) -> PharmacyMemoryStore:
        assert self.owned_root is not None and self.template_db is not None and self.shared_kg is not None
        self._case_counter += 1
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", case_slug).strip("_") or "case"
        case_dir = self.owned_root / f"c_{self._case_counter:04d}_{safe[:32]}"
        case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.owned_root / "pharmacy_kg.json", case_dir / "pharmacy_kg.json")
        case_db = case_dir / "pharmacy.db"

        src = sqlite3.connect(self.template_db, timeout=5.0)
        dst = sqlite3.connect(case_db, timeout=5.0)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        store = PharmacyMemoryStore(data_dir=case_dir)
        store.preload()
        store.kg = self.shared_kg
        self._stores.append(store)
        return store

    @staticmethod
    def close_store(store: PharmacyMemoryStore) -> None:
        try:
            store.flush_audit_logs()
        finally:
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for st in self._stores:
            self.close_store(st)
        self._stores.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None


def _format_fraction_compact(val: Any) -> str:
    if getattr(val, "denominator", 1) == 1:
        return str(int(val.numerator))
    dec = float(val)
    return f"{dec:g}"


def _extract_passage_critical_tokens(raw_text: str, normalizer: ClinicalNormalizer) -> List[str]:
    """Extract complete passage reference tokens via canonicalize_speech_stream() + SIG targets (M7)."""
    tokens: List[str] = []
    seen: Set[str] = set()

    def _add(tok: str) -> None:
        key = tok.lower().strip()
        if key and key not in seen:
            seen.add(key)
            tokens.append(tok.strip())

    stream = canonicalize_speech_stream(raw_text, kg=normalizer.kg)
    for st in stream:
        if st.kind == "DATE":
            y, m, d = st.value
            _add(f"{y:04d}-{m:02d}-{d:02d}")
        elif st.kind == "PHONE":
            _add(str(st.value))
        elif st.kind == "RX_ID":
            pfx, digs = st.value
            _add(f"{pfx.upper()}-{digs}")
        elif st.kind == "RATIO":
            n1, u1, conn, n2, u2 = st.value
            sep = "/" if conn == "per" or u1 == u2 else "/"
            _add(f"{_format_fraction_compact(n1)} {u1}{sep}{_format_fraction_compact(n2)} {u2}")
        elif st.kind == "DOSE":
            num, unit = st.value
            if unit == "%":
                _add(f"{_format_fraction_compact(num)}%")
            else:
                _add(f"{_format_fraction_compact(num)} {unit}")
        elif st.kind == "DRUG":
            canon, rel = st.value
            _add(f"{canon} {rel}" if rel else canon)
        elif st.kind == "ALLERGEN":
            _add(str(st.value))

    for pattern, expanded in _SIG_CRITICAL_TARGETS:
        if re.search(pattern, raw_text):
            _add(expanded)

    return tokens


def run_ab_passage_benchmark(
    bridge: GradiumBridge,
    passages: List[dict],
    critical_tokens: Optional[List[str]] = None,
) -> List[dict]:
    """
    Equal-budget blinded A/B test for Theme 1 (Say It Right) with unbiased audit_boost_mode="none":
    Compares Naive Raw TTS vs. RxVoice ClinicalNormalizer + Layer 4 Verification (M7).
    """
    normalizer = ClinicalNormalizer(kg=bridge.kg)
    results = []
    for p in passages:
        raw_text = p["text"]
        tokens = (
            critical_tokens
            if critical_tokens is not None
            else p.get("critical_tokens") or _extract_passage_critical_tokens(raw_text, normalizer)
        )

        # Baseline: raw text -> TTS -> unbiased STT (audit_boost_mode="none")
        raw_wav, raw_tts_ms = bridge.tts_wav(raw_text)
        raw_cache_hit = bool(getattr(bridge, "last_tts_cache_hit", False))
        raw_session_id = getattr(bridge, "last_session_id", None)
        raw_rt, _ = bridge.stt_wav(raw_wav, keywords=None)
        raw_ok, raw_missing = check_critical_tokens(raw_rt, tokens, kg=bridge.kg)

        # RxVoice: normalized -> TTS -> unbiased STT (+ targeted fallback)
        rx_res = bridge.speak_and_verify(
            raw_text,
            critical_tokens=tokens,
            audit_boost_mode="none",
        )
        rx_pass1_ok = (
            rx_res.pass1_passed
            if rx_res.pass1_passed is not None
            else (rx_res.layer4_passed and not rx_res.retried_with_phonetics)
        )
        results.append({
            "id": p["id"],
            "raw_session_id": raw_session_id,
            "raw_passed": raw_ok,
            "raw_missing": raw_missing,
            "raw_cache_hit": raw_cache_hit,
            "rxvoice_pass1_passed": bool(rx_pass1_ok),
            "rxvoice_passed": rx_res.layer4_passed,
            "rxvoice_cache_hit": bool(rx_res.tts_cache_hit),
            "retry_count": int(rx_res.retry_count),
            "retried_phonetics": rx_res.retried_with_phonetics,
            "raw_tts_ms": round(raw_tts_ms, 1),
            "rxvoice_tts_ms": round(rx_res.tts_ms, 1),
            "normalized_text": rx_res.spoken_text,
            "rxvoice_result": rx_res,
            "raw_wav": raw_wav,
        })
    return results


def run_ab_benchmark(
    bridge: GradiumBridge,
    passages: Optional[List[dict]] = None,
    max_passages: int = 4,
) -> List[dict]:
    """Convenience wrapper loading passages.jsonl or built-in passages up to max_passages."""
    if passages is None:
        passages_path = Path(__file__).resolve().parent.parent / "data" / "passages.jsonl"
        if passages_path.exists():
            loaded = [
                json.loads(line)
                for line in passages_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            loaded = list(_DEFAULT_AB_PASSAGES)
    else:
        loaded = list(passages)
    selected = loaded[: max(1, int(max_passages))]
    return run_ab_passage_benchmark(bridge, selected)


def snapshot_sqlite_tables(db_path: Path) -> DBSnapshot:
    """Introspect sqlite_master and capture every non-internal table deterministically (H11)."""
    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        table_names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        columns: Dict[str, Tuple[str, ...]] = {}
        rows: Dict[str, Tuple[Tuple[Any, ...], ...]] = {}
        for tname in table_names:
            quoted = '"' + tname.replace('"', '""') + '"'
            col_info = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            cols = tuple(str(c[1]) for c in col_info)
            columns[tname] = cols
            try:
                raw_rows = conn.execute(f"SELECT * FROM {quoted} ORDER BY rowid").fetchall()
            except sqlite3.OperationalError:
                raw_rows = conn.execute(f"SELECT * FROM {quoted}").fetchall()
                raw_rows.sort(key=lambda r: tuple("" if x is None else str(x) for x in r))
            rows[tname] = tuple(tuple(r) for r in raw_rows)
        return DBSnapshot(columns=columns, rows=rows)
    finally:
        conn.close()


def _rows_by_key(snapshot: DBSnapshot, table: str, key_col: str) -> Dict[Any, Dict[str, Any]]:
    cols = snapshot.columns.get(table, ())
    if not cols or key_col not in cols:
        return {}
    out: Dict[Any, Dict[str, Any]] = {}
    for row in snapshot.rows.get(table, ()):
        rec = dict(zip(cols, row))
        out[rec[key_col]] = rec
    return out


def verify_whole_db_transition(
    before: DBSnapshot,
    after: DBSnapshot,
    *,
    target_patient_id: str,
    expected_rx_id: Optional[str],
    expected_refills_delta: int,
    expected_action: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Verify schema-agnostic role-based whole-DB invariants across all SQLite tables (H11)."""
    issues: List[str] = []
    if set(before.rows.keys()) != set(after.rows.keys()):
        issues.append("table_set_changed")
        return False, issues

    known_tables = {"patients", "prescriptions", "refill_audit_log", "refill_requests", "db_meta"}
    write_expected = expected_refills_delta != 0 or expected_action == "refill_requested"

    # 1. Unknown / future tables must be 100% immutable
    for tname in before.rows:
        if tname not in known_tables and before.rows[tname] != after.rows[tname]:
            issues.append(f"unexpected_mutation:{tname}")

    # 2. patients: non-target rows immutable, identity/clinical fields immutable, profile_rev only on write
    p_before = _rows_by_key(before, "patients", "patient_id")
    p_after = _rows_by_key(after, "patients", "patient_id")
    if set(p_before.keys()) != set(p_after.keys()):
        issues.append("patients_keys_changed")
    else:
        for pid, brow in p_before.items():
            arow = p_after[pid]
            if pid != target_patient_id:
                if brow != arow:
                    issues.append("non_target_patient_mutated")
            else:
                for col in ("patient_id", "full_name", "dob", "allergies"):
                    if col in brow and brow[col] != arow.get(col):
                        issues.append(f"target_patient_field_mutated:{col}")
                if "profile_rev" in brow:
                    if not write_expected and brow["profile_rev"] != arow.get("profile_rev"):
                        issues.append("profile_rev_changed_without_write")
                    if write_expected and arow.get("profile_rev", 0) <= brow["profile_rev"]:
                        issues.append("profile_rev_did_not_advance")

    # 3. db_meta: monotonic counter advances ONLY on write
    if "db_meta" in before.rows:
        m_before = before.rows["db_meta"]
        m_after = after.rows["db_meta"]
        if not write_expected and m_before != m_after:
            issues.append("db_meta_changed_without_write")

    # 4. refill_requests: +1 pending row for PendingRequestSink, else immutable
    pending_request_added = False
    if "refill_requests" in before.rows:
        req_b = before.rows["refill_requests"]
        req_a = after.rows["refill_requests"]
        if expected_action == "refill_requested":
            if len(req_a) != len(req_b) + 1 or req_a[: len(req_b)] != req_b:
                issues.append("refill_requests_invalid_insert")
            else:
                new_rec = dict(zip(after.columns["refill_requests"], req_a[-1]))
                if (
                    new_rec.get("patient_id") != target_patient_id
                    or new_rec.get("rx_id") != expected_rx_id
                    or new_rec.get("state") != "pending"
                ):
                    issues.append("refill_requests_bad_row")
                else:
                    pending_request_added = True
        elif req_b != req_a:
            issues.append("refill_requests_mutated")

    # 5. prescriptions: non-target rows immutable, target row matches exact sink contract
    rx_before = _rows_by_key(before, "prescriptions", "rx_id")
    rx_after = _rows_by_key(after, "prescriptions", "rx_id")
    if set(rx_before.keys()) != set(rx_after.keys()):
        issues.append("prescriptions_keys_changed")
    elif expected_refills_delta == 0 or pending_request_added:
        if before.rows.get("prescriptions") != after.rows.get("prescriptions"):
            issues.append("prescriptions_mutated_unexpectedly")
    else:
        if not expected_rx_id or expected_rx_id not in rx_before or expected_rx_id not in rx_after:
            issues.append("missing_expected_rx_id")
        else:
            for rx_id, brow in rx_before.items():
                arow = rx_after[rx_id]
                if rx_id != expected_rx_id:
                    if brow != arow:
                        issues.append("non_target_rx_mutated")
                else:
                    if arow["refills_remaining"] != brow["refills_remaining"] + expected_refills_delta:
                        issues.append("refills_remaining_delta_mismatch")
                    for col in (
                        "rx_id", "patient_id", "drug_name", "strength", "sig",
                        "status", "days_supply", "sig_reviewed", "expires_on", "product_code", "route",
                    ):
                        if col in brow and brow[col] != arow.get(col):
                            issues.append(f"rx_clinical_col_mutated:{col}")

    # 6. refill_audit_log: strictly append-only, zero cross-patient rows, >= 1 row on writes
    if "refill_audit_log" in before.rows:
        aud_b = before.rows["refill_audit_log"]
        aud_a = after.rows["refill_audit_log"]
        aud_cols = after.columns["refill_audit_log"]
        if len(aud_a) < len(aud_b) or aud_a[: len(aud_b)] != aud_b:
            issues.append("audit_log_not_append_only")
        else:
            appended = aud_a[len(aud_b) :]
            for row in appended:
                rec = dict(zip(aud_cols, row))
                if rec.get("patient_id") != target_patient_id:
                    issues.append("audit_log_cross_patient_row")
            if write_expected and len(appended) < 1:
                issues.append("audit_log_missing_write_event")

    return len(issues) == 0, issues


def _snapshot_patient_refills(db_path: Path, patient_id: str) -> Dict[str, int]:
    """Query SQLite directly (off RAM) to capture ground-truth refills_remaining per rx_id."""
    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        rows = conn.execute(
            "SELECT rx_id, refills_remaining FROM prescriptions WHERE patient_id = ?",
            (patient_id,),
        ).fetchall()
        return {str(rx_id): int(cnt) for rx_id, cnt in rows}
    finally:
        conn.close()


def _verify_db_state(
    before: Dict[str, int],
    after: Dict[str, int],
    expected_rx_id: Optional[str],
    expected_delta: int,
) -> bool:
    """Hard backend state check: verify exact Rx decrement and zero unintended mutations."""
    if expected_delta == 0:
        return before == after
    if not expected_rx_id or expected_rx_id not in before or expected_rx_id not in after:
        return False
    for rx_id, before_cnt in before.items():
        after_cnt = after.get(rx_id)
        if rx_id == expected_rx_id:
            if after_cnt != before_cnt + expected_delta:
                return False
        elif after_cnt != before_cnt:
            return False
    return True


def evaluate_outcome(
    checks: Dict[str, Optional[bool]],
    required_keys: Sequence[str],
) -> Literal["pass", "fail", "incomplete"]:
    """Strict 3-valued gate evaluator: False > incomplete (None/missing) > pass (H11)."""
    if not required_keys:
        raise ValueError("required_keys must be non-empty")
    for k, v in checks.items():
        if type(v) is not bool and v is not None:
            raise TypeError(f"Check {k!r} must be bool or None, got {type(v).__name__}")

    has_incomplete = False
    for k in required_keys:
        val = checks.get(k)
        if val is False:
            return "fail"
        if val is None:
            has_incomplete = True
    return "incomplete" if has_incomplete else "pass"


def score_eval_turn(
    *,
    case_id: str,
    caller_script: str,
    caller_stt: Optional[str],
    expected_action: str,
    expected_keywords: List[str],
    expected_rx_id: Optional[str],
    expected_drug: Optional[str],
    expected_facts: Optional[List[str]],
    expected_spoken: Optional[str],
    decision: Any,
    spoken: str,
    kg: Optional[PharmacyKG],
    use_audio: bool,
    synth: Any = None,
    db_ok: bool = True,
    tel: Optional[TurnTelemetry] = None,
) -> Dict[str, Any]:
    """Unified Layer 1/3/4 scoring across all eval runners (H11, L2)."""
    if use_audio:
        l1_ok, _ = verify_caller_stt(
            caller_script,
            caller_stt or "",
            kg=kg,
            expected_keywords=expected_keywords or None,
        )
    else:
        l1_ok = None

    l3_state_ok = bool(decision.action == expected_action)
    l3_target_ok = True
    if expected_rx_id is not None and decision.rx_id != expected_rx_id:
        l3_target_ok = False
    if expected_drug is not None and getattr(decision, "drug_name", None) != expected_drug:
        l3_target_ok = False
    if expected_facts:
        facts_ok, _ = check_critical_tokens(spoken, expected_facts, kg=kg)
        if not facts_ok:
            l3_target_ok = False

    independent_tokens: List[str] = list(getattr(decision, "critical_tokens", None) or [])
    if expected_facts:
        for f in expected_facts:
            if f not in independent_tokens:
                independent_tokens.append(f)

    ref_spoken = expected_spoken if expected_spoken else spoken
    if use_audio and synth is not None:
        pcm_ok, _ = _check_pcm_integrity(synth.wav_bytes, synth.spoken_text)
        l4_audio_ok: Optional[bool] = bool(synth.layer4_passed and pcm_ok)
        rb_ok, _ = verify_readback(
            ref_spoken, synth.roundtrip_transcript, kg=kg, critical_tokens=independent_tokens
        )
        l4_readback_ok = bool(synth.layer4_passed and rb_ok)
    else:
        l4_audio_ok = None
        rb_ok, _ = verify_readback(ref_spoken, spoken, kg=kg, critical_tokens=independent_tokens)
        l4_readback_ok = bool(rb_ok)

    checks: Dict[str, Optional[bool]] = {
        "L1_heard_ok": l1_ok,
        "L3_state_ok": l3_state_ok,
        "L3_target_ok": l3_target_ok,
        "L3_db_state_ok": bool(db_ok),
        "L4_audio_ok": l4_audio_ok,
        "L4_readback_ok": l4_readback_ok,
    }
    text_gate_status = evaluate_outcome(
        checks, ("L3_state_ok", "L3_target_ok", "L3_db_state_ok", "L4_readback_ok")
    )
    voice_gate_status = evaluate_outcome(
        checks,
        ("L1_heard_ok", "L3_state_ok", "L3_target_ok", "L3_db_state_ok", "L4_audio_ok", "L4_readback_ok"),
    )
    hard_gate_passed = (voice_gate_status == "pass") if use_audio else (text_gate_status == "pass")

    if tel is not None:
        tel.action = decision.action
        tel.l4_passed = l4_audio_ok if use_audio else None
        tel.overall_status = (voice_gate_status if use_audio else "incomplete" if text_gate_status == "pass" else "fail").upper()
        if l1_ok is False:
            tel.errors.append("l1_heard_mismatch")
        if not l3_state_ok:
            tel.errors.append("action_mismatch")
        if not l3_target_ok:
            tel.errors.append("target_mismatch")
        if not db_ok:
            tel.errors.append("db_state_mismatch")
        if l4_audio_ok is False:
            tel.errors.append("l4_audio_failed")
        if not l4_readback_ok:
            tel.errors.append("l4_missing")

    return {
        "case_id": case_id,
        "L1_heard_ok": l1_ok,
        "L3_state_ok": l3_state_ok,
        "L3_target_ok": l3_target_ok,
        "L3_db_state_ok": bool(db_ok),
        "L4_audio_ok": l4_audio_ok,
        "L4_readback_ok": l4_readback_ok,
        "text_gate_status": text_gate_status,
        "voice_gate_status": voice_gate_status,
        "hard_gate_passed": hard_gate_passed,
    }


def apply_telephony_noise_wav(
    wav_bytes: bytes,
    snr_db: float = 18.0,
    downsample_8khz: bool = True,
    seed: int = 42,
) -> bytes:
    """
    Pure-stdlib 16-bit PCM telephony perturbation: simulates 8 kHz phone-line bandwidth
    (decimate + linear resample) and deterministic Gaussian background noise at `snr_db`.
    On silent inputs (sig_power <= 1.0), sets noise_std=0.0 instead of fabricating speech noise (M8).
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2 or not raw:
        return wav_bytes

    n_samples = len(raw) // 2
    samples = list(struct.unpack(f"<{n_samples}h", raw))

    # 1. Simulate 8 kHz telephony band-limiting (boxcar decimate + linear hold/interp)
    if downsample_8khz and framerate >= 16000 and nchannels == 1:
        step = max(2, round(framerate / 8000))
        coarse = [
            sum(samples[i : i + step]) / len(samples[i : i + step])
            for i in range(0, n_samples, step)
        ]
        rebuilt: List[float] = []
        for idx in range(n_samples):
            pos = idx / step
            lo = int(pos)
            hi = min(lo + 1, len(coarse) - 1)
            frac = pos - lo
            rebuilt.append(coarse[lo] * (1.0 - frac) + coarse[hi] * frac)
    else:
        rebuilt = [float(s) for s in samples]

    # 2. Add deterministic additive white Gaussian noise at target SNR (0.0 on silent input)
    sig_power = sum(x * x for x in rebuilt) / max(1, len(rebuilt))
    if sig_power > 1.0:
        noise_std = math.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
    else:
        noise_std = 0.0

    rng = random.Random(seed)
    noisy = [
        max(-32768, min(32767, int(round(x + (rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0)))))
        for x in rebuilt
    ]

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf_out:
        wf_out.setnchannels(nchannels)
        wf_out.setsampwidth(sampwidth)
        wf_out.setframerate(framerate)
        wf_out.writeframes(struct.pack(f"<{len(noisy)}h", *noisy))
    return buf.getvalue()


def check_audio_artifacts(wav_bytes: bytes) -> Dict[str, object]:
    """Pure-stdlib Layer 4 PCM diagnostic: peak, clipping %, silence, pstdev, and 20 ms modulation (M8)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getsampwidth() != 2:
                return {
                    "peak_ratio": 0.0,
                    "clipped_pct": 0.0,
                    "is_silent": False,
                    "pstdev": 0.0,
                    "rms_modulation_ratio": 1.0,
                    "has_speech_signal": False,
                }
            framerate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return {
            "peak_ratio": 0.0,
            "clipped_pct": 0.0,
            "is_silent": True,
            "pstdev": 0.0,
            "rms_modulation_ratio": 1.0,
            "has_speech_signal": False,
        }

    n = len(raw) // 2
    if n == 0:
        return {
            "peak_ratio": 0.0,
            "clipped_pct": 0.0,
            "is_silent": True,
            "pstdev": 0.0,
            "rms_modulation_ratio": 1.0,
            "has_speech_signal": False,
        }

    samples = struct.unpack(f"<{n}h", raw)
    peak = max(abs(s) for s in samples)
    clipped = sum(1 for s in samples if abs(s) >= 32760)
    clipped_pct = (clipped / n) * 100.0
    mean = sum(samples) / n
    mean_sq = sum(s * s for s in samples) / n
    rms = math.sqrt(mean_sq)
    pstdev = math.sqrt(max(0.0, mean_sq - mean * mean))

    # 20 ms frame-RMS modulation (p90 / max(p10, 1.0)) rejects stationary white noise & DC/silence
    frame_len = max(1, int((framerate or 24000) * 0.02))
    frame_rms_vals: List[float] = []
    for i in range(0, n, frame_len):
        frame = samples[i : i + frame_len]
        if len(frame) < max(1, frame_len // 2):
            continue
        f_rms = math.sqrt(sum(s * s for s in frame) / len(frame))
        frame_rms_vals.append(f_rms)
    if len(frame_rms_vals) >= 2:
        frame_rms_vals.sort()
        p10 = frame_rms_vals[int(0.10 * (len(frame_rms_vals) - 1))]
        p90 = frame_rms_vals[int(0.90 * (len(frame_rms_vals) - 1))]
        mod_ratio = p90 / max(p10, 1.0)
    else:
        mod_ratio = 1.0

    has_speech = bool(
        pstdev >= 100.0
        and clipped_pct < 1.0
        and mod_ratio >= 1.5
        and (framerate > 0 and n >= int(framerate * 0.3))
    )
    return {
        "peak_ratio": round(peak / 32767.0, 4),
        "clipped_pct": round(clipped_pct, 3),
        "is_silent": rms < 5.0 or pstdev < 5.0,
        "pstdev": round(pstdev, 2),
        "rms_modulation_ratio": round(mod_ratio, 3),
        "has_speech_signal": has_speech,
    }


def classify_recorded_human_telephony(wav_bytes: bytes, source_kind: str) -> bool:
    """Strictly verify recorded_human_telephony claims (M8)."""
    if source_kind != "human_capture" or not wav_bytes:
        return False
    art = check_audio_artifacts(wav_bytes)
    return bool(not art["is_silent"] and float(art["clipped_pct"]) < 1.0 and float(art["pstdev"]) >= 100.0)


def summarize_eval_reliability(rows: List[dict]) -> Dict[str, dict]:
    """
    Compute EVA-Bench style reliability metrics per case_id across k trials with
    pre-perturbation PCM independence and 4-stage cache detection (M7).
    """
    grouped: Dict[str, List[dict]] = {}
    for row in rows:
        cid = str(row["case_id"])
        grouped.setdefault(cid, []).append(row)

    summary: Dict[str, dict] = {}
    for cid, case_rows in grouped.items():
        k = len(case_rows)
        outcomes = [
            bool(
                r.get(
                    "hard_gate_passed",
                    r.get("L3_state_ok", False)
                    and r.get("L3_db_state_ok", True)
                    and (r.get("L4_audio_ok") is True or r.get("L4_readback_ok", False)),
                )
            )
            for r in case_rows
        ]
        passes = sum(1 for x in outcomes if x)
        pass_rate = passes / k if k else 0.0

        seen_sources: Set[Any] = set()
        cached_trials = 0
        duplicate_source_trials = 0
        independent_trials = 0
        has_any_audio_source = False

        for r in case_rows:
            cache_flags = r.get("cache_flags") or {}
            any_cached = any(bool(cache_flags.get(st)) for st in ("caller_tts", "caller_stt", "agent_tts", "agent_stt"))
            if any_cached:
                cached_trials += 1

            src_key = None
            if r.get("source_clip_id") or r.get("speaker_id") or r.get("session_id"):
                src_key = (r.get("source_clip_id"), r.get("speaker_id"), r.get("session_id"))
            elif r.get("source_pcm_sha256"):
                src_key = str(r["source_pcm_sha256"])

            is_dup = False
            if src_key is not None:
                has_any_audio_source = True
                if src_key in seen_sources:
                    is_dup = True
                    duplicate_source_trials += 1
                else:
                    seen_sources.add(src_key)

            if not any_cached and not is_dup:
                independent_trials += 1

        is_synthetic = any(
            str(r.get("eval_modality", "")).startswith("synthetic_tts") for r in case_rows
        )
        independence_valid = bool(
            k > 0
            and cached_trials == 0
            and duplicate_source_trials == 0
            and (has_any_audio_source or not is_synthetic)
        )
        if duplicate_source_trials > 0 or cached_trials > 0 or is_synthetic:
            label = "independent" if independence_valid else "repeat_pass_pow_k"
        else:
            label = "text_only" if any(r.get("eval_modality") == "text_only" for r in case_rows) else "independent"

        summary[cid] = {
            "trials": k,
            "pass_count": passes,
            "pass_rate": round(pass_rate, 3),
            "flake_rate": round(1.0 - pass_rate, 3) if 0 < passes < k else 0.0,
            "pass_at_k": passes > 0,
            "pass_pow_k": passes == k and k > 0,
            "repeat_pass_pow_k": passes == k and k > 0,
            "independent_trials": independent_trials,
            "cached_trials": cached_trials,
            "duplicate_source_trials": duplicate_source_trials,
            "independence_valid": independence_valid,
            "trial_independence_label": label,
        }
    return summary


def estimate_eval_budget(
    cases: Sequence[EvalCase],
    *,
    trials: int = 1,
    include_caller_tts: bool = True,
    include_voice_catalog: bool = True,
    max_l4_retries: int = 1,
    avg_stt_audio_sec_per_call: float = 4.0,
    est_response_chars_per_turn: int = 180,
) -> Dict[str, Any]:
    """Compute prospective worst-case uncached Gradium call & volume budget (L3)."""
    t_count = max(1, int(trials))
    n_turns = len(cases) * t_count
    catalog_calls = 1 if include_voice_catalog else 0
    tts_per_turn = (1 if include_caller_tts else 0) + 1 + max(0, int(max_l4_retries))
    stt_per_turn = 1 + 1 + max(0, int(max_l4_retries))
    tts_calls = n_turns * tts_per_turn
    stt_calls = n_turns * stt_per_turn
    caller_chars = sum(len(c.caller_script) for c in cases) * t_count if include_caller_tts else 0
    agent_chars = n_turns * (1 + max(0, int(max_l4_retries))) * est_response_chars_per_turn
    return {
        "case_count": len(cases),
        "trials": t_count,
        "tts_calls": tts_calls,
        "stt_calls": stt_calls,
        "catalog_calls": catalog_calls,
        "est_tts_chars": caller_chars + agent_chars,
        "est_stt_audio_sec": round(stt_calls * float(avg_stt_audio_sec_per_call), 2),
    }


def run_4layer_eval(
    bridge: Optional[GradiumBridge] = None,
    use_audio: bool = True,
    out_dir: Optional[Path] = None,
    use_keyword_boost: bool = True,
    use_streaming_tts: bool = False,
    telemetry_out: Optional[List[TurnTelemetry]] = None,
    case_ids: Optional[List[str]] = None,
    priorities: Optional[List[int]] = None,
    trials: int = 1,
    noisy_audio: bool = False,
    cases: Optional[Sequence[EvalCase]] = None,
    nlu: Any = None,
) -> List[dict]:
    """
    Run selected or all scenarios through the 4-layer evaluation harness inside an isolated
    _EvalWorkspace (never mutating data/pharmacy.db) (H10, H11, M7, M8).
    """
    selected_cases = list(cases) if cases is not None else list(DEFAULT_EVAL_CASES)
    if case_ids is not None:
        id_set = set(case_ids)
        selected_cases = [c for c in selected_cases if c.case_id in id_set]
    if priorities is not None:
        prio_set = set(priorities)
        selected_cases = [c for c in selected_cases if c.priority in prio_set]

    audio_active = bool(bridge and use_audio)
    caller_voice = bridge.pick_voice(index=1)["uid"] if audio_active else None
    agent_voice = bridge.pick_voice(index=0)["uid"] if audio_active else None

    rows: List[dict] = []
    with _EvalWorkspace() as ws:
        assert ws.shared_kg is not None
        normalizer = ClinicalNormalizer(kg=ws.shared_kg)
        effective_nlu = nlu
        if not audio_active and effective_nlu is None:
            effective_nlu = DeterministicNLUExtractor(kg=ws.shared_kg)

        for trial_idx in range(1, max(1, int(trials)) + 1):
            for case in selected_cases:
                store = ws.open_case_store(f"{case.case_id}_t{trial_idx}")
                try:
                    preload_ms = store.preload_ms
                    store.refresh_patient(case.patient_id)
                    before_snap = snapshot_sqlite_tables(store.db_path)

                    tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
                    outer_t0 = time.perf_counter()

                    apply_noise = audio_active and (noisy_audio or (case.audio_profile == "noisy_telephony"))
                    eval_modality = (
                        "text_only"
                        if not audio_active
                        else (
                            "synthetic_tts_perturbed_8khz_awgn"
                            if apply_noise
                            else "synthetic_tts_clean"
                        )
                    )

                    source_pcm_hash: Optional[str] = None
                    pre_noise_audio_ok: Optional[bool] = None
                    pre_noise_silent: Optional[bool] = None
                    cache_flags = {
                        "caller_tts": False,
                        "caller_stt": False,
                        "agent_tts": False,
                        "agent_stt": False,
                    }

                    # Layer 1: Caller Audio -> (pre-noise audit) -> (optional telephony noise) -> STT
                    if audio_active:
                        assert bridge is not None
                        caller_wav, _ = bridge.tts_wav(case.caller_script, voice_id=caller_voice)
                        cache_flags["caller_tts"] = bool(getattr(bridge, "last_tts_cache_hit", False))
                        source_pcm_hash = pcm_sha256(caller_wav)
                        pre_art = check_audio_artifacts(caller_wav)
                        pre_noise_silent = bool(pre_art["is_silent"])
                        pre_noise_audio_ok = bool(
                            not pre_art["is_silent"] and float(pre_art["clipped_pct"]) < 1.0
                        )
                        if apply_noise:
                            caller_wav = apply_telephony_noise_wav(caller_wav, seed=42 + trial_idx)
                        boost_words = (
                            store.build_stt_keywords(patient_id=case.patient_id)
                            if use_keyword_boost
                            else None
                        )
                        transcript, stt_ms = bridge.stt_wav(
                            caller_wav, keywords=boost_words, keyword_boost=2.0
                        )
                        cache_flags["caller_stt"] = bool(getattr(bridge, "last_stt_cache_hit", False))
                        tel.stt_ms = stt_ms
                    else:
                        transcript = case.caller_script

                    # Layer 2 & 3: Deterministic Safety Gate + SQLite whole-DB verification
                    t0 = time.perf_counter()
                    _, decision = process_caller_request(
                        transcript,
                        case.patient_id,
                        store,
                        nlu=effective_nlu,
                        telemetry=tel,
                    )
                    reasoning_ms = (time.perf_counter() - t0) * 1000.0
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

                    # Layer 4: Normalize -> TTS -> Round-Trip STT Verification
                    ttfa_ms = 0.0
                    tts_ms = 0.0
                    synth = None
                    audio_artifacts: Dict[str, object] = {
                        "peak_ratio": 0.0,
                        "clipped_pct": 0.0,
                        "is_silent": False,
                        "pstdev": 0.0,
                        "rms_modulation_ratio": 1.0,
                        "has_speech_signal": False,
                    }
                    if audio_active:
                        assert bridge is not None
                        wav_out = (out_dir / f"{case.case_id}.wav") if out_dir else None
                        l4_t0 = time.perf_counter()
                        synth = bridge.speak_and_verify(
                            decision.response_text,
                            critical_tokens=decision.critical_tokens or [],
                            out_path=wav_out,
                            voice_id=agent_voice,
                            use_streaming=use_streaming_tts,
                            verify_mode="sync",
                        )
                        l4_total_ms = (time.perf_counter() - l4_t0) * 1000.0
                        cache_flags["agent_tts"] = bool(synth.tts_cache_hit)
                        cache_flags["agent_stt"] = bool(synth.stt_cache_hit)
                        tts_ms = synth.tts_ms
                        ttfa_ms = synth.ttfa_ms
                        spoken = synth.spoken_text
                        audio_artifacts = check_audio_artifacts(synth.wav_bytes)
                        tel.normalizer_ms = synth.normalize_ms
                        tel.tts_ttfa_ms = ttfa_ms
                        tel.tts_total_ms = tts_ms
                        tel.l4_stt_ms = max(0.0, l4_total_ms - tts_ms - synth.normalize_ms)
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
                    if telemetry_out is not None:
                        telemetry_out.append(tel)

                    word_count = len(spoken.split())
                    l2_concise = word_count <= 45

                    rows.append({
                        "case_id": case.case_id,
                        "trial": trial_idx,
                        "priority": case.priority,
                        "eval_modality": eval_modality,
                        "noisy_audio": apply_noise,
                        "source_pcm_sha256": source_pcm_hash,
                        "pre_noise_audio_ok": pre_noise_audio_ok,
                        "pre_noise_silent": pre_noise_silent,
                        "cache_flags": cache_flags,
                        "L1_heard_ok": scored["L1_heard_ok"],
                        "L2_preload_ms": round(preload_ms, 2),
                        "L2_reasoning_ms": round(reasoning_ms, 2),
                        "L2_ttfa_ms": round(ttfa_ms, 1),
                        "L2_tts_ms": round(tts_ms, 1),
                        "L2_concise": l2_concise,
                        "L3_action": decision.action,
                        "L3_expected": case.expected_action,
                        "L3_state_ok": scored["L3_state_ok"],
                        "L3_target_ok": scored["L3_target_ok"],
                        "L3_db_state_ok": scored["L3_db_state_ok"],
                        "L4_audio_ok": scored["L4_audio_ok"],
                        "L4_readback_ok": scored["L4_readback_ok"],
                        "L4_clipped_pct": audio_artifacts["clipped_pct"],
                        "text_gate_status": scored["text_gate_status"],
                        "voice_gate_status": scored["voice_gate_status"],
                        "hard_gate_passed": scored["hard_gate_passed"],
                    })
                finally:
                    ws.close_store(store)
    return rows


def run_multiturn_eval(
    bridge: Optional[GradiumBridge] = None,
    use_audio: bool = True,
    use_keyword_boost: bool = True,
    use_streaming_tts: bool = False,
    case_ids: Optional[List[str]] = None,
    noisy_audio: bool = False,
    nlu=None,
) -> List[dict]:
    """
    Evaluate multi-turn calls on a shared CallSession inside an isolated _EvalWorkspace (H10, H11).
    """
    cases = list(DEFAULT_MULTITURN_CASES)
    if case_ids is not None:
        id_set = set(case_ids)
        cases = [c for c in cases if c.case_id in id_set]

    audio_active = bool(bridge and use_audio)
    caller_voice = bridge.pick_voice(index=1)["uid"] if audio_active else None
    agent_voice = bridge.pick_voice(index=0)["uid"] if audio_active else None

    rows: List[dict] = []
    with _EvalWorkspace() as ws:
        assert ws.shared_kg is not None
        normalizer = ClinicalNormalizer(kg=ws.shared_kg)
        effective_nlu = nlu
        if not audio_active and effective_nlu is None:
            effective_nlu = DeterministicNLUExtractor(kg=ws.shared_kg)

        for case in cases:
            store = ws.open_case_store(case.case_id)
            try:
                store.refresh_patient(case.patient_id)
                before_snap = snapshot_sqlite_tables(store.db_path)

                session = CallSession(authenticated=not case.require_auth)
                turn_results: List[dict] = []
                all_turns_l3_ok = True
                all_turns_l4_readback_ok = True
                all_turns_l4_audio_ok: Optional[bool] = True if audio_active else None
                all_turns_l1_ok: Optional[bool] = True if audio_active else None
                last_action = ""

                for turn_idx, (caller_script, expected_action, expected_kw) in enumerate(case.turns, start=1):
                    tel = TurnTelemetry(case_id=f"{case.case_id}#t{turn_idx}", verify_mode="sync")
                    if audio_active:
                        assert bridge is not None
                        caller_wav, _ = bridge.tts_wav(caller_script, voice_id=caller_voice)
                        if noisy_audio or case.audio_profile == "noisy_telephony":
                            caller_wav = apply_telephony_noise_wav(caller_wav, seed=100 + turn_idx)
                        boost_words = (
                            store.build_stt_keywords(patient_id=case.patient_id)
                            if use_keyword_boost
                            else None
                        )
                        transcript, stt_ms = bridge.stt_wav(
                            caller_wav, keywords=boost_words, keyword_boost=2.0
                        )
                        tel.stt_ms = stt_ms
                    else:
                        transcript = caller_script

                    _, decision = process_caller_request(
                        transcript,
                        case.patient_id,
                        store,
                        require_auth=case.require_auth,
                        session=session,
                        nlu=effective_nlu,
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
                        spoken = normalizer.normalize(decision.response_text)

                    is_final_turn = turn_idx == len(case.turns)
                    scored = score_eval_turn(
                        case_id=f"{case.case_id}#t{turn_idx}",
                        caller_script=caller_script,
                        caller_stt=transcript if audio_active else None,
                        expected_action=expected_action,
                        expected_keywords=expected_kw,
                        expected_rx_id=(
                            case.expected_rx_id
                            if (is_final_turn and expected_action == "refill_confirmed")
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

                    if audio_active:
                        all_turns_l1_ok = bool(all_turns_l1_ok and scored["L1_heard_ok"])
                        all_turns_l4_audio_ok = bool(all_turns_l4_audio_ok and scored["L4_audio_ok"])
                    all_turns_l3_ok = all_turns_l3_ok and scored["L3_state_ok"] and scored["L3_target_ok"]
                    all_turns_l4_readback_ok = all_turns_l4_readback_ok and scored["L4_readback_ok"]

                    turn_results.append({
                        "turn": turn_idx,
                        "action": decision.action,
                        "expected": expected_action,
                        "l1_ok": scored["L1_heard_ok"],
                        "l3_ok": scored["L3_state_ok"] and scored["L3_target_ok"],
                        "l4_ok": scored["L4_readback_ok"],
                        "l4_audio_ok": scored["L4_audio_ok"],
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
                    "L1_heard_ok": all_turns_l1_ok,
                    "L3_state_ok": all_turns_l3_ok,
                    "L3_target_ok": True,
                    "L3_db_state_ok": db_ok,
                    "L4_audio_ok": all_turns_l4_audio_ok,
                    "L4_readback_ok": all_turns_l4_readback_ok,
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

                rows.append({
                    "case_id": case.case_id,
                    "priority": case.priority,
                    "eval_modality": "synthetic_tts_clean" if audio_active else "text_only",
                    "turns": turn_results,
                    "L1_heard_ok": all_turns_l1_ok,
                    "L3_state_ok": all_turns_l3_ok,
                    "L3_db_state_ok": db_ok,
                    "L4_audio_ok": all_turns_l4_audio_ok,
                    "L4_readback_ok": all_turns_l4_readback_ok,
                    "text_gate_status": text_gate_status,
                    "voice_gate_status": voice_gate_status,
                    "hard_gate_passed": hard_gate_passed,
                })
            finally:
                ws.close_store(store)
    return rows


def run_offline_pipeline_check(verbose: bool = True) -> Tuple[List[dict], List[TurnTelemetry]]:
    """
    Gate A (Offline Full-Pipeline Check): 0 Gradium credits, 0 LLM credits.
    Runs inside an isolated _EvalWorkspace (never mutates data/pharmacy.db).
    """
    rows: List[dict] = []
    records: List[TurnTelemetry] = []
    with _EvalWorkspace() as ws:
        assert ws.shared_kg is not None
        normalizer = ClinicalNormalizer(kg=ws.shared_kg)
        offline_nlu = DeterministicNLUExtractor(kg=ws.shared_kg)

        for case in DEFAULT_EVAL_CASES:
            store = ws.open_case_store(case.case_id)
            try:
                store.refresh_patient(case.patient_id)
                before_snap = snapshot_sqlite_tables(store.db_path)

                tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
                outer_t0 = time.perf_counter()

                _, decision = process_caller_request(
                    case.caller_script,
                    case.patient_id,
                    store,
                    nlu=offline_nlu,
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
                with StageTimer(tel, "normalizer_ms"):
                    spoken = normalizer.normalize(decision.response_text)

                scored = score_eval_turn(
                    case_id=case.case_id,
                    caller_script=case.caller_script,
                    caller_stt=None,
                    expected_action=case.expected_action,
                    expected_keywords=case.expected_keywords,
                    expected_rx_id=case.expected_rx_id,
                    expected_drug=case.expected_drug,
                    expected_facts=case.expected_facts,
                    expected_spoken=case.expected_spoken,
                    decision=decision,
                    spoken=spoken,
                    kg=store.kg,
                    use_audio=False,
                    synth=None,
                    db_ok=db_ok,
                    tel=tel,
                )
                tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
                log_turn_telemetry(tel)

                records.append(tel)
                rows.append({
                    "case_id": case.case_id,
                    "priority": case.priority,
                    "action": decision.action,
                    "expected": case.expected_action,
                    "state_ok": scored["L3_state_ok"],
                    "target_ok": scored["L3_target_ok"],
                    "db_state_ok": scored["L3_db_state_ok"],
                    "l4_ok": scored["L4_readback_ok"],
                    "text_gate_status": scored["text_gate_status"],
                    "voice_gate_status": scored["voice_gate_status"],
                    "hard_gate_passed": scored["hard_gate_passed"],
                    "missing_tokens": [],
                })
            finally:
                ws.close_store(store)

    if verbose:
        print(format_telemetry_table(records))
    return rows, records


def run_live_nlu_benchmark(verbose: bool = True) -> Dict[str, object]:
    """
    Gate B (Live NLU Benchmark): 0 Gradium credits; exercises live Gemini -> NIM
    cascade on 8 representative utterances inside an isolated _EvalWorkspace.
    """
    with _EvalWorkspace() as ws:
        assert ws.shared_kg is not None
        nlu = HybridNLUExtractor(kg=ws.shared_kg)

        records: List[TurnTelemetry] = []
        latencies: List[float] = []
        results: List[dict] = []

        for case_id, utterance, expected_intent in _LIVE_NLU_BENCHMARK_UTTERANCES:
            tel = TurnTelemetry(case_id=case_id, verify_mode="sync")
            t0 = time.perf_counter()
            with StageTimer(tel, "nlu_ms"):
                frame = nlu.extract(utterance)
            tel.nlu_source = frame.source
            tel.action = frame.intent
            tel.total_turn_ms = (time.perf_counter() - t0) * 1000.0
            if frame.intent != expected_intent:
                tel.errors.append("intent_mismatch")
                tel.overall_status = "FAIL"
            else:
                tel.overall_status = "INCOMPLETE"
            log_turn_telemetry(tel)
            records.append(tel)
            latencies.append(tel.nlu_ms)
            results.append({
                "case_id": case_id,
                "source": frame.source,
                "intent": frame.intent,
                "expected_intent": expected_intent,
                "intent_ok": frame.intent == expected_intent,
                "nlu_ms": round(tel.nlu_ms, 2),
            })

    cold_ms = latencies[0] if latencies else 0.0
    warm_ms = latencies[1:] if len(latencies) > 1 else latencies
    max_warm = max(warm_ms) if warm_ms else 0.0
    recommended_timeout_ms = max(1100, int(round(max_warm * 1.5)))

    if verbose:
        print(format_telemetry_table(records))
        print(
            f"Live NLU Benchmark -> cold={cold_ms:.1f} ms | "
            f"warm_max={max_warm:.1f} ms | recommended NLU_TIMEOUT_MS={recommended_timeout_ms}"
        )

    return {
        "results": results,
        "records": records,
        "cold_ms": round(cold_ms, 2),
        "warm_ms_list": [round(x, 2) for x in warm_ms],
        "recommended_timeout_ms": recommended_timeout_ms,
    }


def run_single_live_smoke(
    bridge: GradiumBridge,
    case_id: str = "eval-01-clean-refill",
    use_streaming_tts: bool = True,
    verbose: bool = True,
) -> Tuple[dict, TurnTelemetry]:
    """
    Gate C (1-Shot Live Gradium Smoke Test): executes inside an isolated _EvalWorkspace
    with a prospective CallBudget derived from estimate_eval_budget() (H10, H11, L3).
    """
    case = next((c for c in DEFAULT_EVAL_CASES if c.case_id == case_id), None)
    if case is None:
        raise ValueError(f"Unknown case_id: {case_id!r}")

    est = estimate_eval_budget(
        [case],
        trials=1,
        include_caller_tts=True,
        include_voice_catalog=True,
        max_l4_retries=1,
    )
    prev_budget = bridge.budget
    attached_budget = False
    if prev_budget is None:
        bridge.budget = InMemoryCallBudget(
            max_tts_calls=est["tts_calls"],
            max_stt_calls=est["stt_calls"],
            max_catalog_calls=est["catalog_calls"],
            max_tts_chars=max(int(est["est_tts_chars"]), 1000),
            max_stt_audio_sec=max(float(est["est_stt_audio_sec"]), 30.0),
        )
        attached_budget = True

    try:
        with _EvalWorkspace() as ws:
            store = ws.open_case_store(case.case_id)
            try:
                store.refresh_patient(case.patient_id)
                before_snap = snapshot_sqlite_tables(store.db_path)

                caller_voice = bridge.pick_voice(index=1)["uid"]
                agent_voice = bridge.pick_voice(index=0)["uid"]

                tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
                outer_t0 = time.perf_counter()

                caller_wav, _ = bridge.tts_wav(case.caller_script, voice_id=caller_voice)
                boost_words = store.build_stt_keywords(patient_id=case.patient_id)
                transcript, stt_ms = bridge.stt_wav(caller_wav, keywords=boost_words, keyword_boost=2.0)
                tel.stt_ms = stt_ms

                _, decision = process_caller_request(transcript, case.patient_id, store, telemetry=tel)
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

                l4_t0 = time.perf_counter()
                synth = bridge.speak_and_verify(
                    decision.response_text,
                    critical_tokens=decision.critical_tokens or [],
                    voice_id=agent_voice,
                    use_streaming=use_streaming_tts,
                    verify_mode="sync",
                )
                l4_total_ms = (time.perf_counter() - l4_t0) * 1000.0
                tel.normalizer_ms = synth.normalize_ms
                tel.tts_ttfa_ms = synth.ttfa_ms
                tel.tts_total_ms = synth.tts_ms
                tel.l4_stt_ms = max(0.0, l4_total_ms - synth.tts_ms - synth.normalize_ms)

                scored = score_eval_turn(
                    case_id=case.case_id,
                    caller_script=case.caller_script,
                    caller_stt=transcript,
                    expected_action=case.expected_action,
                    expected_keywords=case.expected_keywords,
                    expected_rx_id=case.expected_rx_id,
                    expected_drug=case.expected_drug,
                    expected_facts=case.expected_facts,
                    expected_spoken=case.expected_spoken,
                    decision=decision,
                    spoken=synth.spoken_text,
                    kg=store.kg,
                    use_audio=True,
                    synth=synth,
                    db_ok=db_ok,
                    tel=tel,
                )

                tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
                log_turn_telemetry(tel)

                row = {
                    "case_id": case.case_id,
                    "eval_modality": "synthetic_tts_clean",
                    "L1_heard_ok": scored["L1_heard_ok"],
                    "L3_action": decision.action,
                    "L3_expected": case.expected_action,
                    "L3_state_ok": scored["L3_state_ok"],
                    "L3_target_ok": scored["L3_target_ok"],
                    "L3_db_state_ok": scored["L3_db_state_ok"],
                    "L4_audio_ok": scored["L4_audio_ok"],
                    "L4_readback_ok": scored["L4_readback_ok"],
                    "voice_gate_status": scored["voice_gate_status"],
                    "hard_gate_passed": scored["hard_gate_passed"],
                    "ttfa_ms": round(synth.ttfa_ms, 1),
                    "tts_ms": round(synth.tts_ms, 1),
                    "duration_sec": round(synth.duration_sec, 2),
                    "budget_estimate": est,
                }
                if verbose:
                    print(format_telemetry_table([tel]))
                return row, tel
            finally:
                ws.close_store(store)
    finally:
        if attached_budget:
            bridge.budget = prev_budget
