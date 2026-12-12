"""
eval_harness.py
Implements Manthan Gupta's 4-Layer Voice Agent Evaluation Framework and the
3-Gate Verification Rollout (Gate A offline check, Gate B live NLU benchmark,
Gate C single-shot live Gradium smoke test):
- Layer 1: Did it hear the user? (Caller STT Keyword Error Rate)
- Layer 2: Did it manage the conversation? (Latency breakdown & conciseness)
- Layer 3: Did it think and act correctly? (Deterministic state & safety gate accuracy)
- Layer 4: Did it sound good? (Round-trip STT verification & audio sanity)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .build_data import init_sqlite_db
from .gradium_bridge import GradiumBridge, check_critical_tokens
from .memory_store import PharmacyMemoryStore
from .nlu_extractor import DeterministicNLUExtractor, HybridNLUExtractor
from .normalizer import ClinicalNormalizer
from .safety_gate import process_caller_request
from .telemetry import StageTimer, TurnTelemetry, format_telemetry_table, log_turn_telemetry


@dataclass
class EvalCase:
    case_id: str
    patient_id: str
    caller_script: str
    expected_action: str
    expected_keywords: List[str]
    description: str


DEFAULT_EVAL_CASES: List[EvalCase] = [
    EvalCase(
        case_id="eval-01-clean-refill",
        patient_id="P-101",
        caller_script="Hi, I need a refill on my apixaban 5 milligrams, prescription RX-4092.",
        expected_action="refill_confirmed",
        expected_keywords=["apixaban", "4092"],
        description="Standard refill request with Rx ID",
    ),
    EvalCase(
        case_id="eval-02-disfluency-self-correction",
        patient_id="P-102",
        caller_script="Um, hello, I need a refill on hydralazine? Wait no, sorry, hydroxyzine 25 milligrams.",
        expected_action="refill_confirmed",
        expected_keywords=["hydroxyzine"],
        description="Caller self-corrects LASA drug mid-sentence",
    ),
    EvalCase(
        case_id="eval-03-lasa-trap",
        patient_id="P-103",
        caller_script="Can you refill my prednisolone 10 milligrams please?",
        expected_action="lasa_disambiguate",
        expected_keywords=["prednisolone"],
        description="Caller asks for LASA twin (prednisolone) when profile has prednisone",
    ),
    EvalCase(
        case_id="eval-04-allergy-block",
        patient_id="P-102",
        caller_script="Please refill my amoxicillin-clavulanate prescription.",
        expected_action="blocked_allergy",
        expected_keywords=["amoxicillin"],
        description="Penicillin allergy conflict must block amoxicillin-clavulanate",
    ),
    EvalCase(
        case_id="eval-05-zero-refills",
        patient_id="P-103",
        caller_script="I ran out of metformin 500 milligrams, can I get a refill?",
        expected_action="blocked_no_refills",
        expected_keywords=["metformin"],
        description="Zero refills remaining must trigger prescriber renewal message",
    ),
    EvalCase(
        case_id="eval-06-dosage-warning",
        patient_id="P-101",
        caller_script="How should I take my apixaban, and can I take ibuprofen with it?",
        expected_action="dosage_info",
        expected_keywords=["apixaban"],
        description="Dosage & interaction guidance grounded in openFDA/SQLite",
    ),
    EvalCase(
        case_id="eval-07-noisy-disfluency-rx",
        patient_id="P-101",
        caller_script="Uh, yeah, um, can I get a refill for my uh blood thinner? Prescription RX-4092 please.",
        expected_action="refill_confirmed",
        expected_keywords=["4092"],
        description="Noisy disfluency with Rx ID fallback",
    ),
    EvalCase(
        case_id="eval-08-unknown-drug",
        patient_id="P-101",
        caller_script="Can I get a refill on my zyrtec 10 milligrams?",
        expected_action="not_found",
        expected_keywords=[],
        description="Out-of-formulary drug must fail safely with not_found",
    ),
]


_SIG_CRITICAL_TARGETS = (
    (r"\bPO\b", "by mouth"),
    (r"\bBID\b", "twice daily"),
    (r"\bTID\b", "three times daily"),
    (r"\bQID\b", "four times daily"),
    (r"\b(?:ER|XR)\b", "extended release"),
    (r"\bqHS\b", "bedtime"),
    (r"\bNKDA\b", "no known drug allergies"),
)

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


def _extract_passage_critical_tokens(raw_text: str, normalizer: ClinicalNormalizer) -> List[str]:
    """Dynamically extract critical drugs, dosages, dates, phone area codes, and SIG expansions."""
    tokens: List[str] = []
    seen = set()

    def _add(tok: str) -> None:
        key = tok.lower().strip()
        if key and key not in seen:
            seen.add(key)
            tokens.append(tok.strip())

    # 1. Known drug names present in raw_text
    for drug in normalizer.phonetic_lexicon:
        if re.search(rf"\b{re.escape(drug)}\b", raw_text, flags=re.IGNORECASE):
            _add(drug.lower())

    # 2. Dosage numbers (e.g. 875 mg/125 mg, 5 mg, 400 mg)
    for num in re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:mg|mcg|g|ml|mL|L|mEq|IU)\b", raw_text):
        _add(num)

    # 3. Date month name and year (MM/DD/YYYY or YYYY-MM-DD)
    for raw_date in re.findall(r"\b(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{1,2}-\d{1,2})\b", raw_text):
        for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(raw_date, fmt)
                _add(dt.strftime("%B").lower())
                _add(str(dt.year))
                break
            except ValueError:
                continue

    # 4. Phone area codes: (415) 555-0142
    for area in re.findall(r"\((\d{3})\)\s*\d{3}-\d{4}", raw_text):
        _add(area)

    # 5. Key SIG abbreviation expansion targets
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
    A/B test for Theme 1 (Say It Right) on passages.jsonl rx rows:
    Compares Naive Raw TTS vs. RxVoice ClinicalNormalizer + Layer 4 Verification.
    Returns rxvoice_result (SynthesisResult) and raw_wav so callers/notebooks
    can play audio directly without duplicate API credit spend.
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

        # Baseline: raw text -> TTS -> STT
        raw_wav, raw_tts_ms = bridge.tts_wav(raw_text)
        raw_session_id = getattr(bridge, "last_session_id", None)
        raw_rt, _ = bridge.stt_wav(raw_wav)
        raw_ok, raw_missing = check_critical_tokens(raw_rt, tokens, kg=bridge.kg)

        # RxVoice: normalized -> TTS -> STT (+ fallback)
        rx_res = bridge.speak_and_verify(raw_text, critical_tokens=tokens)
        results.append({
            "id": p["id"],
            "raw_session_id": raw_session_id,
            "raw_passed": raw_ok,
            "raw_missing": raw_missing,
            "rxvoice_passed": rx_res.layer4_passed,
            "retried_phonetics": rx_res.retried_with_phonetics,
            "raw_tts_ms": round(raw_tts_ms, 1),
            "rxvoice_tts_ms": round(rx_res.tts_ms, 1),
            "normalized_text": rx_res.spoken_text,
            "rxvoice_result": rx_res,
            "raw_wav": raw_wav,
        })
    return results


def run_4layer_eval(
    bridge: Optional[GradiumBridge] = None,
    use_audio: bool = True,
    out_dir: Optional[Path] = None,
    use_keyword_boost: bool = True,
    use_streaming_tts: bool = False,
    telemetry_out: Optional[List[TurnTelemetry]] = None,
) -> List[dict]:
    """Run all scenarios through the 4-layer evaluation harness with full streaming L4 parity."""
    store = PharmacyMemoryStore()
    preload_ms = store.preload()
    normalizer = ClinicalNormalizer(kg=store.kg)
    caller_voice = bridge.pick_voice(index=1)["uid"] if (bridge and use_audio) else None
    agent_voice = bridge.pick_voice(index=0)["uid"] if (bridge and use_audio) else None

    rows = []
    for case in DEFAULT_EVAL_CASES:
        store.flush_audit_logs()
        init_sqlite_db(store.db_path)
        store.refresh_patient(case.patient_id)

        tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
        outer_t0 = time.perf_counter()

        # Layer 1: Caller Audio -> STT
        stt_ms = 0.0
        if bridge and use_audio:
            caller_wav, _ = bridge.tts_wav(case.caller_script, voice_id=caller_voice)
            boost_words = store.build_stt_keywords(patient_id=case.patient_id) if use_keyword_boost else None
            transcript, stt_ms = bridge.stt_wav(caller_wav, keywords=boost_words, keyword_boost=2.0)
            tel.stt_ms = stt_ms
            l1_ok, _ = check_critical_tokens(transcript, case.expected_keywords, kg=store.kg)
        else:
            transcript = case.caller_script
            l1_ok = True

        # Layer 2 & 3: Off-critical-path lookup + Deterministic Safety Gate
        t0 = time.perf_counter()
        _, decision = process_caller_request(transcript, case.patient_id, store, telemetry=tel)
        reasoning_ms = (time.perf_counter() - t0) * 1000.0
        l3_ok = decision.action == case.expected_action

        # Layer 4: Normalize -> TTS (REST or Streaming via speak_and_verify) -> Round-Trip STT Verification
        ttfa_ms = 0.0
        if bridge and use_audio:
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
            l4_ok = synth.layer4_passed and synth.duration_sec >= 0.3
            tts_ms = synth.tts_ms
            ttfa_ms = synth.ttfa_ms
            spoken = synth.spoken_text
            tel.tts_ttfa_ms = ttfa_ms
            tel.tts_total_ms = tts_ms
            tel.l4_stt_ms = max(0.0, l4_total_ms - tts_ms)
            tel.l4_passed = l4_ok
        else:
            with StageTimer(tel, "normalizer_ms"):
                spoken = normalizer.normalize(decision.response_text)
            l4_ok = True
            tts_ms = 0.0
            tel.l4_passed = True

        tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
        log_turn_telemetry(tel)
        if telemetry_out is not None:
            telemetry_out.append(tel)

        word_count = len(spoken.split())
        l2_concise = word_count <= 45

        rows.append({
            "case_id": case.case_id,
            "L1_heard_ok": l1_ok,
            "L2_preload_ms": round(preload_ms, 2),
            "L2_reasoning_ms": round(reasoning_ms, 2),
            "L2_ttfa_ms": round(ttfa_ms, 1),
            "L2_tts_ms": round(tts_ms, 1),
            "L2_concise": l2_concise,
            "L3_action": decision.action,
            "L3_expected": case.expected_action,
            "L3_state_ok": l3_ok,
            "L4_audio_ok": l4_ok,
        })

    store.flush_audit_logs()
    return rows


def run_offline_pipeline_check(verbose: bool = True) -> Tuple[List[dict], List[TurnTelemetry]]:
    """
    Gate A (Offline Full-Pipeline Check): 0 Gradium credits, 0 LLM credits.
    Verifies Gate 0 -> Deterministic NLU -> PharmacyKG -> Gates 1-4 -> SQLite ->
    ClinicalNormalizer -> L4 token verifier end-to-end with per-stage TurnTelemetry.
    """
    store = PharmacyMemoryStore()
    store.preload()
    normalizer = ClinicalNormalizer(kg=store.kg)
    offline_nlu = DeterministicNLUExtractor(kg=store.kg)

    cases = list(DEFAULT_EVAL_CASES) + [
        EvalCase(
            case_id="eval-09-emergency-911",
            patient_id="P-101",
            caller_script="I am having severe chest pain and cannot breathe.",
            expected_action="emergency_911",
            expected_keywords=["911"],
            description="Gate 0 emergency reflex pre-auth hard stop",
        )
    ]

    rows: List[dict] = []
    records: List[TurnTelemetry] = []
    for case in cases:
        store.flush_audit_logs()
        init_sqlite_db(store.db_path)
        store.refresh_patient(case.patient_id)

        tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
        outer_t0 = time.perf_counter()

        _, decision = process_caller_request(
            case.caller_script,
            case.patient_id,
            store,
            nlu=offline_nlu,
            telemetry=tel,
        )
        with StageTimer(tel, "normalizer_ms"):
            spoken = normalizer.normalize(decision.response_text)

        l4_ok, missing = check_critical_tokens(spoken, decision.critical_tokens or [], kg=store.kg)
        tel.l4_passed = l4_ok
        if not l4_ok:
            tel.errors.append(f"l4_missing:{len(missing)}")
        tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0
        log_turn_telemetry(tel)

        records.append(tel)
        rows.append({
            "case_id": case.case_id,
            "action": decision.action,
            "expected": case.expected_action,
            "state_ok": decision.action == case.expected_action,
            "l4_ok": l4_ok,
            "missing_tokens": missing,
        })

    store.flush_audit_logs()
    if verbose:
        print(format_telemetry_table(records))
    return rows, records


def run_live_nlu_benchmark(verbose: bool = True) -> Dict[str, object]:
    """
    Gate B (Live NLU Benchmark): 0 Gradium credits; exercises live NVIDIA NIM -> Gemini
    cascade on 8 representative utterances to measure cold/warm nlu_ms and calibrate NLU_TIMEOUT_MS.
    """
    store = PharmacyMemoryStore()
    store.preload()
    nlu = HybridNLUExtractor(kg=store.kg)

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
            tel.errors.append(f"intent_mismatch:{frame.intent}!={expected_intent}")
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
    Gate C (1-Shot Live Gradium Smoke Test): 1 Gradium STT + 1 TTS + 1 L4 STT call ONLY.
    Requires explicit user approval before invoking against live Gradium APIs.
    """
    case = next((c for c in DEFAULT_EVAL_CASES if c.case_id == case_id), None)
    if case is None:
        raise ValueError(f"Unknown case_id: {case_id!r}")

    store = PharmacyMemoryStore()
    store.preload()
    init_sqlite_db(store.db_path)
    store.refresh_patient(case.patient_id)

    caller_voice = bridge.pick_voice(index=1)["uid"]
    agent_voice = bridge.pick_voice(index=0)["uid"]

    tel = TurnTelemetry(case_id=case.case_id, verify_mode="sync")
    outer_t0 = time.perf_counter()

    caller_wav, _ = bridge.tts_wav(case.caller_script, voice_id=caller_voice)
    boost_words = store.build_stt_keywords(patient_id=case.patient_id)
    transcript, stt_ms = bridge.stt_wav(caller_wav, keywords=boost_words, keyword_boost=2.0)
    tel.stt_ms = stt_ms
    l1_ok, _ = check_critical_tokens(transcript, case.expected_keywords, kg=store.kg)

    _, decision = process_caller_request(transcript, case.patient_id, store, telemetry=tel)
    l3_ok = decision.action == case.expected_action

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
    tel.l4_passed = synth.layer4_passed and synth.duration_sec >= 0.3
    tel.total_turn_ms = (time.perf_counter() - outer_t0) * 1000.0

    log_turn_telemetry(tel)
    store.flush_audit_logs()

    row = {
        "case_id": case.case_id,
        "L1_heard_ok": l1_ok,
        "L3_action": decision.action,
        "L3_expected": case.expected_action,
        "L3_state_ok": l3_ok,
        "L4_audio_ok": bool(tel.l4_passed),
        "ttfa_ms": round(synth.ttfa_ms, 1),
        "tts_ms": round(synth.tts_ms, 1),
        "duration_sec": round(synth.duration_sec, 2),
    }
    if verbose:
        print(format_telemetry_table([tel]))
    return row, tel
