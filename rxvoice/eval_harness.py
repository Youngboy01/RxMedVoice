"""
eval_harness.py
Implements Manthan Gupta's 4-Layer Voice Agent Evaluation Framework:
- Layer 1: Did it hear the user? (Caller STT Keyword Error Rate)
- Layer 2: Did it manage the conversation? (Latency breakdown & conciseness)
- Layer 3: Did it think and act correctly? (Deterministic state & safety gate accuracy)
- Layer 4: Did it sound good? (Round-trip STT verification & audio sanity)
"""

import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .build_data import init_sqlite_db
from .gradium_bridge import GradiumBridge, check_critical_tokens
from .memory_store import PharmacyMemoryStore
from .normalizer import ClinicalNormalizer
from .safety_gate import process_caller_request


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
    for raw_date in re.findall(r"\b(?:\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2})\b", raw_text):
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
    """
    normalizer = ClinicalNormalizer()
    results = []
    for p in passages:
        raw_text = p["text"]
        # Critical tokens: explicit override, per-passage tokens, or dynamic clinical extraction
        tokens = (
            critical_tokens
            if critical_tokens is not None
            else p.get("critical_tokens") or _extract_passage_critical_tokens(raw_text, normalizer)
        )

        # Baseline: raw text -> TTS -> STT
        raw_wav, raw_tts_ms = bridge.tts_wav(raw_text)
        raw_session_id = getattr(bridge, "last_session_id", None)
        raw_rt, _ = bridge.stt_wav(raw_wav)
        raw_ok, raw_missing = check_critical_tokens(raw_rt, tokens)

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
            "normalized_text": normalizer.normalize(raw_text),
        })
    return results


def run_4layer_eval(
    bridge: Optional[GradiumBridge] = None,
    use_audio: bool = True,
    out_dir: Optional[Path] = None,
    use_keyword_boost: bool = True,
    use_streaming_tts: bool = False,
) -> List[dict]:
    """Run all scenarios through the 4-layer evaluation harness."""
    store = PharmacyMemoryStore()
    preload_ms = store.preload()
    caller_voice = bridge.pick_voice(index=1)["uid"] if (bridge and use_audio) else None
    agent_voice = bridge.pick_voice(index=0)["uid"] if (bridge and use_audio) else None

    rows = []
    for case in DEFAULT_EVAL_CASES:
        # Flush background audit writers before resetting SQLite state per independent scenario
        # so independent eval cases (e.g. eval-01 and eval-07 on RX-4092) do not collide on
        # the Pro-DUR same-day early-refill guard or Windows file locks.
        store.flush_audit_logs()
        init_sqlite_db(store.db_path)
        store.refresh_patient(case.patient_id)

        # Layer 1: Caller Audio -> STT
        stt_ms = 0.0
        if bridge and use_audio:
            caller_wav, _ = bridge.tts_wav(case.caller_script, voice_id=caller_voice)
            boost_words = store.build_stt_keywords(patient_id=case.patient_id) if use_keyword_boost else None
            transcript, stt_ms = bridge.stt_wav(caller_wav, keywords=boost_words, keyword_boost=2.0)
            l1_ok, _ = check_critical_tokens(transcript, case.expected_keywords)
        else:
            transcript = case.caller_script
            l1_ok = True

        # Layer 2 & 3: Off-critical-path lookup + Deterministic Safety Gate
        t0 = time.perf_counter()
        _, decision = process_caller_request(transcript, case.patient_id, store)
        reasoning_ms = (time.perf_counter() - t0) * 1000.0
        l3_ok = decision.action == case.expected_action

        # Layer 4: Normalize -> TTS -> Round-Trip STT Verification
        ttfa_ms = 0.0
        if bridge and use_audio:
            wav_out = (out_dir / f"{case.case_id}.wav") if out_dir else None
            if use_streaming_tts:
                spoken = ClinicalNormalizer().normalize(decision.response_text)
                stream_wav, ttfa_ms, tts_ms = bridge.tts_stream_wav(spoken, voice_id=agent_voice)
                if wav_out:
                    wav_out.parent.mkdir(parents=True, exist_ok=True)
                    wav_out.write_bytes(stream_wav)
                rt_text, _ = bridge.stt_wav(stream_wav)
                l4_ok, _ = check_critical_tokens(rt_text, decision.critical_tokens or [])
            else:
                synth = bridge.speak_and_verify(
                    decision.response_text,
                    critical_tokens=decision.critical_tokens or [],
                    out_path=wav_out,
                    voice_id=agent_voice,
                )
                l4_ok = synth.layer4_passed and synth.duration_sec > 0.3
                tts_ms = synth.tts_ms
                spoken = synth.spoken_text
        else:
            spoken = ClinicalNormalizer().normalize(decision.response_text)
            l4_ok = True
            tts_ms = 0.0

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
