"""
safety_gate.py
Clinical safety veto gates, multi-turn CallSession state machine, and turn orchestration.

Exact execution order:
  Gate 0: Emergency & Handoff Reflex (raw transcript, pre-auth, < 0.3 ms)
  Local Voice-MFA Interception (zero-PHI guard when awaiting auth_required, BEFORE Stage 1)
  Stage 1: Pluggable JSON-Only NLU + Pre-Auth Short-Circuit (emergency / handoff / cancel)
  Gate 1: Caller Identity / MFA Verification (require_auth)
  Gate 2: Administrative Non-Refill Early Exit (discontinue_or_stop / transfer / complaint)
  Gate 3: 3-step kg.resolve_term, Multi-Drug, SQLite Freshness Sync, Rx-ID/Drug Conflict,
          Active-Rx Ranking, Normalized Dose-Strength Match, LASA Disambiguation
  Gate 4: Allergy Graph, Read-Only Routing (fail-closed DDI), DEA C-II Block, Pro-DUR Profile DDI
  Stage 3: Atomic BEGIN IMMEDIATE SQLite Refill Commit (75%/90% Pro-DUR early-refill guard)
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .emergency_gate import evaluate_emergency_gate
from .knowledge_graph import PharmacyKG, _phonetic_key, bisim_similarity, poca_similarity
from .memory_store import (
    PatientContext,
    PharmacyMemoryStore,
    normalize_dob,
    normalize_name,
)
from .nlu_extractor import (
    DeterministicNLUExtractor,
    HybridNLUExtractor,
    NLUFrame,
    StrengthSpec,
    clean_disfluencies,
    detect_intent,
    extract_all_strengths,
    extract_requested_strength,
    extract_rx_id,
    resolve_drugs,
)
from .telemetry import StageTimer, TurnTelemetry


@dataclass
class ExtractedRequest:
    cleaned_text: str
    intent: str
    rx_id: Optional[str]
    drug_name: Optional[str]
    ambiguous_drugs: List[str]


@dataclass
class SafetyDecision:
    action: str
    response_text: str
    rx_id: Optional[str] = None
    drug_name: Optional[str] = None
    critical_tokens: List[str] = field(default_factory=list)
    telemetry: Optional[TurnTelemetry] = None


@dataclass
class CallSession:
    """Lightweight per-call RAM-only multi-turn state (zero persistence)."""

    authenticated: bool = False
    pending_intent: Optional[str] = None
    pending_rx_id: Optional[str] = None
    pending_drug: Optional[str] = None
    pending_action: Optional[str] = None
    consecutive_stalls: int = 0
    auth_failures: int = 0
    _pending_frame: Optional[NLUFrame] = field(default=None, repr=False)


_TERMINAL_ACTIONS = frozenset({
    "refill_confirmed",
    "dosage_info",
    "status_info",
    "cancelled",
    "blocked_allergy",
    "blocked_expired",
    "blocked_no_refills",
    "blocked_controlled_substance",
    "blocked_ddi",
    "blocked_early_refill",
    "emergency_911",
    "emergency_988",
    "emergency_poison_control",
    "pharmacist_handoff",
})

_DOB_PATTERNS = (
    re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b"),
    re.compile(
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,|\s)+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"\s+\d{4}\b",
        re.IGNORECASE,
    ),
)

_BARE_AFFIRM_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|correct|right|please|go\s+ahead)[\.\!\?\s]*$",
    re.IGNORECASE,
)


def _get_default_nlu(store: PharmacyMemoryStore) -> HybridNLUExtractor:
    """Lazily reuse one HybridNLUExtractor per store/KG so circuit breakers & keep-alive sockets persist."""
    cached = getattr(store, "_default_nlu", None)
    if cached is None or cached.kg is not store.kg:
        cached = HybridNLUExtractor(kg=store.kg)
        setattr(store, "_default_nlu", cached)
    return cached


def _refill_word(count: int) -> str:
    """Return singular or plural refill label for a given count."""
    return "refill" if count == 1 else "refills"


def normalize_strength_to_mg(value: float, unit: str) -> Optional[Tuple[float, str]]:
    """Normalize mass strength units (g -> mg, mg -> mg, mcg -> mg); preserve other canonical units."""
    if value is None or value <= 0 or not unit:
        return None
    u = unit.lower().strip()
    if u in ("g", "gram", "grams"):
        return (float(value) * 1000.0, "mg")
    if u in ("mg", "milligram", "milligrams"):
        return (float(value), "mg")
    if u in ("mcg", "microgram", "micrograms"):
        return (float(value) / 1000.0, "mg")
    if u in ("ml", "milliliter", "milliliters"):
        return (float(value), "ml")
    if u in ("iu", "meq", "%"):
        return (float(value), u)
    return None


def _single_strengths_equal(a: StrengthSpec, b: StrengthSpec) -> Optional[bool]:
    a_norm = normalize_strength_to_mg(a.value, a.unit)
    b_norm = normalize_strength_to_mg(b.value, b.unit)
    if a_norm is None or b_norm is None:
        return None
    if a_norm[1] != b_norm[1]:
        return False
    return math.isclose(a_norm[0], b_norm[0], rel_tol=1e-3)


def _strengths_match(
    requested: StrengthSpec,
    rx_strength_str: str,
    raw_transcript: str = "",
) -> Optional[bool]:
    """Compare requested StrengthSpec (and any combo components) against profile strength string.

    Returns True if compatible and equal within rel_tol=1e-3, False if both parse and disagree,
    or None if either side cannot be parsed.
    """
    rx_specs = extract_all_strengths(rx_strength_str or "")
    if not rx_specs:
        return None

    # Combination Rx (e.g. "875 mg/125 mg"): if caller stated 2+ components, verify all of them;
    # if caller stated only 1 component (e.g. "875 mg"), compare against the primary component.
    if len(rx_specs) >= 2 and raw_transcript:
        spoken_specs = extract_all_strengths(raw_transcript)
        if len(spoken_specs) >= len(rx_specs):
            for sp, rx_sp in zip(spoken_specs, rx_specs):
                eq = _single_strengths_equal(sp, rx_sp)
                if eq is not True:
                    return eq
            return True

    return _single_strengths_equal(requested, rx_specs[0])


def _format_strength(spec: StrengthSpec) -> str:
    return f"{spec.value:g} {spec.unit}"


def _extract_dob_candidates(text: str) -> List[str]:
    candidates: List[str] = []
    if not text:
        return candidates
    for pat in _DOB_PATTERNS:
        for m in pat.finditer(text):
            norm = normalize_dob(m.group(0))
            if norm and norm not in candidates:
                candidates.append(norm)
    return candidates


def _verify_voice_mfa_locally(
    raw_transcript: str,
    patient_id: str,
    store: PharmacyMemoryStore,
    caller_name: Optional[str] = None,
    caller_dob: Optional[str] = None,
) -> bool:
    """100% local deterministic Name + DOB verification (zero external LLM calls)."""
    if caller_name is not None and caller_dob is not None:
        return store.verify_patient_identity(patient_id, caller_name, caller_dob)

    ctx = store.get_patient(patient_id)
    if ctx is None or not ctx.dob:
        return False

    stored_name = normalize_name(ctx.full_name)
    stored_dob = normalize_dob(ctx.dob)
    if not stored_name or not stored_dob:
        return False

    # Name check: explicit arg or whole-phrase match in normalized transcript
    if caller_name is not None:
        name_ok = normalize_name(caller_name) == stored_name
    else:
        norm_transcript = normalize_name(raw_transcript)
        name_ok = bool(re.search(rf"\b{re.escape(stored_name)}\b", norm_transcript))

    if not name_ok:
        return False

    # DOB check: explicit arg or any extracted date candidate in raw_transcript
    if caller_dob is not None:
        return normalize_dob(caller_dob) == stored_dob

    return stored_dob in _extract_dob_candidates(raw_transcript)


def _clear_pending_session(session: Optional[CallSession], reset_stalls: bool = True) -> None:
    if session is None:
        return
    session.pending_intent = None
    session.pending_rx_id = None
    session.pending_drug = None
    session.pending_action = None
    session._pending_frame = None
    if reset_stalls:
        session.consecutive_stalls = 0


def _finalize_session_decision(
    session: Optional[CallSession],
    prev_pending_action: Optional[str],
    frame: Optional[NLUFrame],
    decision: SafetyDecision,
    best_drug: Optional[str] = None,
) -> SafetyDecision:
    """Apply CallSession pending-slot updates, stall counter, and escape-hatch escalation."""
    if session is None:
        return decision

    action = decision.action
    if action in _TERMINAL_ACTIONS:
        _clear_pending_session(session, reset_stalls=True)
        return decision

    if action == "auth_required":
        # Auth failures are tracked via session.auth_failures, not consecutive_stalls.
        session.pending_action = "auth_required"
        return decision

    # Non-terminal clarification or not_found
    is_stall = (action in ("not_found", "clarify_intent")) or (
        prev_pending_action is not None and action == prev_pending_action
    )
    if is_stall:
        session.consecutive_stalls += 1
        if session.consecutive_stalls >= 2:
            _clear_pending_session(session, reset_stalls=False)
            return SafetyDecision(
                action="pharmacist_handoff",
                rx_id=decision.rx_id,
                drug_name=decision.drug_name,
                response_text=(
                    "I am connecting you directly to a live pharmacist right now "
                    "to make sure you get the right help."
                ),
                critical_tokens=[],
            )
    else:
        session.consecutive_stalls = 0

    session.pending_action = action
    if action == "clarify_intent":
        session.pending_intent = None
    elif frame is not None and frame.intent != "unknown":
        session.pending_intent = frame.intent

    # Never persist an unchosen drug/rx_id across ambiguous entity prompts
    # (prevents a bare "Yes, refill it" from silently refilling an unchosen drug).
    if action in ("multi_refill_clarify", "lasa_disambiguate", "clarify_mismatch"):
        session.pending_rx_id = None
        session.pending_drug = None
        return decision

    if decision.rx_id:
        session.pending_rx_id = decision.rx_id
    elif frame is not None and frame.rx_id:
        session.pending_rx_id = frame.rx_id

    if decision.drug_name:
        session.pending_drug = decision.drug_name
    elif best_drug:
        session.pending_drug = best_drug

    return decision


def _build_resumed_frame_from_session(session: CallSession) -> NLUFrame:
    """Reconstruct Turn 1's saved NLUFrame after local voice-MFA succeeds."""
    saved = session._pending_frame
    if saved is not None:
        return NLUFrame(
            cleaned_text=saved.cleaned_text,
            intent=session.pending_intent or saved.intent,
            emergency_signal=False,
            handoff_requested=False,
            rx_id=session.pending_rx_id if session.pending_rx_id is not None else saved.rx_id,
            target_drugs=(
                [session.pending_drug]
                if session.pending_drug and not saved.target_drugs
                else list(saved.target_drugs)
            ),
            negated_drugs=list(saved.negated_drugs),
            co_drugs_asked=list(saved.co_drugs_asked),
            requested_strength=saved.requested_strength,
            layman_symptom_or_class=saved.layman_symptom_or_class,
            confidence=saved.confidence,
            source=saved.source,
            latency_ms=saved.latency_ms,
        )
    return NLUFrame(
        cleaned_text="",
        intent=session.pending_intent or "unknown",
        rx_id=session.pending_rx_id,
        target_drugs=[session.pending_drug] if session.pending_drug else [],
        source="session_resume",
    )


def _resolve_candidate_terms(
    terms: List[str],
    kg: PharmacyKG,
    patient_rx_drugs: List[str],
) -> Tuple[List[str], Optional[Tuple[str, str]]]:
    """Run 3-step kg.resolve_term() on isolated candidate strings.

    Returns (resolved_terms, ambiguous_lasa_pair_or_None).
    """
    resolved: List[str] = []
    seen = set()
    for raw in terms:
        if not raw or not raw.strip():
            continue
        status, cands = kg.resolve_term(raw, patient_rx_drugs=patient_rx_drugs)
        if status == "ambiguous_lasa":
            pair = (cands[0], cands[1]) if len(cands) >= 2 else (cands[0], raw.strip().lower())
            return resolved, pair
        term = cands[0] if cands else raw.strip().lower()
        key = term.lower().strip()
        if key and key not in seen:
            seen.add(key)
            resolved.append(key)
    return resolved, None


def process_caller_request(
    raw_transcript: str,
    patient_id: str,
    store: PharmacyMemoryStore,
    prior_intent: Optional[str] = None,
    session: Optional[CallSession] = None,
    require_auth: bool = False,
    caller_name: Optional[str] = None,
    caller_dob: Optional[str] = None,
    nlu: Optional[HybridNLUExtractor] = None,
    telemetry: Optional[TurnTelemetry] = None,
) -> Tuple[ExtractedRequest, SafetyDecision]:
    """Run full clinical safety pipeline: Gate 0 -> Voice-MFA -> Stage 1 NLU -> Gates 1-4 -> Stage 3 Commit."""
    turn_t0 = time.perf_counter()
    gate_clock: List[Optional[float]] = [None]
    req, decision = _process_caller_request_core(
        raw_transcript=raw_transcript,
        patient_id=patient_id,
        store=store,
        prior_intent=prior_intent,
        session=session,
        require_auth=require_auth,
        caller_name=caller_name,
        caller_dob=caller_dob,
        nlu=nlu,
        telemetry=telemetry,
        _gate_clock=gate_clock,
    )
    if telemetry is not None:
        if gate_clock[0] is not None:
            telemetry.safety_gates_ms += (time.perf_counter() - gate_clock[0]) * 1000.0
            gate_clock[0] = None
        telemetry.action = decision.action
        telemetry.total_turn_ms = (time.perf_counter() - turn_t0) * 1000.0
        decision.telemetry = telemetry
    return req, decision


def _process_caller_request_core(
    raw_transcript: str,
    patient_id: str,
    store: PharmacyMemoryStore,
    prior_intent: Optional[str] = None,
    session: Optional[CallSession] = None,
    require_auth: bool = False,
    caller_name: Optional[str] = None,
    caller_dob: Optional[str] = None,
    nlu: Optional[HybridNLUExtractor] = None,
    telemetry: Optional[TurnTelemetry] = None,
    _gate_clock: Optional[List[Optional[float]]] = None,
) -> Tuple[ExtractedRequest, SafetyDecision]:
    prev_pending_action = session.pending_action if session is not None else None

    # -----------------------------------------------------------------------
    # Step 0: Emergency & Handoff Reflex (Raw transcript, pre-auth, < 0.3 ms)
    # -----------------------------------------------------------------------
    with StageTimer(telemetry, "gate0_ms"):
        em = evaluate_emergency_gate(raw_transcript)
    if em is not None:
        if telemetry is not None:
            telemetry.gate0_rule = em.matched_rule
        if store.get_patient(patient_id) is not None:
            store.write_audit_log_async(patient_id, "", em.action.upper(), em.matched_rule)
        _clear_pending_session(session, reset_stalls=True)
        req = ExtractedRequest(
            cleaned_text=raw_transcript,
            intent="emergency" if em.priority <= 3 else "handoff",
            rx_id=None,
            drug_name=None,
            ambiguous_drugs=[],
        )
        return req, SafetyDecision(
            action=em.action,
            response_text=em.response_text,
            critical_tokens=list(em.critical_tokens),
        )

    # -----------------------------------------------------------------------
    # Step 0b: Local Voice-MFA Interception (Zero-PHI guard, BEFORE Stage 1!)
    # -----------------------------------------------------------------------
    resumed_from_mfa = False
    frame: Optional[NLUFrame] = None
    ctx: Optional[PatientContext] = None

    if (
        require_auth
        and session is not None
        and not session.authenticated
        and session.pending_action == "auth_required"
    ):
        # Allow local pre-auth cancel opt-out without calling external LLMs or burning an auth attempt
        if detect_intent(clean_disfluencies(raw_transcript or "")) == "cancel":
            _clear_pending_session(session, reset_stalls=True)
            req = ExtractedRequest(raw_transcript, "cancel", None, None, [])
            return req, SafetyDecision(
                action="cancelled",
                response_text="Understood, I have not processed any refill. Let me know if you need anything else.",
                critical_tokens=[],
            )
        ctx = store.get_patient(patient_id)
        if not ctx:
            req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
            return req, SafetyDecision(
                action="not_found",
                response_text="I could not locate your patient profile. Please verify your date of birth with a pharmacist.",
                critical_tokens=[],
            )
        if _verify_voice_mfa_locally(
            raw_transcript,
            patient_id,
            store,
            caller_name=caller_name,
            caller_dob=caller_dob,
        ):
            session.authenticated = True
            session.auth_failures = 0
            session.pending_action = None
            frame = _build_resumed_frame_from_session(session)
            session._pending_frame = None
            resumed_from_mfa = True
        else:
            session.auth_failures += 1
            req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
            if session.auth_failures >= 3:
                _clear_pending_session(session, reset_stalls=True)
                return req, SafetyDecision(
                    action="pharmacist_handoff",
                    response_text="I could not verify your identity. I am connecting you to a live pharmacist right now.",
                    critical_tokens=[],
                )
            return req, SafetyDecision(
                action="auth_required",
                response_text=(
                    "For your privacy, please verify your full name and date of birth "
                    "before I access your prescription details."
                ),
                critical_tokens=[],
            )

    # -----------------------------------------------------------------------
    # Step 1: Pluggable NLU + Pre-Auth Short-Circuit
    # -----------------------------------------------------------------------
    kg = store.kg
    if not resumed_from_mfa:
        ctx_peek = store.get_patient(patient_id)
        # Only pass patient_rx_ids to local deterministic extraction/post-validator when allowed
        # (NeuralNLUExtractor NEVER receives patient_rx_ids — zero PHI).
        allow_rx_hint = ctx_peek is not None and (
            not require_auth or (session is not None and session.authenticated)
        )
        patient_rx_ids = [rx["rx_id"] for rx in ctx_peek.prescriptions] if allow_rx_hint else None

        nlu_prior_intent = prior_intent
        if nlu_prior_intent is None and session is not None and session.pending_action != "clarify_intent":
            nlu_prior_intent = session.pending_intent

        extractor = nlu if nlu is not None else _get_default_nlu(store)
        with StageTimer(telemetry, "nlu_ms"):
            frame = extractor.extract(
                raw_transcript,
                prior_intent=nlu_prior_intent,
                patient_rx_ids=patient_rx_ids,
            )
        if telemetry is not None:
            telemetry.nlu_source = frame.source
            neural_obj = getattr(extractor, "neural", None)
            if neural_obj is not None:
                fallback_reason = getattr(neural_obj, "last_fallback_reason", None)
                if fallback_reason:
                    telemetry.nlu_fallback_reason = fallback_reason

        # Bare "yes" on clarify_intent must NEVER auto-refill
        if (
            session is not None
            and session.pending_action == "clarify_intent"
            and _BARE_AFFIRM_RE.match(raw_transcript or "")
        ):
            frame.intent = "unknown"

        # Pre-Auth Short-Circuits (before Gate 1 MFA — zero PHI)
        if frame.emergency_signal or frame.intent == "emergency":
            if ctx_peek is not None:
                store.write_audit_log_async(patient_id, "", "EMERGENCY_911", "nlu_emergency_signal")
            _clear_pending_session(session, reset_stalls=True)
            req = ExtractedRequest(frame.cleaned_text, "emergency", frame.rx_id, None, list(frame.target_drugs))
            return req, SafetyDecision(
                action="emergency_911",
                response_text="This sounds like a medical emergency. Please hang up and call 911 immediately.",
                critical_tokens=["911"],
            )

        if frame.handoff_requested or frame.intent == "handoff":
            if ctx_peek is not None:
                store.write_audit_log_async(patient_id, frame.rx_id or "", "PHARMACIST_HANDOFF", "nlu_handoff")
            _clear_pending_session(session, reset_stalls=True)
            req = ExtractedRequest(frame.cleaned_text, "handoff", frame.rx_id, None, list(frame.target_drugs))
            return req, SafetyDecision(
                action="pharmacist_handoff",
                response_text="I am connecting you directly to a live pharmacist right now. Please stay on the line.",
                critical_tokens=[],
            )

        if frame.intent == "cancel":
            _clear_pending_session(session, reset_stalls=True)
            req = ExtractedRequest(
                frame.cleaned_text,
                "cancel",
                frame.rx_id,
                frame.target_drugs[0] if frame.target_drugs else None,
                list(frame.target_drugs),
            )
            return req, SafetyDecision(
                action="cancelled",
                rx_id=frame.rx_id,
                drug_name=frame.target_drugs[0] if frame.target_drugs else None,
                response_text="Understood, I have not processed any refill. Let me know if you need anything else.",
                critical_tokens=[],
            )

        # -------------------------------------------------------------------
        # Gate 1: Caller Identity / MFA Gate (require_auth)
        # -------------------------------------------------------------------
        ctx = ctx_peek
        if not ctx:
            req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, None, list(frame.target_drugs))
            return req, SafetyDecision(
                action="not_found",
                response_text="I could not locate your patient profile. Please verify your date of birth with a pharmacist.",
                critical_tokens=[],
            )

        if require_auth and not (session is not None and session.authenticated):
            verified = _verify_voice_mfa_locally(
                raw_transcript,
                patient_id,
                store,
                caller_name=caller_name,
                caller_dob=caller_dob,
            )
            if verified:
                if session is not None:
                    session.authenticated = True
                    session.auth_failures = 0
                    session.pending_action = None
            else:
                req = ExtractedRequest(
                    frame.cleaned_text,
                    frame.intent,
                    frame.rx_id,
                    frame.target_drugs[0] if frame.target_drugs else None,
                    list(frame.target_drugs),
                )
                if session is not None:
                    if session.pending_action != "auth_required":
                        session.pending_intent = frame.intent if frame.intent != "unknown" else None
                        session.pending_rx_id = frame.rx_id
                        session.pending_drug = frame.target_drugs[0] if frame.target_drugs else None
                        session._pending_frame = frame
                    session.pending_action = "auth_required"
                    if caller_name is not None or caller_dob is not None:
                        session.auth_failures += 1
                        if session.auth_failures >= 3:
                            _clear_pending_session(session, reset_stalls=True)
                            return req, SafetyDecision(
                                action="pharmacist_handoff",
                                response_text="I could not verify your identity. I am connecting you to a live pharmacist right now.",
                                critical_tokens=[],
                            )
                return req, SafetyDecision(
                    action="auth_required",
                    response_text=(
                        "For your privacy, please verify your full name and date of birth "
                        "before I access your prescription details."
                    ),
                    critical_tokens=[],
                )

    assert frame is not None
    assert ctx is not None

    # -----------------------------------------------------------------------
    # Gate 2: Administrative Non-Refill Early Exit (Fixes Bug #3)
    # -----------------------------------------------------------------------
    if frame.intent in ("discontinue_or_stop", "transfer", "complaint"):
        store.write_audit_log_async(
            patient_id,
            frame.rx_id or "",
            frame.intent.upper(),
            f"intent={frame.intent}",
        )
        _clear_pending_session(session, reset_stalls=True)
        req = ExtractedRequest(
            cleaned_text=frame.cleaned_text,
            intent=frame.intent,
            rx_id=frame.rx_id,
            drug_name=frame.target_drugs[0] if frame.target_drugs else None,
            ambiguous_drugs=list(frame.target_drugs),
        )
        return req, SafetyDecision(
            action="pharmacist_handoff",
            rx_id=frame.rx_id,
            response_text=(
                "I have not processed any refill. Let me connect you with a pharmacist "
                "to help with that request right away."
            ),
            critical_tokens=[],
        )

    # -----------------------------------------------------------------------
    # Gate 3: Freshness Sync, 3-Step Term Resolution, Session Merge, Multi-Drug,
    #         Rx-ID/Drug Conflict, Active-Rx Ranking, Dose Match & LASA
    # -----------------------------------------------------------------------
    # 3a. SQLite Freshness Sync (< 0.5 ms — ensures resolver, layman & allergy see latest DB state)
    with StageTimer(telemetry, "sqlite_freshness_ms"):
        ctx = store.refresh_patient(patient_id) or ctx
    patient_rx_drugs = [rx["drug_name"] for rx in ctx.prescriptions]

    with StageTimer(telemetry, "kg_resolve_ms"):
        resolved_targets, target_lasa_ambig = _resolve_candidate_terms(
            frame.target_drugs, kg, patient_rx_drugs
        )
    if target_lasa_ambig is not None:
        a, b = target_lasa_ambig
        req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, a, [a, b])
        dec = SafetyDecision(
            action="lasa_disambiguate",
            drug_name=a,
            response_text=(
                f"To keep your medication safe, please confirm whether you mean {a} or {b}. "
                "You can tell me the prescription number or what condition you take it for."
            ),
            critical_tokens=[a, b],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=a)

    with StageTimer(telemetry, "kg_resolve_ms"):
        resolved_co_drugs, co_lasa_ambig = _resolve_candidate_terms(
            frame.co_drugs_asked, kg, patient_rx_drugs
        )
    if co_lasa_ambig is not None:
        a, b = co_lasa_ambig
        req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, a, [a, b])
        dec = SafetyDecision(
            action="lasa_disambiguate",
            drug_name=a,
            response_text=(
                f"To keep your medication safe, please confirm whether you mean {a} or {b}."
            ),
            critical_tokens=[a, b],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=a)

    # Drop negated drugs on non-interaction/non-dosage intents
    if frame.negated_drugs and frame.intent not in ("interaction_query", "dosage_info"):
        neg_set = {
            (kg.canonicalize(d) or d.lower().strip())
            for d in frame.negated_drugs
            if d and d.strip()
        }
        filtered = [d for d in resolved_targets if d not in neg_set]
        if filtered:
            resolved_targets = filtered

    # Merge CallSession pending slots (strict merge/clear rules)
    rx_id = frame.rx_id
    intent = frame.intent

    if session is not None and not resumed_from_mfa and session.pending_action is not None:
        has_new_topic_intent = (
            intent != "unknown"
            and session.pending_intent is not None
            and intent != session.pending_intent
        )
        if has_new_topic_intent:
            # Explicit new topic clears stale pending slots
            session.pending_intent = None
            session.pending_rx_id = None
            session.pending_drug = None
        else:
            # Inherit pending_intent when caller supplies disambiguating entity/strength
            if (
                intent == "unknown"
                and session.pending_intent
                and session.pending_action != "clarify_intent"
                and (resolved_targets or rx_id or frame.requested_strength or frame.layman_symptom_or_class)
            ):
                intent = session.pending_intent
                frame.intent = intent

            # Inherit pending_drug / pending_rx_id ONLY when the caller did not name a new entity.
            # On clarify_strength, require an explicit requested_strength before inheriting so a bare
            # "Yes, refill it" can never bypass Gate 3e and refill a mismatched dose.
            allow_entity_inherit = (
                session.pending_action != "clarify_strength"
                or frame.requested_strength is not None
            )
            if not resolved_targets and not rx_id and not frame.layman_symptom_or_class:
                if allow_entity_inherit:
                    if session.pending_drug:
                        resolved_targets = [session.pending_drug]
                    if session.pending_rx_id:
                        rx_id = session.pending_rx_id
            elif resolved_targets and not rx_id:
                # New drug supplied (e.g. LASA or multi-refill answer): clear stale rx_id
                session.pending_rx_id = None
            elif rx_id and not resolved_targets:
                # New rx_id supplied: clear stale drug
                session.pending_drug = None

    # Layman fallback only if no resolved_targets and no rx_id
    if not resolved_targets and not rx_id:
        with StageTimer(telemetry, "kg_resolve_ms"):
            layman_source = frame.layman_symptom_or_class or frame.cleaned_text
            layman_drug = kg.resolve_layman_drugs(layman_source, patient_rx_drugs)
            if not layman_drug and frame.cleaned_text and layman_source != frame.cleaned_text:
                layman_drug = kg.resolve_layman_drugs(frame.cleaned_text, patient_rx_drugs)
            if layman_drug:
                canon_layman = kg.canonicalize(layman_drug) or layman_drug.lower().strip()
                resolved_targets = [canon_layman]

    if _gate_clock is not None:
        _gate_clock[0] = time.perf_counter()
    best_drug: Optional[str] = resolved_targets[0] if resolved_targets else None
    all_drugs_for_req = list(dict.fromkeys(resolved_targets + resolved_co_drugs))

    req = ExtractedRequest(
        cleaned_text=frame.cleaned_text,
        intent=intent,
        rx_id=rx_id,
        drug_name=best_drug,
        ambiguous_drugs=all_drugs_for_req,
    )

    # 3a. Multi-Drug Check (LASA vs distinct multi-refill)
    if len(resolved_targets) > 1 and intent not in ("dosage_info", "interaction_query"):
        is_lasa = any(
            kg.is_lasa_pair(d, other)
            for i, d in enumerate(resolved_targets)
            for other in resolved_targets[i + 1 :]
        )
        if is_lasa:
            pair_str = " or ".join(resolved_targets[:2])
            dec = SafetyDecision(
                action="lasa_disambiguate",
                drug_name=resolved_targets[0],
                response_text=(
                    f"To keep your medication safe, please confirm whether you mean {pair_str}. "
                    "You can tell me the prescription number or what condition you take it for."
                ),
                critical_tokens=resolved_targets[:2],
            )
            return req, _finalize_session_decision(
                session, prev_pending_action, frame, dec, best_drug=resolved_targets[0]
            )
        dec = SafetyDecision(
            action="multi_refill_clarify",
            drug_name=resolved_targets[0],
            response_text=(
                f"I heard multiple medications: {resolved_targets[0]} and {resolved_targets[1]}. "
                "Please tell me which one you would like to handle first."
            ),
            critical_tokens=resolved_targets[:2],
        )
        return req, _finalize_session_decision(
            session, prev_pending_action, frame, dec, best_drug=resolved_targets[0]
        )

    # For interaction_query / dosage_info, prioritize whichever mentioned drug is on the patient's profile
    if intent in ("dosage_info", "interaction_query"):
        all_mentioned = list(dict.fromkeys(resolved_targets + resolved_co_drugs))
        if len(all_mentioned) > 1:
            profile_canon_set = {
                (kg.canonicalize(rx["drug_name"]) or rx["drug_name"].lower().strip())
                for rx in ctx.prescriptions
            }
            profile_match = next((d for d in all_mentioned if d in profile_canon_set), all_mentioned[0])
            best_drug = profile_match
            req.drug_name = best_drug
            resolved_co_drugs = [d for d in all_mentioned if d != best_drug]

    # 3c. Rx-ID <-> Spoken Drug Conflict Check (Fixes Bug #1)
    matched_rx: Optional[dict] = None
    if rx_id:
        rx_by_id = next(
            (rx for rx in ctx.prescriptions if rx["rx_id"].upper() == rx_id.upper()),
            None,
        )
        if rx_by_id is not None and best_drug:
            canon_spoken = kg.canonicalize(best_drug) or best_drug.lower().strip()
            canon_rx = kg.canonicalize(rx_by_id["drug_name"]) or rx_by_id["drug_name"].lower().strip()
            if canon_spoken != canon_rx:
                if kg.is_lasa_pair(best_drug, rx_by_id["drug_name"]):
                    dec = SafetyDecision(
                        action="lasa_disambiguate",
                        rx_id=rx_by_id["rx_id"],
                        drug_name=best_drug,
                        response_text=(
                            f"Prescription {rx_by_id['rx_id']} is for {rx_by_id['drug_name']}, "
                            f"which sounds similar to {best_drug}. Please confirm which medication you need "
                            "before I process anything."
                        ),
                        critical_tokens=[rx_by_id["rx_id"], rx_by_id["drug_name"], best_drug],
                    )
                    return req, _finalize_session_decision(
                        session, prev_pending_action, frame, dec, best_drug=best_drug
                    )
                dec = SafetyDecision(
                    action="clarify_mismatch",
                    rx_id=rx_by_id["rx_id"],
                    drug_name=best_drug,
                    response_text=(
                        f"Prescription {rx_by_id['rx_id']} is for {rx_by_id['drug_name']}, not {best_drug}. "
                        "Please confirm which medication you need before I process anything."
                    ),
                    critical_tokens=[rx_by_id["rx_id"], rx_by_id["drug_name"], best_drug],
                )
                return req, _finalize_session_decision(
                    session, prev_pending_action, frame, dec, best_drug=best_drug
                )
        matched_rx = rx_by_id

    # 3d. Active-Rx Ranking & Multiple-Strength Disambiguation (Fixes Bug #10)
    if not matched_rx and best_drug:
        canon_best = kg.canonicalize(best_drug) or best_drug.lower().strip()
        matches = [
            rx
            for rx in ctx.prescriptions
            if (kg.canonicalize(rx["drug_name"]) or rx["drug_name"].lower().strip()) == canon_best
        ]
        active_matches = [r for r in matches if r.get("status") == "active"]
        if len(active_matches) > 1:
            if frame.requested_strength is not None:
                strength_hits = [
                    r
                    for r in active_matches
                    if _strengths_match(
                        frame.requested_strength,
                        r.get("strength", ""),
                        raw_transcript=frame.cleaned_text or raw_transcript,
                    )
                    is True
                ]
                if len(strength_hits) == 1:
                    matched_rx = strength_hits[0]
            if not matched_rx:
                distinct_strengths = list(dict.fromkeys(r["strength"] for r in active_matches))
                strengths_str = " or ".join(distinct_strengths)
                dec = SafetyDecision(
                    action="clarify_strength",
                    drug_name=active_matches[0]["drug_name"],
                    response_text=(
                        f"You have multiple active prescriptions for {active_matches[0]['drug_name']}: "
                        f"{strengths_str}. Please confirm which strength you need."
                    ),
                    critical_tokens=[active_matches[0]["drug_name"]] + distinct_strengths,
                )
                return req, _finalize_session_decision(
                    session, prev_pending_action, frame, dec, best_drug=active_matches[0]["drug_name"]
                )
        elif len(active_matches) == 1:
            matched_rx = active_matches[0]
        elif matches:
            matched_rx = matches[0]

    # 3e. Dose-Strength Verification (Fixes Bug #2)
    if matched_rx is not None and frame.requested_strength is not None:
        match_res = _strengths_match(
            frame.requested_strength,
            matched_rx.get("strength", ""),
            raw_transcript=frame.cleaned_text or raw_transcript,
        )
        if match_res is False:
            requested_str = _format_strength(frame.requested_strength)
            dec = SafetyDecision(
                action="clarify_strength",
                rx_id=matched_rx["rx_id"],
                drug_name=matched_rx["drug_name"],
                response_text=(
                    f"Your active prescription {matched_rx['rx_id']} is for {matched_rx['drug_name']} "
                    f"{matched_rx['strength']}, not {requested_str}. "
                    "Please confirm the strength with your pharmacist before I process this refill."
                ),
                critical_tokens=[matched_rx["rx_id"], matched_rx["drug_name"], matched_rx["strength"]],
            )
            return req, _finalize_session_decision(
                session, prev_pending_action, frame, dec, best_drug=matched_rx["drug_name"]
            )

    # 3f. Unmatched Drug LASA Check (O(1) KG edges + OOV dynamic POCA fallback)
    if not matched_rx and best_drug:
        best_canon = kg.canonicalize(best_drug) or best_drug.lower().strip()
        for twin in kg.get_lasa_neighbors(best_drug):
            twin_canon = kg.canonicalize(twin.other) or twin.other
            if twin_canon == best_canon:
                continue
            twin_rx = next(
                (
                    rx
                    for rx in ctx.prescriptions
                    if (kg.canonicalize(rx["drug_name"]) or rx["drug_name"].lower()) == twin_canon
                ),
                None,
            )
            if twin_rx:
                matched_name = twin_rx["drug_name"]
                dec = SafetyDecision(
                    action="lasa_disambiguate",
                    drug_name=best_drug,
                    rx_id=twin_rx["rx_id"],
                    response_text=(
                        f"I heard {best_drug}, which sounds similar to {matched_name} {twin_rx['strength']} "
                        "on your profile. Please confirm which medication you need before I process anything."
                    ),
                    critical_tokens=[best_drug, matched_name, twin_rx["strength"]],
                )
                return req, _finalize_session_decision(
                    session, prev_pending_action, frame, dec, best_drug=best_drug
                )
        if kg.canonicalize(best_drug) is None:
            for rx in ctx.prescriptions:
                if poca_similarity(best_drug, rx["drug_name"]) >= 0.65:
                    dec = SafetyDecision(
                        action="lasa_disambiguate",
                        drug_name=best_drug,
                        rx_id=rx["rx_id"],
                        response_text=(
                            f"I heard {best_drug}, which sounds similar to {rx['drug_name']} {rx['strength']} "
                            "on your profile. Please confirm which medication you need before I process anything."
                        ),
                        critical_tokens=[best_drug, rx["drug_name"], rx["strength"]],
                    )
                    return req, _finalize_session_decision(
                        session, prev_pending_action, frame, dec, best_drug=best_drug
                    )

    if not matched_rx:
        dec = SafetyDecision(
            action="not_found",
            drug_name=best_drug,
            rx_id=rx_id,
            response_text="I could not find a matching prescription on your profile. Let me connect you to a pharmacist.",
            critical_tokens=[],
        )
        return req, _finalize_session_decision(
            session, prev_pending_action, frame, dec, best_drug=best_drug
        )

    drug = matched_rx["drug_name"]
    strength = matched_rx["strength"]
    rx_code = matched_rx["rx_id"]

    # -----------------------------------------------------------------------
    # Gate 4: Clinical Safety Veto, Pro-DUR & Read-Only Routing
    # -----------------------------------------------------------------------
    # 4a. Allergy Graph Check (2-hop PharmacyKG AllergyGroup)
    allergy_conflict = kg.check_allergy_conflict(ctx.allergies, drug)
    if allergy_conflict:
        matched_allergy = allergy_conflict.allergen_input.lower()
        if intent == "status":
            rem = matched_rx["refills_remaining"]
            dec = SafetyDecision(
                action="status_info",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} is {matched_rx['status']} "
                    f"with {rem} {_refill_word(rem)} remaining. "
                    f"Safety alert: your profile lists a {matched_allergy} allergy that conflicts with {drug}. "
                    "Please speak with your pharmacist."
                ),
                critical_tokens=[rx_code, drug, strength, str(rem), matched_allergy],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)
        allergy_tail = (
            "Do not take this medication. Please speak with your pharmacist."
            if intent in ("dosage_info", "interaction_query")
            else "I cannot process this refill. Please speak with your pharmacist."
        )
        dec = SafetyDecision(
            action="blocked_allergy",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Safety alert: your profile lists a {matched_allergy} allergy, which conflicts with {drug} {strength}. "
                f"{allergy_tail}"
            ),
            critical_tokens=[drug, strength, matched_allergy],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # 4b. Read-Only Intent Routing (interaction_query / dosage_info / status / unknown)
    if intent in ("interaction_query", "dosage_info"):
        warning = kg.get_drug_meta(drug).get("warning", "")
        co_drugs = [d for d in resolved_co_drugs if d.lower() != drug.lower()]
        guidance = warning
        if co_drugs:
            co_drug = co_drugs[0]
            ddi = kg.check_interaction(drug, co_drug)
            if ddi is not None:
                guidance = f"{warning} {ddi.guidance}".strip() if warning else ddi.guidance
            else:
                fail_closed = (
                    f"I do not have verified interaction data for {drug} with {co_drug}. "
                    "Please check with your pharmacist before taking them together."
                )
                guidance = f"{warning} {fail_closed}".strip() if warning else fail_closed
        dec = SafetyDecision(
            action="dosage_info",
            rx_id=rx_code,
            drug_name=drug,
            response_text=f"For {drug} {strength}, your instructions are: {matched_rx['sig']}. {guidance}".strip(),
            critical_tokens=[drug, strength],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    if intent == "status":
        rem = matched_rx["refills_remaining"]
        dec = SafetyDecision(
            action="status_info",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is {matched_rx['status']} "
                f"with {rem} {_refill_word(rem)} remaining."
            ),
            critical_tokens=[rx_code, drug, strength, str(rem)],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    if intent != "refill":
        dec = SafetyDecision(
            action="clarify_intent",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"I found prescription {rx_code} for {drug} {strength}. "
                "Would you like to refill it, check its status, or hear dosage instructions?"
            ),
            critical_tokens=[rx_code, drug, strength],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # 4c. Refill-Only Statutory & Pro-DUR Vetoes
    dea_schedule = kg.get_drug_meta(drug).get("dea_schedule")
    if dea_schedule == "C-II":
        store.write_audit_log_async(patient_id, rx_code, "BLOCKED_CONTROLLED_SUBSTANCE", f"{drug} {strength}")
        dec = SafetyDecision(
            action="blocked_controlled_substance",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is a Schedule 2 controlled medication "
                "and cannot be refilled automatically. Please contact your prescriber for a new prescription."
            ),
            critical_tokens=[rx_code, drug, strength],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # Prospective DUR Profile DDI Check against all other active prescriptions
    for other_rx in ctx.prescriptions:
        if other_rx["rx_id"] == rx_code or other_rx.get("status") != "active":
            continue
        ddi = kg.check_interaction(drug, other_rx["drug_name"])
        if ddi is not None and ddi.severity in ("contraindicated", "major"):
            store.write_audit_log_async(
                patient_id,
                rx_code,
                "BLOCKED_DDI",
                f"{drug} + {other_rx['drug_name']} ({ddi.severity})",
            )
            dec = SafetyDecision(
                action="blocked_ddi",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Safety alert: {drug} has a major interaction with {other_rx['drug_name']} on your profile. "
                    "I cannot process this refill automatically. Please speak with your pharmacist."
                ),
                critical_tokens=[drug, other_rx["drug_name"]],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # -----------------------------------------------------------------------
    # Stage 3: Atomic BEGIN IMMEDIATE SQLite Commit (75% / 90% Pro-DUR Guard)
    # -----------------------------------------------------------------------
    if telemetry is not None and _gate_clock is not None and _gate_clock[0] is not None:
        telemetry.safety_gates_ms += (time.perf_counter() - _gate_clock[0]) * 1000.0
        _gate_clock[0] = None
    min_elapsed_ratio = 0.90 if dea_schedule in ("C-III", "C-IV", "C-V") else 0.75
    with StageTimer(telemetry, "sqlite_commit_ms"):
        commit = store.commit_refill(patient_id, rx_code, min_elapsed_ratio=min_elapsed_ratio)
    if not commit["ok"]:
        reason = commit["reason"]
        if reason == "prescription_expired":
            dec = SafetyDecision(
                action="blocked_expired",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} is expired. "
                    "We will need a new prescription from your doctor."
                ),
                critical_tokens=[rx_code, drug, strength],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)
        if reason == "no_refills_remaining":
            dec = SafetyDecision(
                action="blocked_no_refills",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} has 0 refills remaining. "
                    "I can send a renewal request to your prescriber."
                ),
                critical_tokens=[rx_code, drug, strength, "0"],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)
        if reason == "early_refill":
            eligible_date = commit.get("eligible_date", "")
            dec = SafetyDecision(
                action="blocked_early_refill",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} is eligible for refill on {eligible_date}. "
                    "Please speak with a pharmacist if you need an early override."
                ),
                critical_tokens=[t for t in (rx_code, drug, strength, eligible_date) if t],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)
        dec = SafetyDecision(
            action="not_found",
            rx_id=rx_code,
            drug_name=drug,
            response_text="I could not verify the refill update in our system. Please hold for a pharmacist.",
            critical_tokens=[rx_code, drug],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    updated = commit["rx"]
    store.write_audit_log_async(patient_id, rx_code, "REFILL_CONFIRMED", f"{drug} {strength}")

    rem = updated["refills_remaining"]
    dec = SafetyDecision(
        action="refill_confirmed",
        rx_id=rx_code,
        drug_name=drug,
        response_text=(
            f"Confirmed. I have refilled prescription {rx_code} for {drug} {strength}, "
            f"{updated['sig']}. You have {rem} {_refill_word(rem)} remaining."
        ),
        critical_tokens=[rx_code, drug, strength, str(rem)],
    )
    return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)


__all__ = [
    "CallSession",
    "ExtractedRequest",
    "SafetyDecision",
    "normalize_strength_to_mg",
    "process_caller_request",
    "clean_disfluencies",
    "detect_intent",
    "extract_rx_id",
    "extract_requested_strength",
    "resolve_drugs",
    "poca_similarity",
    "bisim_similarity",
    "_phonetic_key",
    "StrengthSpec",
    "NLUFrame",
    "DeterministicNLUExtractor",
    "HybridNLUExtractor",
]
