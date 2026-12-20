"""
safety_gate.py
Clinical safety veto gates, multi-turn CallSession state machine,
OfferToken closed confirmation, PharmacyVoiceGateway, and turn orchestration.

Exact execution order:
  Gate 0: Emergency & Handoff Reflex (raw transcript, pre-auth, < 0.5 ms)
  Local Voice-MFA Interception + Residual Re-Evaluation (zero-PHI guard, BEFORE Stage 1)
  Stage 1: Pluggable JSON-Only NLU + SemanticVerifier + Pre-Auth Short-Circuit + OfferToken Gate
  Gate 1: Caller Identity / Opaque Server-Side Call Auth (require_auth)
  Gate 2: Administrative Non-Refill Early Exit + Spoken Reaction Preemption
  Gate 3: Authoritative SQLite Freshness Sync, Provenance Resolution, ProductSpec,
          Multi-Target, Rx-ID Freeze, Active-Rx Ranking, Exact Fraction Dose Match, LASA
  Gate 4: Conservation-of-Semantics Allergy Graph, H2 Active/Reviewed SIG Gate,
          Exhaustive Multi-Pair DDI & Pro-DUR, C10 Fail-Closed DEA Schedule, M5 SIG Check
  Stage 3: OfferToken Confirmation or Atomic Sink Commit (LegacyDirectSink / PendingRequestSink)
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Set, Tuple
from zoneinfo import ZoneInfo

from .emergency_gate import evaluate_emergency_gate
from .gradium_bridge import (
    SynthesisResult,
    _check_pcm_integrity,
    check_critical_tokens,
    verify_readback,
)
from .knowledge_graph import PharmacyKG, _phonetic_key, bisim_similarity, poca_similarity
from .memory_store import (
    PatientContext,
    PharmacyMemoryStore,
    StoreBusyError,
    normalize_dob,
    normalize_name,
)
from .nlu_extractor import (
    ComboQty,
    DeterministicNLUExtractor,
    DrugMention,
    HybridNLUExtractor,
    NLUFrame,
    QuantityExpr,
    RatioQty,
    ScalarQty,
    StrengthSpec,
    _SPOKEN_REACTION_RE,
    extract_all_rx_ids,
    _id_token,
    has_spoken_reaction_disclosure,
    clean_disfluencies,
    compare_quantities,
    detect_intent,
    extract_all_strengths,
    extract_quantity_exprs,
    extract_requested_strength,
    extract_rx_id,
    post_validate_nlu_frame,
    resolve_drugs,
)
from .normalizer import ClinicalNormalizer
from .telemetry import StageTimer, TurnTelemetry

VALID_SAFETY_ACTIONS: FrozenSet[str] = frozenset({
    "clarify_product",
    "eligibility_info",
    "refill_confirmed",
    "receipt_replay",
    "refill_requested",
    "confirm_refill",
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
    "auth_required",
    "lasa_disambiguate",
    "multi_refill_clarify",
    "clarify_mismatch",
    "clarify_strength",
    "clarify_intent",
    "not_found",
})

POLICY_VERSION = "2026.12.tier1"
DEFAULT_OFFER_TTL_SEC = 180.0

_TERMINAL_ACTIONS: FrozenSet[str] = frozenset({
    "refill_confirmed",
    "receipt_replay",
    "refill_requested",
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

_DEFAULT_NLU_LOCK = threading.Lock()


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
    transfer_state: Optional[str] = None
    receipt_id: Optional[str] = None
    offer_id: Optional[str] = None


@dataclass
class _Receipt:
    """Private, short-lived playback snapshot. No fulfillment capability."""
    receipt_id: str
    patient_id: str
    call_id: str
    incarnation_id: str
    require_auth: bool
    deadline: float
    text: str
    tokens: tuple[str, ...]
    failed: bool = False


@dataclass
class OfferToken:
    """Inert, single-use, expiring confirmation token bound to session, profile, and KG (C3, C16)."""

    offer_id: str
    call_id: str
    incarnation_id: str
    patient_id: str
    rx_id: str
    product_fingerprint: str
    profile_digest: str
    kg_version_sha256: str
    policy_version: str
    turn_seq: int
    playback_generation: int
    requires_playback_gate: bool
    expires_at_mono: float
    review_only: bool = False
    spent: bool = False
    drug_name: str = ""
    strength: str = ""
    sig: str = ""
    dea_schedule: str = "UNSCHEDULED"
    min_elapsed_pct: int = 75

    def derive_request_key(self) -> str:
        raw = (
            f"{self.call_id}|{self.patient_id}|{self.rx_id}|"
            f"{self.product_fingerprint}|{self.profile_digest}|{self.turn_seq}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


@dataclass
class CallSession:
    """Lightweight per-call RAM-only multi-turn state (zero persistence)."""

    authenticated: bool = False
    pending_intent: Optional[str] = None
    clarification_until: float = 0.0
    needs_product_details: bool = False
    products: tuple[str, ...] = ()
    pending_rx_id: Optional[str] = None
    pending_drug: Optional[str] = None
    pending_action: Optional[str] = None
    consecutive_stalls: int = 0
    auth_failures: int = 0
    call_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    incarnation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    bound_patient_id: Optional[str] = None
    turn_seq: int = 0
    active_offer: Optional[OfferToken] = None
    _pending_frame: Optional[NLUFrame] = field(default=None, repr=False)
    _receipt: Optional[_Receipt] = field(default=None, repr=False)


def record_delivery(session: CallSession, decision: SafetyDecision, delivered: bool) -> bool:
    """Acknowledge actual playback, never synthesis. Ignore stale callbacks."""
    if decision.offer_id and session.active_offer and session.active_offer.offer_id == decision.offer_id:
        if not delivered:
            _clear_pending_session(session)
        return True
    snapshot = session._receipt
    if not snapshot or snapshot.receipt_id != decision.receipt_id:
        return False
    if delivered:
        session._receipt = None
    else:
        snapshot.failed = True
    return True


def recover_receipt(session: CallSession, patient_id: str, store: PharmacyMemoryStore) -> Optional[SafetyDecision]:
    """Repeat only the last unacknowledged result within its authorized call."""
    snapshot = session._receipt
    if not snapshot or session.active_offer or session.pending_action:
        return None
    if (snapshot.patient_id != patient_id or session.bound_patient_id != patient_id
            or snapshot.call_id != session.call_id or snapshot.incarnation_id != session.incarnation_id
            or time.monotonic() >= snapshot.deadline or not session.authenticated):
        session._receipt = None
        return None
    if snapshot.require_auth:
        try:
            authorized = store.is_call_authorized(session.call_id, patient_id, store.refresh_patient(patient_id))
        except StoreBusyError:
            return None
        if not authorized:
            session._receipt = None
            return None
    return SafetyDecision(action="receipt_replay", response_text=snapshot.text,
                          critical_tokens=list(snapshot.tokens), receipt_id=snapshot.receipt_id)



# ---------------------------------------------------------------------------
# Protocols: SemanticVerifier (Tier 2 Hook) & RefillFulfillmentSink (C16)
# ---------------------------------------------------------------------------


class SemanticVerifier(Protocol):
    """Pluggable semantic verifier protocol (no-op in Tier 1, local ONNX NLI in Tier 2)."""

    data_boundary: str

    def verify_intake(self, raw_transcript: str, frame: NLUFrame) -> Optional[str]:
        """Optionally return a clinical_escalation route ('emergency_911', etc.) or None."""
        ...


class NullSemanticVerifier:
    data_boundary: str = "local"

    def verify_intake(self, raw_transcript: str, frame: NLUFrame) -> Optional[str]:
        del raw_transcript, frame
        return None


class RefillFulfillmentSink(Protocol):
    """Pluggable write sink separating direct eval commits from supervised pending requests."""

    def submit(
        self,
        store: PharmacyMemoryStore,
        *,
        patient_id: str,
        rx: dict,
        offer: Optional[OfferToken],
        expected_profile_digest: str,
        expected_kg_version: str,
        min_elapsed_pct: int,
        dea_schedule: str,
    ) -> dict:
        ...


class SyntheticFulfillment:
    """Explicit demo policy. Never install this in the supervised gateway."""

    def __init__(self, *, review_all=False):
        self.review_all = review_all

    def needs_review(self, schedule, rx):
        # Fictional pharmacy policy: review the final authorization before renewal.
        return self.review_all or schedule != "UNSCHEDULED" or rx["refills_remaining"] == 1

    def submit(self, store, *, offer, **kwargs):
        if offer is None or offer.review_only != self.needs_review(offer.dea_schedule, kwargs["rx"]):
            return {"ok": False, "reason": "profile_changed"}
        sink = PendingRequestSink() if offer.review_only else LegacyDirectSink()
        return sink.submit(store, offer=offer, **kwargs)


class LegacyDirectSink:
    """Direct BEGIN IMMEDIATE refill decrement for synthetic single-turn eval/test compatibility."""

    def submit(
        self,
        store: PharmacyMemoryStore,
        *,
        patient_id: str,
        rx: dict,
        offer: Optional[OfferToken],
        expected_profile_digest: str,
        expected_kg_version: str,
        min_elapsed_pct: int,
        dea_schedule: str,
    ) -> dict:
        del offer
        res = store.commit_refill(
            patient_id,
            rx["rx_id"],
            min_elapsed_pct=min_elapsed_pct,
            expected_profile_digest=expected_profile_digest,
            expected_kg_version=expected_kg_version,
            dea_schedule=dea_schedule,
        )
        if res.get("ok"):
            res["action"] = "refill_confirmed"
        return res


class PendingRequestSink:
    """Idempotent pending pharmacist-review queue sink (mandatory in PharmacyVoiceGateway, C16)."""

    def submit(
        self,
        store: PharmacyMemoryStore,
        *,
        patient_id: str,
        rx: dict,
        offer: Optional[OfferToken],
        expected_profile_digest: str,
        expected_kg_version: str,
        min_elapsed_pct: int,
        dea_schedule: str,
    ) -> dict:
        rx_code = rx["rx_id"]
        drug = rx["drug_name"]
        strength = rx["strength"]
        fp = f"{drug}|{strength}|{rx.get('product_code') or ''}"
        if offer is not None:
            request_key = offer.derive_request_key()
        else:
            request_key = hashlib.sha256(
                f"direct|{patient_id}|{rx_code}|{fp}|{expected_profile_digest}|{uuid.uuid4()}".encode("utf-8")
            ).hexdigest()[:32]
        res = store.submit_refill_request(
            request_key=request_key,
            patient_id=patient_id,
            rx_id=rx_code,
            product_fingerprint=fp,
            expected_profile_digest=expected_profile_digest,
            expected_kg_version=expected_kg_version,
            min_elapsed_pct=min_elapsed_pct,
            dea_schedule=dea_schedule,
        )
        if res.get("ok"):
            res["action"] = "refill_requested"
        return res


# ---------------------------------------------------------------------------
# Patterns & Helpers
# ---------------------------------------------------------------------------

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

_MONTH_WORDS = (
    "january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    "july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec"
)

_SPOKEN_DOB_ORDINAL_MAP: Dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "twenty-first": 21, "twenty first": 21, "twenty-second": 22,
    "twenty second": 22, "twenty-third": 23, "twenty third": 23, "twenty-fourth": 24,
    "twenty fourth": 24, "twenty-fifth": 25, "twenty fifth": 25, "twenty-sixth": 26,
    "twenty sixth": 26, "twenty-seventh": 27, "twenty seventh": 27, "twenty-eighth": 28,
    "twenty eighth": 28, "twenty-ninth": 29, "twenty ninth": 29, "thirtieth": 30,
    "thirty-first": 31, "thirty first": 31,
}

_SPOKEN_DOB_RE = re.compile(
    rf"\b(?P<month>{_MONTH_WORDS})\s+"
    r"(?P<day>(?:twenty[\s-]+|thirty[\s-]+)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
    r"tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|"
    r"twentieth|thirtieth|\d{1,2}(?:st|nd|rd|th)?))\s*(?:,|\s)+(?P<year>\d{4})\b",
    re.IGNORECASE,
)

_BARE_AFFIRM_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|correct|right|please|go\s+ahead)[\.\!\?\s]*$",
    re.IGNORECASE,
)

# Closed positive voice confirmation for OfferToken (rejects bare "yes", questions, conditionals, negations)
_CLOSED_CONFIRM_RE = re.compile(
    r"^\s*(?:(?:yes|yeah|please)[,\s]+)?(?:confirm(?:\s+(?:it|that|the\s+refill|my\s+refill|refill))?|"
    r"submit(?:\s+(?:it|that|the\s+refill|my\s+refill))?|"
    r"(?:yes|yeah)[,\s]+(?:please\s+)?(?:refill|submit|confirm|go\s+ahead\s+and\s+(?:submit|refill))(?:\s+(?:it|that|now))?)[\.\!\s]*$",
    re.IGNORECASE,
)
_CONFIRM_BLOCKERS_RE = re.compile(
    r"\?|\b(?:no|not|don'?t|do\s+not|cancel|never\s*mind|wait|stop|if|unless|whether|maybe|might|what|when|how|why|which)\b",
    re.IGNORECASE,
)

# ER location masking before post-nominal product modifier extraction (C8)
_ER_LOCATION_MASK_RE = re.compile(
    r"\b(?:the\s+ER|from\s+(?:the\s+)?ER|at\s+(?:the\s+)?ER|in\s+(?:the\s+)?ER|"
    r"to\s+(?:the\s+)?ER|ER\s+(?:doctor|visit|bill|nurse|prescribed))\b",
    re.IGNORECASE,
)

# Spoken allergy / adverse reaction disclosure guard (C11 — single source of truth)
_SPOKEN_REACTION_DISCLOSURE_RE = _SPOKEN_REACTION_RE

# Pre-write M5 clinical SIG completeness guard
_UNSPEAKABLE_SIG_RATE_RE = re.compile(r"/(?:kg|m2|m\^2)\b|\b\d+:\d{3,}\b", re.IGNORECASE)
_UNEXPANDED_Q_CODE_RE = re.compile(
    r"\bq(?:\.[a-z.]+\.?|[0-9]+(?:-[0-9]+)?[a-z]*|[a-tv-z][a-z]{0,4})\b",
    re.IGNORECASE,
)
_SUPPORTED_Q_CODES_RE = re.compile(r"^(?:qd|qod|qwk|qhs|qam|qpm|q\d+h|q\d+-\d+h)$", re.IGNORECASE)
_OPHTHALMIC_CUE_RE = re.compile(r"\b(?:drop|drops|gtt|gtts|eye|ophthalmic|ocular|instill)\b", re.IGNORECASE)


def _is_speakable_clinical_sig(raw_sig: str, *, route: Optional[str] = None) -> bool:
    """Pre-write M5 fail-closed SIG completeness check."""
    if not raw_sig or not raw_sig.strip():
        return False
    try:
        from . import normalizer as _norm_mod

        fn = getattr(_norm_mod, "normalize_clinical_sig", None)
        if callable(fn):
            res = fn(raw_sig, route=route)
            return bool(res)
    except ValueError:
        return False
    except Exception:
        return False

    if _UNSPEAKABLE_SIG_RATE_RE.search(raw_sig):
        return False
    if re.search(r"\b(?:then\s+stop|taper)\b", raw_sig, re.IGNORECASE):
        return False
    if re.search(r"\bOD\b", raw_sig):
        if (route or "").lower() != "ophthalmic" and not _OPHTHALMIC_CUE_RE.search(raw_sig):
            return False
    for m_q in _UNEXPANDED_Q_CODE_RE.finditer(raw_sig):
        tok = m_q.group(0)
        if not _SUPPORTED_Q_CODES_RE.match(tok):
            return False
    return True


def _get_default_nlu(store: PharmacyMemoryStore) -> HybridNLUExtractor:
    """Thread-safe lazy HybridNLUExtractor singleton per store/KG (M2)."""
    with _DEFAULT_NLU_LOCK:
        cached = getattr(store, "_default_nlu", None)
        if cached is None or (store.kg is not None and cached.kg is not store.kg):
            cached = HybridNLUExtractor(kg=store.kg)
            setattr(store, "_default_nlu", cached)
        return cached


def _refill_word(count: int) -> str:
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
    if u in ("iu", "meq", "%", "u"):
        return (float(value), u)
    return None


def _strengths_match(
    requested: StrengthSpec,
    rx_strength_str: str,
    raw_transcript: str = "",
    *,
    allow_combo_primary_only: bool = False,
) -> Optional[bool]:
    """Fail-closed exact Fraction UCUM strength comparison (C9)."""
    rx_exprs, rx_invalid = extract_quantity_exprs(rx_strength_str or "")
    if rx_invalid or not rx_exprs:
        return None

    req_exprs, req_invalid = extract_quantity_exprs(raw_transcript) if raw_transcript else ([], False)
    if req_invalid:
        return False

    if not req_exprs:
        dim_map = {"mg": "MASS", "mcg": "MASS", "g": "MASS", "ml": "VOLUME", "l": "VOLUME", "iu": "ACTIVITY", "u": "ACTIVITY", "meq": "EQUIV", "%": "PERCENT"}
        dim = dim_map.get(requested.unit.lower().strip())
        if not dim:
            return None
        from fractions import Fraction

        req_exprs = [ScalarQty(value=Fraction(str(requested.value)), unit=requested.unit.lower().strip(), dim=dim)]

    # Multiple distinct competing product strengths in utterance (e.g. "5 mg or 10 mg") -> fail closed
    if len(req_exprs) > 1:
        return False

    return compare_quantities(
        req_exprs[0],
        rx_exprs[0],
        allow_combo_primary_only=allow_combo_primary_only,
    )


def _format_strength(spec: StrengthSpec) -> str:
    return f"{spec.value:g} {spec.unit}"


def _extract_dob_spans(text: str) -> List[Tuple[str, int, int]]:
    """Extract normalized DOBs with exact character spans for Step 0b residual stripping (C14)."""
    results: List[Tuple[str, int, int]] = []
    seen: set = set()
    if not text:
        return results
    for pat in _DOB_PATTERNS:
        for m in pat.finditer(text):
            norm = normalize_dob(m.group(0))
            if norm and norm not in seen:
                seen.add(norm)
                results.append((norm, m.start(), m.end()))
    for m in _SPOKEN_DOB_RE.finditer(text):
        day_raw = re.sub(r"\s+", " ", m.group("day").lower().strip())
        day_num = _SPOKEN_DOB_ORDINAL_MAP.get(day_raw)
        if day_num is None:
            digits = re.sub(r"[^0-9]", "", day_raw)
            day_num = int(digits) if digits else None
        if day_num is not None:
            candidate = f"{m.group('month')} {day_num} {m.group('year')}"
            norm = normalize_dob(candidate)
            if norm and norm not in seen:
                seen.add(norm)
                results.append((norm, m.start(), m.end()))
    return results


def _extract_dob_candidates(text: str) -> List[str]:
    return [d for d, _, _ in _extract_dob_spans(text)]


def _extract_mfa_name_and_dob(
    raw_transcript: str,
    stored_name: str,
) -> Tuple[Optional[str], Optional[Tuple[str, int, int]]]:
    """Extract matching name span and DOB span locally from raw_transcript."""
    norm_transcript = normalize_name(raw_transcript)
    matched_name: Optional[str] = None
    if stored_name and re.search(rf"\b{re.escape(stored_name)}\b", norm_transcript):
        matched_name = stored_name
    dob_spans = _extract_dob_spans(raw_transcript)
    return matched_name, (dob_spans[0] if dob_spans else None)


def _strip_mfa_identity_spans(
    raw_transcript: str,
    stored_name: str,
    matched_dob_span: Optional[Tuple[str, int, int]],
) -> str:
    """Strip exact matched Name, DOB, and closed identity-framing clauses to expose residual text (C14)."""
    text = raw_transcript
    if matched_dob_span is not None:
        _, s, e = matched_dob_span
        text = text[:s] + " " + text[e:]
    if stored_name:
        tokens = stored_name.split()
        name_pat = r"\b" + r"\s+".join(re.escape(t) for t in tokens) + r"\b"
        text = re.sub(name_pat, " ", text, count=1, flags=re.IGNORECASE)

    # Leading "No," ONLY when immediately followed by an identity frame (preserving trailing "no" after Name/DOB!)
    text = re.sub(
        r"^\s*no\s*,\s*(?=(?:my\s+name\s+is|this\s+is|i'?m|i\s+am|it'?s|it\s+is)\b)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    # Closed identity-framing clauses
    text = re.sub(
        r"\b(?:my\s+name\s+is|this\s+is|i'?m|i\s+am|it'?s|it\s+is|"
        r"my\s+date\s+of\s+birth\s+is|date\s+of\s+birth(?:\s+is)?|"
        r"my\s+birthday\s+is|birthday(?:\s+is)?|dob(?:\s+is)?|born\s+on)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    # Standalone politeness / connectors
    text = re.sub(
        r"\b(?:sure|yes|okay|ok|and|please|thank\s+you|thanks)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    residual = re.sub(r"^[\s,.\-;:!?]+|[\s,.\-;:!?]+$", "", text)
    return re.sub(r"\s+", " ", residual).strip()


def _verify_voice_mfa_locally(
    raw_transcript: str,
    patient_id: str,
    store: PharmacyMemoryStore,
    call_id: str,
    caller_name: Optional[str] = None,
    caller_dob: Optional[str] = None,
) -> Tuple[bool, Optional[Tuple[str, int, int]]]:
    """100% local deterministic Name + DOB verification bound via store.authenticate_call (C6)."""
    if caller_name is not None and caller_dob is not None:
        ok = store.authenticate_call(call_id, patient_id, caller_name, caller_dob)
        return ok, None

    ctx = store.refresh_patient(patient_id)
    if ctx is None or not ctx.dob:
        store.record_auth_failure(patient_id)
        return False, None

    stored_name = normalize_name(ctx.full_name)
    matched_name, dob_span = _extract_mfa_name_and_dob(raw_transcript, stored_name)
    chosen_name = caller_name if caller_name is not None else matched_name
    chosen_dob = caller_dob if caller_dob is not None else (dob_span[0] if dob_span else None)
    ok = store.authenticate_call(call_id, patient_id, chosen_name, chosen_dob)
    return ok, dob_span


def _clear_pending_session(session: Optional[CallSession], reset_stalls: bool = True) -> None:
    if session is None:
        return
    session.pending_intent = None
    session.pending_rx_id = None
    session.pending_drug = None
    session.pending_action = None
    session.active_offer = None
    session._pending_frame = None
    session.clarification_until = 0.0
    session.needs_product_details = False
    session.products = ()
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
        session.pending_action = "auth_required"
        return decision

    if action == "confirm_refill":
        session.pending_action = "confirm_refill"
        session.consecutive_stalls = 0
        return decision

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
                    "Please contact a pharmacist directly. Live transfer is unavailable."
                ),
                critical_tokens=[],
                transfer_state="unavailable",
            )
    else:
        session.consecutive_stalls = 0

    session.pending_action = action
    if action == "clarify_intent":
        session.pending_intent = None
    elif frame is not None and frame.intent != "unknown":
        session.pending_intent = frame.intent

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
            raw_drug_mentions=list(saved.raw_drug_mentions),
            all_rx_ids=list(saved.all_rx_ids),
            drug_mentions=list(saved.drug_mentions),
            quantity_exprs=list(saved.quantity_exprs),
            has_invalid_quantity=saved.has_invalid_quantity,
            preemption_flags=list(saved.preemption_flags),
            reported_allergy_or_reaction=saved.reported_allergy_or_reaction,
            form_role=saved.form_role, original=saved.original, product_count=saved.product_count,
            uncertain=saved.uncertain, inquiry_only=saved.inquiry_only, request_words=saved.request_words,
            schedule_hint=saved.schedule_hint, indication_hint=saved.indication_hint,
            speaker_mismatch=saved.speaker_mismatch,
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
    mentions: Optional[List[DrugMention]] = None,
) -> Tuple[List[str], Optional[Tuple[str, str]], Set[str], Set[str]]:
    """Run 3-step kg.resolve_term() on isolated candidate strings preserving provenance."""
    resolved: List[str] = []
    seen = set()
    fuzzy_only: Set[str] = set()
    oov_terms: Set[str] = set()

    mention_kinds: Dict[str, str] = {}
    if mentions:
        for dm in mentions:
            mention_kinds.setdefault(dm.canonical.lower(), dm.kind)
            mention_kinds.setdefault(dm.surface.lower(), dm.kind)

    for raw in terms:
        if not raw or not raw.strip():
            continue
        low_raw = raw.strip().lower()
        mkind = mention_kinds.get(low_raw)
        if mkind == "warning_only_lasa":
            # External ISMP watch-list term: keep verbatim so Gate 3f catches LASA neighbor on profile
            if low_raw not in seen:
                seen.add(low_raw)
                resolved.append(low_raw)
            continue

        status, cands = kg.resolve_term(raw, patient_rx_drugs=patient_rx_drugs)
        if status == "ambiguous_lasa":
            pair = (cands[0], cands[1]) if len(cands) >= 2 else (cands[0], low_raw)
            return resolved, pair, fuzzy_only, oov_terms
        if status == "resolved" and cands:
            key = cands[0].lower().strip()
            if key and key not in seen:
                seen.add(key)
                resolved.append(key)
            if mkind == "fuzzy_formulary" or (not kg.canonicalize(low_raw)):
                fuzzy_only.add(key)
        else:
            if low_raw not in seen:
                seen.add(low_raw)
                resolved.append(low_raw)
            if not kg.canonicalize(low_raw):
                oov_terms.add(low_raw)
    return resolved, None, fuzzy_only, oov_terms


def _escalation_decision(route: str, rx_id: Optional[str] = None) -> Optional[SafetyDecision]:
    if route == "emergency_911":
        return SafetyDecision(
            action="emergency_911",
            response_text="This sounds like a medical emergency. Please hang up and call 911 immediately.",
            critical_tokens=["911"],
        )
    if route == "emergency_988":
        return SafetyDecision(
            action="emergency_988",
            response_text=(
                "I hear that you are going through a difficult time. Please call or text 988 "
                "to reach the Suicide and Crisis Lifeline right now, or call 911 if you are in immediate danger."
            ),
            critical_tokens=["988", "911"],
        )
    if route == "emergency_poison_control":
        return SafetyDecision(
            action="emergency_poison_control",
            response_text=(
                "Do not take another dose. Please call Poison Control immediately at "
                "1-800-222-1222, or call 911 right away if you feel dizzy, faint, or have trouble breathing."
            ),
            critical_tokens=["1-800-222-1222", "911"],
        )
    if route == "pharmacist_handoff":
        return SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_id,
            response_text=(
                "Please contact a pharmacist directly. Live transfer is unavailable."
            ),
            critical_tokens=[],
            transfer_state="unavailable",
        )
    return None


def _is_closed_voice_confirmation(raw_transcript: str) -> bool:
    s = (raw_transcript or "").strip()
    if not s or _BARE_AFFIRM_RE.match(s) or _CONFIRM_BLOCKERS_RE.search(s):
        return False
    return bool(_CLOSED_CONFIRM_RE.match(s))


def _post_mention_window(cleaned_text: str, surface: str) -> str:
    """Return text immediately after a drug mention with ER location frames masked (C8)."""
    masked = _ER_LOCATION_MASK_RE.sub(" ", cleaned_text)
    m = re.search(rf"\b{re.escape(surface)}\b", masked, flags=re.IGNORECASE)
    if not m:
        return ""
    tail = masked[m.end() :]
    # Stop at contrastive/clause boundary
    parts = re.split(r"[.!?;,]|\b(?:and|or|but|with)\b", tail, maxsplit=1)
    return parts[0].strip() if parts else ""


def _build_rx_product_spec(kg: PharmacyKG, rx: dict):
    """Build ProductSpec for a profile prescription row (C8)."""
    meta_str = " ".join(
        str(x)
        for x in (
            rx.get("strength", ""),
            rx.get("salt") or "",
            rx.get("release_form") or "",
            rx.get("dosage_form") or "",
        )
        if x
    )
    spec = kg.parse_product_spec(rx["drug_name"], allow_internal_brand_tokens=True, post_window=meta_str)
    return spec


_SIG_SCHEDULE_PATTERNS: Dict[str, Tuple[re.Pattern, str]] = {
    "night": (
        re.compile(r"\b(?:nocte|qhs|hs|bedtime|at\s+night|every\s+night|evening)\b", re.IGNORECASE),
        "at bedtime",
    ),
    "morning": (
        re.compile(r"\b(?:qam|morning|in\s+the\s+morning)\b", re.IGNORECASE),
        "in the morning",
    ),
    "twice_daily": (
        re.compile(r"\b(?:bid|twice\s+daily|twice\s+a\s+day|two\s+times\s+daily)\b", re.IGNORECASE),
        "twice daily",
    ),
    "before_meals": (
        re.compile(r"\b(?:ac|before\s+meals?|before\s+breakfast|empty\s+stomach)\b", re.IGNORECASE),
        "before meals",
    ),
    "with_food": (
        re.compile(r"\b(?:pc|with\s+food|with\s+meals?|after\s+meals?)\b", re.IGNORECASE),
        "with food",
    ),
    "as_needed": (
        re.compile(r"\b(?:prn|as\s+needed)\b", re.IGNORECASE),
        "as needed",
    ),
}


def _resolve_contextual_profile_candidates(
    ctx: PatientContext,
    kg: PharmacyKG,
    schedule_hint: str = "",
    indication_hint: str = "",
) -> Tuple[List[dict], str]:
    """Resolve zero-PHI schedule/indication hints 100% locally against patient prescriptions.

    Never auto-commits; callers must present candidates as a confirmation question.
    """
    active_rxs = [rx for rx in ctx.prescriptions if rx.get("status") == "active"]
    pool = active_rxs if active_rxs else list(ctx.prescriptions)
    if not pool:
        return [], ""

    candidates: List[dict] = []
    clue_phrase = ""

    if indication_hint:
        patient_drugs = [rx["drug_name"] for rx in pool]
        matched_drug = kg.resolve_layman_drugs(indication_hint, patient_drugs)
        if matched_drug:
            canon = (kg.canonicalize(matched_drug) or matched_drug).lower().strip()
            candidates = [
                rx for rx in pool
                if (kg.canonicalize(rx["drug_name"]) or rx["drug_name"]).lower().strip() == canon
            ]
        if not candidates:
            # Match indication hint against KG drug pharm classes directly
            hint_low = indication_hint.lower().strip()
            for rx in pool:
                node = kg.get_drug(rx["drug_name"])
                if node is not None:
                    classes_text = " ".join(getattr(node, "classes", ()) or ()).lower()
                    if hint_low and hint_low in classes_text:
                        candidates.append(rx)

    if schedule_hint and schedule_hint in _SIG_SCHEDULE_PATTERNS:
        sig_pat, human_sched = _SIG_SCHEDULE_PATTERNS[schedule_hint]
        search_pool = candidates if candidates else pool
        sched_matches = [rx for rx in search_pool if sig_pat.search(rx.get("sig", ""))]
        if sched_matches:
            candidates = sched_matches
            clue_phrase = human_sched

    # Deduplicate by rx_id preserving order
    deduped: List[dict] = []
    seen_ids: Set[str] = set()
    for rx in candidates:
        rid = rx.get("rx_id", "")
        if rid not in seen_ids:
            seen_ids.add(rid)
            deduped.append(rx)
    return deduped, clue_phrase


def _build_contextual_clarification(
    *,
    candidates: List[dict],
    clue_phrase: str,
    speaker_mismatch: bool,
    frame: NLUFrame,
    session: Optional[CallSession],
    kg: PharmacyKG,
) -> Tuple[ExtractedRequest, SafetyDecision]:
    """Build a safe clarify_product decision from locally matched contextual candidates."""
    prefix = (
        "I have cleared the previous medication and did not process a refill. "
        if speaker_mismatch
        else ""
    )
    _clear_pending_session(session)
    pending_intent = frame.intent if frame.intent in ("refill", "early_inquiry", "status", "dosage_info") else "refill"

    if len(candidates) == 1:
        cand = candidates[0]
        drug = cand["drug_name"]
        strength = cand.get("strength", "")
        rx_code = cand.get("rx_id")
        desc = f"{drug} {strength}".strip()
        sched_suffix = f" that you take {clue_phrase}" if clue_phrase else ""
        response_text = (
            f"{prefix}Are you referring to your {desc} prescription{sched_suffix}? "
            "Please confirm the medication name or prescription number."
        )
        if session is not None:
            session.pending_action = "clarify_product"
            session.pending_intent = pending_intent
            session.clarification_until = time.monotonic() + 60
            canon = kg.canonicalize(drug) or drug.lower().strip()
            session.products = (canon,)
        req = ExtractedRequest(frame.cleaned_text, frame.intent, None, None, [drug])
        dec = SafetyDecision(
            action="clarify_product",
            rx_id=rx_code,
            drug_name=drug,
            response_text=response_text,
            critical_tokens=[t for t in (drug, strength) if t],
        )
        return req, dec

    if len(candidates) >= 2:
        first = f"{candidates[0]['drug_name']} {candidates[0].get('strength', '')}".strip()
        second = f"{candidates[1]['drug_name']} {candidates[1].get('strength', '')}".strip()
        response_text = (
            f"{prefix}You have more than one matching prescription on file: {first} and {second}. "
            "Which one are you asking about?"
        )
        if session is not None:
            session.pending_action = "clarify_product"
            session.pending_intent = pending_intent
            session.clarification_until = time.monotonic() + 60
            session.products = tuple(
                dict.fromkeys((kg.canonicalize(c["drug_name"]) or c["drug_name"].lower().strip()) for c in candidates[:3])
            )
        req = ExtractedRequest(
            frame.cleaned_text,
            frame.intent,
            None,
            None,
            [c["drug_name"] for c in candidates[:2]],
        )
        dec = SafetyDecision(
            action="clarify_product",
            response_text=response_text,
            critical_tokens=[candidates[0]["drug_name"], candidates[1]["drug_name"]],
        )
        return req, dec

    response_text = (
        f"{prefix}Please confirm whose profile we should check or tell me which of your own prescriptions you need, "
        "or say pharmacist."
    )
    if session is not None:
        session.pending_action = "clarify_product"
        session.pending_intent = pending_intent
        session.clarification_until = time.monotonic() + 60
    req = ExtractedRequest(frame.cleaned_text, frame.intent, None, None, [])
    dec = SafetyDecision(
        action="clarify_product",
        response_text=response_text,
        critical_tokens=[],
    )
    return req, dec


def _find_profile_rx_for_drug(
    kg: PharmacyKG,
    prescriptions: List[dict],
    drug_name: str,
) -> Optional[dict]:
    """Find best matching profile Rx for a drug (preferring active, else first)."""
    canon = kg.canonicalize(drug_name) or drug_name.lower().strip()
    matches = [
        rx
        for rx in prescriptions
        if (kg.canonicalize(rx["drug_name"]) or rx["drug_name"].lower().strip()) == canon
    ]
    if not matches:
        return None
    return next((r for r in matches if r.get("status") == "active"), matches[0])


def _evaluate_allergy_veto(
    *,
    kg: PharmacyKG,
    ctx: PatientContext,
    intent: str,
    candidate_drugs: List[str],
    matched_rx: Optional[dict] = None,
    allow_unprofiled_profile_check: bool = False,
) -> Optional[Tuple[SafetyDecision, str]]:
    """Run Conservation-of-Semantics Gate 4a allergy check across candidate drugs."""
    seen: Set[str] = set()
    for cand in candidate_drugs:
        if not cand or not cand.strip():
            continue
        canon = kg.canonicalize(cand) or cand.lower().strip()
        if canon in seen:
            continue
        seen.add(canon)

        rx_for_drug = matched_rx
        if rx_for_drug is None or (
            (kg.canonicalize(rx_for_drug["drug_name"]) or rx_for_drug["drug_name"].lower().strip()) != canon
        ):
            rx_for_drug = _find_profile_rx_for_drug(kg, ctx.prescriptions, cand)

        drug_label = rx_for_drug["drug_name"] if rx_for_drug is not None else canon
        strength = rx_for_drug.get("strength", "") if rx_for_drug is not None else ""
        rx_code = rx_for_drug.get("rx_id") if rx_for_drug is not None else None
        drug_desc = f"{drug_label} {strength}".strip()

        allergy_res = kg.evaluate_allergy_profile(ctx.allergies, drug_label)
        if allergy_res.status == "conflict" and allergy_res.conflict is not None:
            matched_allergy = allergy_res.conflict.allergen_input.lower()
            if intent == "status" and rx_for_drug is not None:
                rem = rx_for_drug["refills_remaining"]
                return (
                    SafetyDecision(
                        action="status_info",
                        rx_id=rx_code,
                        drug_name=drug_label,
                        response_text=(
                            f"Prescription {rx_code} for {drug_desc} is {rx_for_drug['status']} "
                            f"with {rem} {_refill_word(rem)} remaining. "
                            f"Safety alert: your profile lists a {matched_allergy} allergy that conflicts with {drug_label}. "
                            "Please speak with your pharmacist."
                        ),
                        critical_tokens=[t for t in (rx_code, drug_label, strength, str(rem), matched_allergy) if t],
                    ),
                    drug_label,
                )
            allergy_tail = (
                "Do not take this medication. Please speak with your pharmacist."
                if intent in ("dosage_info", "interaction_query")
                else "I cannot process this refill. Please speak with your pharmacist."
            )
            return (
                SafetyDecision(
                    action="blocked_allergy",
                    rx_id=rx_code,
                    drug_name=drug_label,
                    response_text=(
                        f"Safety alert: your profile lists a {matched_allergy} allergy, which conflicts with {drug_desc}. "
                        f"{allergy_tail}"
                    ),
                    critical_tokens=[t for t in (drug_label, strength, matched_allergy) if t],
                ),
                drug_label,
            )

        if allergy_res.status in ("incomplete_profile", "contradictory_profile", "unresolved_allergen"):
            if rx_for_drug is None and not allow_unprofiled_profile_check:
                continue
            if intent == "status" and rx_for_drug is not None:
                rem = rx_for_drug["refills_remaining"]
                return (
                    SafetyDecision(
                        action="status_info",
                        rx_id=rx_code,
                        drug_name=drug_label,
                        response_text=(
                            f"Prescription {rx_code} for {drug_desc} is {rx_for_drug['status']} "
                            f"with {rem} {_refill_word(rem)} remaining. "
                            "Safety alert: your allergy profile requires pharmacist verification."
                        ),
                        critical_tokens=[t for t in (rx_code, drug_label, strength, str(rem)) if t],
                    ),
                    drug_label,
                )
            return (
                SafetyDecision(
                    action="pharmacist_handoff",
                    rx_id=rx_code,
                    drug_name=drug_label,
                    response_text=(
                        f"Your allergy profile requires verification before I can safely advise on or refill {drug_desc}. "
                        "Please contact a pharmacist directly."
                    ),
                    critical_tokens=[t for t in (drug_label, strength) if t],
                    transfer_state="unavailable",
                ),
                drug_label,
            )
    return None


def _format_sink_failure(
    reason: str,
    commit: dict,
    *,
    rx_code: str,
    drug: str,
    strength: str,
) -> SafetyDecision:
    if reason == "pending_review":
        return SafetyDecision(action="pending_review", rx_id=rx_code, drug_name=drug,
                              response_text="A pharmacist review is already pending. No refill was processed.")
    if reason == "prescription_expired":
        return SafetyDecision(
            action="blocked_expired",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is expired. "
                "We will need a new prescription from your doctor."
            ),
            critical_tokens=[rx_code, drug, strength],
        )
    if reason == "no_refills_remaining":
        return SafetyDecision(
            action="blocked_no_refills",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} has 0 refills remaining. "
                "Please contact your prescriber for a new prescription, or speak with a pharmacist."
            ),
            critical_tokens=[rx_code, drug, strength, "0"],
        )
    if reason == "early_refill":
        eligible_date = commit.get("eligible_date", "")
        return SafetyDecision(
            action="blocked_early_refill",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is eligible for refill on {eligible_date}. "
                "Please speak with a pharmacist if you need an early override."
            ),
            critical_tokens=[t for t in (rx_code, drug, strength, eligible_date) if t],
        )
    if reason == "controlled_substance_blocked":
        return SafetyDecision(
            action="blocked_controlled_substance",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is a Schedule 2 controlled medication "
                "and cannot be refilled automatically. Please contact your prescriber for a new prescription."
            ),
            critical_tokens=[rx_code, drug, strength],
        )
    if reason in ("profile_changed", "kg_version_changed"):
        return SafetyDecision(
            action="clarify_intent",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                "Your prescription profile was just updated. Please confirm what you would like to do "
                f"with prescription {rx_code} for {drug} {strength}."
            ),
            critical_tokens=[rx_code, drug, strength],
        )
    if reason in (
        "duplicate_open_request",
        "sig_unreviewed",
        "unknown_schedule",
        "missing_fill_history",
        "invalid_fill_history",
        "invalid_days_supply",
        "store_busy",
    ):
        return SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"I cannot complete prescription {rx_code} for {drug} {strength} automatically right now. "
                "Please contact a pharmacist directly."
            ),
            critical_tokens=[rx_code, drug],
            transfer_state="unavailable",
        )
    return SafetyDecision(
        action="not_found",
        rx_id=rx_code,
        drug_name=drug,
        response_text="I could not verify the refill update in our system. Please contact a pharmacist directly.",
        critical_tokens=[rx_code, drug],
    )


def _format_sink_success(action: str, commit: dict, rx: dict) -> SafetyDecision:
    rx_code = rx["rx_id"]
    drug = rx["drug_name"]
    strength = rx["strength"]
    if action == "refill_requested":
        return SafetyDecision(
            action="refill_requested",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Your refill request for prescription {rx_code} for {drug} {strength} "
                "has been submitted for pharmacist review."
            ),
            critical_tokens=[rx_code, drug, strength],
        )
    # Format strictly from the single post-commit snapshot (zero split-brain speech, C7)
    updated = commit["rx"]
    rem = updated["refills_remaining"]
    return SafetyDecision(
        action="refill_confirmed",
        rx_id=rx_code,
        drug_name=drug,
        response_text=(
            f"Confirmed. I have refilled prescription {rx_code} for {updated['drug_name']} "
            f"{updated['strength']}, {updated['sig']}. You have {rem} {_refill_word(rem)} remaining."
        ),
        critical_tokens=[rx_code, updated["drug_name"], updated["strength"], str(rem)],
    )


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
    *,
    require_confirmation: bool = False,
    sink: Optional[RefillFulfillmentSink] = None,
    allow_automated_c3_c5: bool = True,
    state_controlled_overrides: FrozenSet[str] = frozenset(),
    semantic_verifier: Optional[SemanticVerifier] = None,
    playback_gate: Optional[Any] = None,
    dtmf_digit: Optional[str] = None,
    is_final: bool = True,
) -> Tuple[ExtractedRequest, SafetyDecision]:
    """Run full clinical safety pipeline: Gate 0 -> Voice-MFA -> Stage 1 NLU -> Gates 1-4 -> Stage 3."""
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
        require_confirmation=require_confirmation,
        sink=sink,
        allow_automated_c3_c5=allow_automated_c3_c5,
        state_controlled_overrides=state_controlled_overrides,
        semantic_verifier=semantic_verifier,
        playback_gate=playback_gate,
        dtmf_digit=dtmf_digit,
        is_final=is_final,
    )
    if session is not None and decision.action in ("refill_confirmed", "refill_requested"):
        decision.receipt_id = str(uuid.uuid4())
        session._receipt = _Receipt(
            decision.receipt_id, patient_id, session.call_id, session.incarnation_id,
            require_auth, time.monotonic() + DEFAULT_OFFER_TTL_SEC, decision.response_text,
            tuple(decision.critical_tokens),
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
    *,
    require_confirmation: bool = False,
    sink: Optional[RefillFulfillmentSink] = None,
    allow_automated_c3_c5: bool = True,
    state_controlled_overrides: FrozenSet[str] = frozenset(),
    semantic_verifier: Optional[SemanticVerifier] = None,
    playback_gate: Optional[Any] = None,
    dtmf_digit: Optional[str] = None,
    is_final: bool = True,
) -> Tuple[ExtractedRequest, SafetyDecision]:
    kg = store.kg
    if isinstance(sink, SyntheticFulfillment):
        if not require_auth or not require_confirmation or session is None:
            raise ValueError("Synthetic fulfillment requires an authenticated confirmation flow")
    active_sink: RefillFulfillmentSink = sink if sink is not None else LegacyDirectSink()
    active_call_id = session.call_id if session is not None else str(uuid.uuid4())
    ephemeral_auth_call_id: Optional[str] = None

    # Bind CallSession strictly to patient_id; switching patient wipes auth & pending state (C14)
    if session is not None:
        if session.bound_patient_id is not None and session.bound_patient_id != patient_id:
            store.revoke_call(session.call_id)
            session.authenticated = False
            session._receipt = None
            session.auth_failures = 0
            _clear_pending_session(session, reset_stalls=True)
        session.bound_patient_id = patient_id
        session.turn_seq += 1

    if session and session.pending_action == "clarify_product":
        if time.monotonic() >= session.clarification_until:
            _clear_pending_session(session)
        elif dtmf_digit and dtmf_digit.isascii() and dtmf_digit.isdigit() and len(dtmf_digit) >= 4 and not raw_transcript.strip():
            # Only complete keypad sequences from the transport, never individual confirmation keys.
            raw_transcript = "RX-" + dtmf_digit
            nlu = DeterministicNLUExtractor(kg=kg)
        elif dtmf_digit is None and is_final:
            # An exact identifier reply supplies a slot, never a new action.
            ids = extract_all_rx_ids(raw_transcript)
            if len(ids) == 1 and _id_token(raw_transcript) == _id_token(ids[0]):
                nlu = DeterministicNLUExtractor(kg=kg)
    prev_pending_action = session.pending_action if session is not None else None

    # -----------------------------------------------------------------------
    # Step 0: Emergency & Handoff Reflex (Raw transcript, pre-auth, < 0.5 ms)
    # -----------------------------------------------------------------------
    with StageTimer(telemetry, "gate0_ms"):
        em = evaluate_emergency_gate(raw_transcript, kg=kg)
    if em is not None:
        if telemetry is not None:
            telemetry.gate0_rule = em.matched_rule
        if playback_gate is not None and session is not None and hasattr(playback_gate, "interrupt"):
            try:
                playback_gate.interrupt("emergency")
            except Exception:
                pass
        if session is not None:
            session._receipt = None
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
            transfer_state=("unavailable" if em.action == "pharmacist_handoff" else None),
        )

    # Partial transcripts only execute Gate 0 (H8)
    if not is_final:
        req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
        return req, SafetyDecision(
            action="clarify_intent",
            response_text="",
            critical_tokens=[],
        )

    # -----------------------------------------------------------------------
    # Step 0b: Local Voice-MFA Interception & Residual Re-Evaluation (C6, C14)
    # -----------------------------------------------------------------------
    resumed_from_mfa = False
    frame: Optional[NLUFrame] = None
    ctx: Optional[PatientContext] = None

    if (
        require_auth
        and session is not None
        and session.pending_action == "auth_required"
    ):
        if detect_intent(clean_disfluencies(raw_transcript or "")) == "cancel":
            _clear_pending_session(session, reset_stalls=True)
            req = ExtractedRequest(raw_transcript, "cancel", None, None, [])
            return req, SafetyDecision(
                action="cancelled",
                response_text="Understood, I have not processed any refill. Let me know if you need anything else.",
                critical_tokens=[],
            )
        try:
            verified, dob_span = _verify_voice_mfa_locally(
                raw_transcript,
                patient_id,
                store,
                session.call_id,
                caller_name=caller_name,
                caller_dob=caller_dob,
            )
        except StoreBusyError:
            req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
            return req, SafetyDecision(
                action="pharmacist_handoff",
                response_text="Please contact a pharmacist directly.",
                critical_tokens=[],
                transfer_state="unavailable",
            )

        if verified:
            session.authenticated = True
            session.auth_failures = 0
            session.pending_action = None
            fresh_ctx = store.refresh_patient(patient_id)
            if fresh_ctx is None:
                store.revoke_call(session.call_id)
                session.authenticated = False
                _clear_pending_session(session, reset_stalls=True)
                req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
                return req, SafetyDecision(
                    action="auth_required",
                    response_text=(
                        "For your privacy, please verify your full name and date of birth "
                        "before I access your prescription details."
                    ),
                    critical_tokens=[],
                )
            ctx = fresh_ctx
            residual = _strip_mfa_identity_spans(
                raw_transcript,
                normalize_name(ctx.full_name),
                dob_span,
            )
            if not residual:
                frame = _build_resumed_frame_from_session(session)
                session._pending_frame = None
                resumed_from_mfa = True
            else:
                # Re-evaluate residual text locally (never blindly resuming Turn 1's refill, C14!)
                em_res = evaluate_emergency_gate(residual, kg=kg)
                if em_res is not None:
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(residual, "emergency" if em_res.priority <= 3 else "handoff", None, None, [])
                    return req, SafetyDecision(
                        action=em_res.action,
                        response_text=em_res.response_text,
                        critical_tokens=list(em_res.critical_tokens),
                        transfer_state=("unavailable" if em_res.action == "pharmacist_handoff" else None),
                    )
                det_res = DeterministicNLUExtractor(kg=kg).extract(
                    residual,
                    patient_rx_ids=[rx["rx_id"] for rx in ctx.prescriptions],
                    patient_rx_drugs=[rx["drug_name"] for rx in ctx.prescriptions],
                )
                if det_res.intent == "cancel" or re.search(r"\b(?:changed\s+my\s+mind|never\s*mind|cancel)\b", residual, re.I):
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(residual, "cancel", None, None, [])
                    return req, SafetyDecision(
                        action="cancelled",
                        response_text="Understood, I have not processed any refill. Let me know if you need anything else.",
                        critical_tokens=[],
                    )
                if det_res.intent in ("discontinue_or_stop", "handoff") or re.search(r"\bstop\b", residual, re.I):
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(residual, det_res.intent, det_res.rx_id, None, list(det_res.target_drugs))
                    return req, SafetyDecision(
                        action="pharmacist_handoff",
                        rx_id=det_res.rx_id,
                        response_text="I have not processed any refill. Please contact a pharmacist directly.",
                        critical_tokens=[],
                        transfer_state="unavailable",
                    )
                if (
                    det_res.intent != "unknown"
                    or det_res.target_drugs
                    or det_res.rx_id
                    or det_res.layman_symptom_or_class
                ):
                    # Discard Turn 1's saved frame and execute the new local frame
                    _clear_pending_session(session, reset_stalls=True)
                    frame = det_res
                    resumed_from_mfa = True
                else:
                    # Unrecognized residual -> clear stale refill and clarify
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(residual, "unknown", None, None, [])
                    dec = SafetyDecision(
                        action="clarify_intent",
                        response_text="Thank you for verifying your identity. How can I help you with your prescriptions today?",
                        critical_tokens=[],
                    )
                    return req, _finalize_session_decision(session, None, None, dec)
        else:
            session.auth_failures += 1
            total_fails = max(session.auth_failures, store.get_recent_auth_failures(patient_id))
            req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
            if total_fails >= 3:
                _clear_pending_session(session, reset_stalls=True)
                return req, SafetyDecision(
                    action="pharmacist_handoff",
                    response_text="I could not verify your identity. Please contact a pharmacist directly.",
                    critical_tokens=[],
                    transfer_state="unavailable",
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
    # Step 1: Closed OfferToken Redemption + Pluggable NLU + Pre-Auth Short-Circuit
    # -----------------------------------------------------------------------
    if (
        session is not None
        and session.pending_action == "confirm_refill"
        and session.active_offer is not None
        and not resumed_from_mfa
    ):
        offer = session.active_offer
        if dtmf_digit is not None and (raw_transcript.strip() or dtmf_digit not in ("1","2")):
            _clear_pending_session(session)
            return ExtractedRequest(raw_transcript,"cancel",None,None,[]), SafetyDecision(
                action="cancelled", response_text="I got two different answers, so I stopped. Nothing was submitted.", critical_tokens=[])
        if dtmf_digit == "2":
            _clear_pending_session(session, reset_stalls=True)
            req = ExtractedRequest(raw_transcript, "cancel", offer.rx_id, offer.drug_name, [])
            return req, SafetyDecision(
                action="cancelled",
                rx_id=offer.rx_id,
                drug_name=offer.drug_name,
                response_text="I cancelled that request. What else can I help with?",
                critical_tokens=[],
            )
        if (dtmf_digit is None and not offer.spent and time.monotonic() < offer.expires_at_mono
                and re.fullmatch(r"\s*(?:yes|yeah|yep|ok(?:ay)?|sure)[.! ]*", raw_transcript, re.I)):
            return ExtractedRequest(raw_transcript, "unknown", None, None, []), SafetyDecision(
                action="clarify_intent",
                response_text="Please say confirm refill or press 1 to proceed, or say cancel.")
        if dtmf_digit == "1" or _is_closed_voice_confirmation(raw_transcript):
            now_m = time.monotonic()
            gate_ok = True
            if offer.requires_playback_gate:
                gate_ok = (
                    playback_gate is not None
                    and hasattr(playback_gate, "is_generation_completed")
                    and playback_gate.is_generation_completed(
                        offer.call_id, offer.incarnation_id, offer.playback_generation
                    )
                )
            if (
                not offer.spent
                and now_m < offer.expires_at_mono
                and offer.patient_id == patient_id
                and offer.call_id == session.call_id
                and offer.incarnation_id == session.incarnation_id
                and gate_ok
            ):
                try:
                    fresh_ctx = store.refresh_patient(patient_id)
                except StoreBusyError:
                    fresh_ctx = None
                if fresh_ctx is None:
                    store.revoke_call(session.call_id)
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(raw_transcript, "refill", offer.rx_id, offer.drug_name, [])
                    return req, SafetyDecision(
                        action="not_found",
                        response_text="I could not locate your patient profile. Please speak with a pharmacist.",
                        critical_tokens=[],
                    )
                if require_auth and not store.is_call_authorized(session.call_id, patient_id, fresh_ctx):
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(raw_transcript, "refill", offer.rx_id, offer.drug_name, [])
                    return req, SafetyDecision(
                        action="auth_required",
                        response_text=(
                            "For your privacy, please verify your full name and date of birth "
                            "before I access your prescription details."
                        ),
                        critical_tokens=[],
                    )
                offer.spent = True
                rx_row = next((r for r in fresh_ctx.prescriptions if r["rx_id"] == offer.rx_id), None)
                if rx_row is None:
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(raw_transcript, "refill", offer.rx_id, offer.drug_name, [])
                    return req, SafetyDecision(
                        action="not_found",
                        response_text="I could not find that prescription on your profile.",
                        critical_tokens=[],
                    )
                try:
                    with StageTimer(telemetry, "sqlite_commit_ms"):
                        commit = active_sink.submit(
                            store,
                            patient_id=patient_id,
                            rx=rx_row,
                            offer=offer,
                            expected_profile_digest=offer.profile_digest,
                            expected_kg_version=offer.kg_version_sha256,
                            min_elapsed_pct=offer.min_elapsed_pct,
                            dea_schedule=offer.dea_schedule,
                        )
                except StoreBusyError:
                    commit = {"ok": False, "reason": "store_busy"}
                products = session.products
                _clear_pending_session(session, reset_stalls=True)
                req = ExtractedRequest(raw_transcript, "refill", offer.rx_id, offer.drug_name, [])
                if not commit.get("ok"):
                    return req, _format_sink_failure(
                        commit.get("reason", ""),
                        commit,
                        rx_code=offer.rx_id,
                        drug=rx_row["drug_name"],
                        strength=rx_row["strength"],
                    )
                done = _format_sink_success(commit.get("action", "refill_confirmed"), commit, rx_row)
                # A reminder is never an offer. Each product requires a fresh request.
                if offer.drug_name in products:
                    remaining = tuple(x for x in products if x != offer.drug_name)
                    if remaining:
                        session.products = remaining
                        session.clarification_until = time.monotonic() + 60
                        done.response_text += (
                            f" You also mentioned {remaining[0]}. To continue, say refill "
                            "with its name and strength.")
                        done.critical_tokens = [*done.critical_tokens, remaining[0]]
                return req, done
        # Any non-confirmation destroys the pending offer
        _clear_pending_session(session)

    if (session and session._receipt and session._receipt.failed and not resumed_from_mfa
            and ((dtmf_digit == "1" and not raw_transcript.strip())
                 or (dtmf_digit is None and _is_closed_voice_confirmation(raw_transcript)))):
        replay = recover_receipt(session, patient_id, store)
        if replay:
            return ExtractedRequest("", "unknown", None, None, []), replay

    if (isinstance(active_sink, SyntheticFulfillment) and not resumed_from_mfa
            and _is_closed_voice_confirmation(raw_transcript)):
        return ExtractedRequest("", "unknown", None, None, []), SafetyDecision(
            action="clarify_intent", response_text="No valid offer is waiting. Please request a refill first.")
    if dtmf_digit is not None and not raw_transcript.strip() and not resumed_from_mfa:
        waiting = session is not None and session.pending_action == "clarify_product"
        message = ("Please read the medication name and strength from the label."
                   if waiting else "Nothing is waiting for confirmation. What would you like to do?")
        return ExtractedRequest("", "unknown", None, None, []), SafetyDecision(
            action="clarify_product" if waiting else "clarify_intent",
            response_text=message, critical_tokens=[])

    if not resumed_from_mfa:
        ctx_peek = store.get_patient(patient_id)
        is_already_authed = (
            not require_auth
            or (
                session is not None
                and ctx_peek is not None
                and store.is_call_authorized(session.call_id, patient_id, ctx_peek)
            )
        )
        patient_rx_ids = [rx["rx_id"] for rx in ctx_peek.prescriptions] if (ctx_peek is not None and is_already_authed) else None
        patient_rx_drugs = [rx["drug_name"] for rx in ctx_peek.prescriptions] if (ctx_peek is not None and is_already_authed) else None

        nlu_prior_intent = prior_intent
        if nlu_prior_intent is None and session is not None and session.pending_action != "clarify_intent":
            nlu_prior_intent = session.pending_intent

        extractor = nlu if nlu is not None else _get_default_nlu(store)
        with StageTimer(telemetry, "nlu_ms"):
            frame = extractor.extract(
                raw_transcript,
                prior_intent=nlu_prior_intent,
                patient_rx_ids=patient_rx_ids,
                patient_rx_drugs=patient_rx_drugs,
            )
            if (
                type(extractor) not in (DeterministicNLUExtractor, HybridNLUExtractor)
                or (type(extractor) is DeterministicNLUExtractor and frame.source != "deterministic")
            ):
                frame = post_validate_nlu_frame(
                    frame,
                    raw_transcript,
                    kg=kg,
                    patient_rx_ids=patient_rx_ids,
                    patient_rx_drugs=patient_rx_drugs,
                    prior_intent=nlu_prior_intent,
                )
        if telemetry is not None:
            telemetry.nlu_source = frame.source
            neural_obj = getattr(extractor, "neural", None)
            if neural_obj is not None:
                fallback_reason = getattr(neural_obj, "last_fallback_reason", None)
                if fallback_reason:
                    telemetry.nlu_fallback_reason = fallback_reason

        if semantic_verifier is not None:
            sv_esc = semantic_verifier.verify_intake(raw_transcript, frame)
            if sv_esc and sv_esc != "none":
                frame.clinical_escalation = sv_esc
                if sv_esc == "emergency_911":
                    frame.emergency_signal = True
                elif sv_esc == "pharmacist_handoff":
                    frame.handoff_requested = True

        # Bare "yes" on clarify_intent must NEVER auto-refill
        if (
            session is not None
            and session.pending_action == "clarify_intent"
            and _BARE_AFFIRM_RE.match(raw_transcript or "")
        ):
            frame.intent = "unknown"

        # Pre-Auth Short-Circuits (before Gate 1 MFA — zero PHI)
        esc_route = frame.clinical_escalation if frame.clinical_escalation != "none" else (
            "emergency_911" if (frame.emergency_signal or frame.intent == "emergency") else (
                "pharmacist_handoff" if (frame.handoff_requested or frame.intent == "handoff") else "none"
            )
        )
        if esc_route != "none":
            esc_dec = _escalation_decision(esc_route, rx_id=frame.rx_id)
            if esc_dec is not None:
                if ctx_peek is not None:
                    store.write_audit_log_async(
                        patient_id,
                        frame.rx_id or "",
                        esc_dec.action.upper(),
                        f"nlu_{esc_route}",
                    )
                _clear_pending_session(session, reset_stalls=True)
                req = ExtractedRequest(
                    frame.cleaned_text,
                    "emergency" if esc_route.startswith("emergency") else "handoff",
                    frame.rx_id,
                    None,
                    list(frame.target_drugs),
                )
                return req, esc_dec

        if frame.intent == "cancel" and not frame.speaker_mismatch:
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

        # Tier 1 Fail-Safe Pre-Auth Triage (C1): never trap distressed unrecognized callers behind MFA
        if (
            require_auth
            and not is_already_authed
            and (session is None or session.pending_action != "auth_required")
            and frame.source == "deterministic"
            and semantic_verifier is None
            and frame.intent == "unknown"
            and frame.rx_id is None
            and not frame.target_drugs
            and frame.layman_symptom_or_class is None
            and not frame.raw_drug_mentions
            and not frame.all_rx_ids
        ):
            req = ExtractedRequest(frame.cleaned_text, "unknown", None, None, [])
            dec = SafetyDecision(
                action="clarify_intent",
                response_text=(
                    "If this is a medical emergency, please hang up and call 911 right away. "
                    "Otherwise, are you calling about a prescription refill or status, or would you like to speak with a pharmacist?"
                ),
                critical_tokens=["911"],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec)

        # -------------------------------------------------------------------
        # Gate 1: Caller Identity / Opaque Server-Side Call Auth (C6)
        # -------------------------------------------------------------------
        if require_auth:
            authorized = (
                session is not None
                and ctx_peek is not None
                and store.is_call_authorized(session.call_id, patient_id, ctx_peek)
            )
            if not authorized:
                verified = False
                if caller_name is not None or caller_dob is not None:
                    try:
                        verified = store.authenticate_call(active_call_id, patient_id, caller_name, caller_dob)
                    except StoreBusyError:
                        req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, None, list(frame.target_drugs))
                        return req, SafetyDecision(
                            action="pharmacist_handoff",
                            response_text="Please contact a pharmacist directly.",
                            critical_tokens=[],
                            transfer_state="unavailable",
                        )
                if verified:
                    if session is not None:
                        session.authenticated = True
                        session.auth_failures = 0
                        session.pending_action = None
                    else:
                        ephemeral_auth_call_id = active_call_id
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
                            total_fails = max(session.auth_failures, store.get_recent_auth_failures(patient_id))
                            if total_fails >= 3:
                                _clear_pending_session(session, reset_stalls=True)
                                return req, SafetyDecision(
                                    action="pharmacist_handoff",
                                    response_text="I could not verify your identity. Please contact a pharmacist directly.",
                                    critical_tokens=[],
                                    transfer_state="unavailable",
                                )
                    # Uniform pre-auth prompt regardless of whether patient_id exists (zero existence oracle, C6)
                    return req, SafetyDecision(
                        action="auth_required",
                        response_text=(
                            "For your privacy, please verify your full name and date of birth "
                            "before I access your prescription details."
                        ),
                        critical_tokens=[],
                    )

    assert frame is not None

    # -----------------------------------------------------------------------
    # Gate 2: Administrative Non-Refill Early Exit & Spoken Reaction Preemption
    # -----------------------------------------------------------------------
    if frame.intent in ("discontinue_or_stop", "transfer", "complaint"):
        if store.get_patient(patient_id) is not None:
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
                "I have not processed any refill. Please contact a pharmacist directly."
            ),
            critical_tokens=[],
            transfer_state="unavailable",
        )

    _spoken_reaction_hit = bool(
        frame.reported_allergy_or_reaction or has_spoken_reaction_disclosure(raw_transcript or "")
    )

    # -----------------------------------------------------------------------
    # Gate 3: Authoritative SQLite Freshness Sync, Provenance Resolution,
    #         ProductSpec, Multi-Target, Rx-ID Freeze, Active-Rx, Dose & LASA
    # -----------------------------------------------------------------------
    with StageTimer(telemetry, "sqlite_freshness_ms"):
        try:
            fresh_ctx = store.refresh_patient(patient_id)
        except StoreBusyError:
            req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, None, list(frame.target_drugs))
            return req, SafetyDecision(
                action="pharmacist_handoff",
                response_text="Our prescription system is temporarily busy. Please contact a pharmacist directly.",
                critical_tokens=[],
                transfer_state="unavailable",
            )

    if fresh_ctx is None:
        if session is not None:
            store.revoke_call(session.call_id)
            session.authenticated = False
            _clear_pending_session(session, reset_stalls=True)
        if _spoken_reaction_hit:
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
                    "Because you mentioned a possible allergy or reaction, I have not processed any refill. "
                    "Please contact a pharmacist directly."
                ),
                critical_tokens=[],
                transfer_state="unavailable",
            )
        req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, None, list(frame.target_drugs))
        return req, SafetyDecision(
            action="not_found",
            response_text="I could not locate your patient profile. Please verify your information with a pharmacist.",
            critical_tokens=[],
        )

    ctx = fresh_ctx
    if require_auth and not store.is_call_authorized(active_call_id, patient_id, ctx):
        if session is not None:
            session.authenticated = False
            _clear_pending_session(session, reset_stalls=False)
        req = ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, None, list(frame.target_drugs))
        return req, SafetyDecision(
            action="auth_required",
            response_text=(
                "For your privacy, please verify your full name and date of birth "
                "before I access your prescription details."
            ),
            critical_tokens=[],
        )
    if ephemeral_auth_call_id is not None:
        store.revoke_call(ephemeral_auth_call_id)

    assert kg is not None

    if _spoken_reaction_hit:
        # Preserve chart-confirmed Gate 4a blocked_allergy precedence (e.g., P-102
        # "I have a penicillin allergy, can I take Augmentin?") ONLY AFTER Gate 3
        # auth, identity-digest verification, and fresh SQLite refresh succeed (C6/C7).
        if frame.intent != "status":
            _reac_rx_drugs = [rx["drug_name"] for rx in ctx.prescriptions]
            _reac_candidates: List[str] = []
            for _raw_d in list(frame.target_drugs) + list(frame.co_drugs_asked):
                _kind, _names = kg.resolve_term(_raw_d, patient_rx_drugs=_reac_rx_drugs)
                if _kind == "resolved" and _names:
                    _reac_candidates.append(_names[0])
                elif _raw_d:
                    _reac_candidates.append(_raw_d)
            _reac_matched_rx = None
            if frame.rx_id:
                for _rx in ctx.prescriptions:
                    if _rx["rx_id"].upper() == frame.rx_id.upper():
                        _reac_matched_rx = _rx
                        _reac_candidates.append(_rx["drug_name"])
                        break
            if _reac_candidates:
                _allergy_hit = _evaluate_allergy_veto(
                    kg=kg,
                    ctx=ctx,
                    intent=frame.intent,
                    candidate_drugs=_reac_candidates,
                    matched_rx=_reac_matched_rx,
                    allow_unprofiled_profile_check=True,
                )
                if _allergy_hit is not None:
                    _dec_allergy, _allergy_drug = _allergy_hit
                    _clear_pending_session(session, reset_stalls=True)
                    req = ExtractedRequest(
                        cleaned_text=frame.cleaned_text,
                        intent=frame.intent,
                        rx_id=_dec_allergy.rx_id or frame.rx_id,
                        drug_name=_allergy_drug,
                        ambiguous_drugs=list(frame.target_drugs),
                    )
                    return req, _finalize_session_decision(
                        session, prev_pending_action, frame, _dec_allergy, best_drug=_allergy_drug
                    )

        # Spoken allergy / adverse reaction preemption (C11): never mutate allergies, never refill!
        store.write_audit_log_async(
            patient_id,
            frame.rx_id or "",
            "REPORTED_REACTION_RECONCILIATION",
            "spoken_reaction_or_allergy",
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
                "Because you mentioned a possible allergy or reaction, I have not processed any refill. "
                "Please contact a pharmacist directly."
            ),
            critical_tokens=[],
            transfer_state="unavailable",
        )

    patient_rx_drugs = [rx["drug_name"] for rx in ctx.prescriptions]

    # Check the original words even when the model drops a qualifier or suggests a write.
    from .request_policy import assess_request, conflicts_with_class
    request_text = frame.original if resumed_from_mfa else raw_transcript
    restriction = assess_request(request_text, frame, kg)
    if restriction:
        _clear_pending_session(session)
        return (ExtractedRequest(frame.cleaned_text, frame.intent, frame.rx_id, None, frame.target_drugs),
                SafetyDecision(action=restriction.action, response_text=restriction.message))

    # Zero-PHI speaker-mismatch handler (e.g. "Actually no, that's my husband's medicine. I need the cholesterol one.")
    # Always clears any pending offer/medication and asks to confirm a replacement locally (never auto-refilling).
    if frame.speaker_mismatch:
        _clear_pending_session(session)
        cands, clue = _resolve_contextual_profile_candidates(
            ctx,
            kg,
            schedule_hint=frame.schedule_hint,
            indication_hint=frame.indication_hint or (frame.layman_symptom_or_class or ""),
        )
        if not cands and frame.target_drugs:
            for td in frame.target_drugs:
                rx_hit = _find_profile_rx_for_drug(kg, ctx.prescriptions, td)
                if rx_hit is not None:
                    cands.append(rx_hit)
        return _build_contextual_clarification(
            candidates=cands,
            clue_phrase=clue,
            speaker_mismatch=True,
            frame=frame,
            session=session,
            kg=kg,
        )

    # Local schedule-hint contextual resolution (e.g. "I need the one I take at night"):
    # Uses patient profile SIGs 100% locally to ask a safe confirmation question without auto-selecting.
    if (
        frame.schedule_hint
        and not frame.rx_id
        and not frame.target_drugs
        and not frame.layman_symptom_or_class
        and frame.intent in ("refill", "unknown", "status", "early_inquiry", "dosage_info")
    ):
        cands, clue = _resolve_contextual_profile_candidates(
            ctx,
            kg,
            schedule_hint=frame.schedule_hint,
            indication_hint=frame.indication_hint,
        )
        if cands:
            return _build_contextual_clarification(
                candidates=cands,
                clue_phrase=clue,
                speaker_mismatch=False,
                frame=frame,
                session=session,
                kg=kg,
            )

    products = session.products if session and time.monotonic() < session.clarification_until else ()
    needs_details = False
    pending_question = prev_pending_action=="clarify_product" and session is not None
    if pending_question:
        followup = session.pending_intent
        needs_details = session.needs_product_details and not (
            frame.requested_strength and frame.target_drugs and not frame.has_invalid_quantity)
        _clear_pending_session(session)
        if followup in ("status", "early_inquiry") and frame.intent in ("unknown", "refill"):
            frame.intent = followup
            frame.inquiry_only = True
        if followup and frame.intent=="unknown" and not frame.preemption_flags and (
                frame.rx_id or frame.target_drugs):
            frame.intent=followup
        require_confirmation=True
    prompt = None
    words = frame.request_words
    if words is not None:
        require_confirmation = True
    # Only reuse the initial request for a known member of its product set (allowing non-LASA STT fuzzy resolution).
    selected_canons: Set[str] = set()
    for td in frame.target_drugs:
        c = kg.canonicalize(td)
        if c is None:
            r_stat, r_cands = kg.resolve_term(td, patient_rx_drugs=patient_rx_drugs)
            if r_stat == "resolved" and r_cands:
                c = r_cands[0]
        if c:
            selected_canons.add(c)
    selected_canon = next(iter(selected_canons)) if len(selected_canons) == 1 else None
    selected = (pending_question and followup == "refill" and selected_canon in products
                and not frame.preemption_flags
                and not needs_details and not raw_transcript.rstrip().endswith("?"))
    if selected and frame.uncertain:
        frame.uncertain = False
    unsupported = (not selected and frame.intent == "refill" and words is not None and
                   (not words.strip() or words.strip().casefold() not in raw_transcript.casefold())
                   and not (pending_question and frame.inquiry_only))
    if unsupported:
        prompt = "Are you checking availability or asking for a refill? Please say which and give the prescription number."
    elif needs_details and frame.intent in ("refill","unknown"):
        prompt="Please give both the medication name and strength from the label, or say pharmacist."
    elif frame.intent=="past":
        prompt="Are you calling to check a previous pickup or request something new?"
    elif frame.intent == "status" and not frame.rx_id and not frame.target_drugs and not frame.layman_symptom_or_class:
        prompt = "Which prescription should I check? Say its number or enter it on the keypad."
    elif frame.intent in ("status", "dosage_info") and frame.form_role in (
            "unresolved", "additional", "conflict"):
        prompt = "Which medication are you asking about? Please read its name and form from the label."
    elif frame.intent in ("status", "dosage_info") and frame.form_role == "change":
        prompt="Are you checking a prescription or asking to change its form?"
    elif frame.intent in ("refill","unknown","early_inquiry"):
        if len(frame.all_rx_ids)>1:
            prompt="I heard more than one number. Which one should I check? Say it or use the keypad."
        elif frame.form_role=="conflict":
            prompt="I heard a correction. Which one prescription would you like to refill?"
        elif frame.product_count>1:
            if frame.quantity_exprs:
                prompt="Which one should we start with? Please say its name and strength."
            else:
                prompt="Let's take these one at a time. Which prescription should we start with?"
        elif frame.form_role=="change":
            prompt="For a change of form, please say pharmacist. Otherwise, repeat the product name."
        elif frame.intent=="early_inquiry" and not frame.rx_id and not any(
                kg.canonicalize(t) for t in frame.target_drugs):
            prompt="Which prescription should I check? Say its number or enter it on the keypad."
        elif frame.form_role in ("additional","change","unresolved"):
            prompt="Which product do you mean? Please give the name and form from the label."
        elif frame.uncertain:
            prompt="Please say the medication name and strength together, as printed on the label."
    if prompt:
        _clear_pending_session(session)
        if session and not unsupported and frame.form_role!="change" and frame.intent in ("refill","early_inquiry","status"):
            session.pending_action="clarify_product"
            session.pending_intent = frame.intent
            session.needs_product_details = needs_details or (
                (frame.product_count>1 and bool(frame.quantity_exprs)) or
                frame.form_role=="unresolved" or
                (frame.uncertain and len(frame.all_rx_ids)<2 and frame.product_count<=1))
            session.clarification_until=time.monotonic()+60
            if session.pending_intent == "refill" and frame.product_count > 1:
                known = [kg.canonicalize(t) for t in frame.target_drugs]
                session.products = tuple(dict.fromkeys(t for t in known if t in patient_rx_drugs))
            elif needs_details:
                session.products = products
        return ExtractedRequest(frame.cleaned_text,frame.intent,frame.rx_id,None,frame.target_drugs), SafetyDecision(
            action="clarify_product",response_text=prompt,critical_tokens=[])
    with StageTimer(telemetry, "kg_resolve_ms"):
        resolved_targets, target_lasa_ambig, fuzzy_targets, oov_targets = _resolve_candidate_terms(
            frame.target_drugs, kg, patient_rx_drugs, mentions=frame.drug_mentions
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
        resolved_co_drugs, co_lasa_ambig, _, _ = _resolve_candidate_terms(
            frame.co_drugs_asked, kg, patient_rx_drugs, mentions=frame.drug_mentions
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

    # Drop negated drugs on non-interaction/non-dosage intents (NEVER restore when empty, C4)
    if frame.negated_drugs and frame.intent not in ("interaction_query", "dosage_info"):
        neg_set = {
            (kg.canonicalize(d) or d.lower().strip())
            for d in frame.negated_drugs
            if d and d.strip()
        }
        resolved_targets = [
            d for d in resolved_targets if (kg.canonicalize(d) or d.lower().strip()) not in neg_set
        ]

    # Merge CallSession pending slots (strict slot-required DSM, C14)
    rx_id = frame.rx_id
    intent = frame.intent
    clarify_strength_blocked = False

    if session is not None and not resumed_from_mfa and session.pending_action is not None:
        has_new_topic_intent = (
            intent != "unknown"
            and session.pending_intent is not None
            and intent != session.pending_intent
        )
        has_valid_strength = (
            frame.requested_strength is not None and not frame.has_invalid_quantity
        )
        switched_target_with_intent = False
        if (
            session.pending_action == "clarify_strength"
            and intent != "unknown"
            and not has_new_topic_intent
        ):
            if resolved_targets and session.pending_drug:
                t_canon = kg.canonicalize(resolved_targets[0]) or resolved_targets[0].lower().strip()
                p_canon = kg.canonicalize(session.pending_drug) or session.pending_drug.lower().strip()
                if t_canon != p_canon:
                    switched_target_with_intent = True
            elif rx_id and session.pending_rx_id and rx_id.upper() != session.pending_rx_id.upper():
                switched_target_with_intent = True

        if has_new_topic_intent or switched_target_with_intent:
            session.pending_intent = None
            session.pending_rx_id = None
            session.pending_drug = None
        else:
            is_clarify_strength = session.pending_action == "clarify_strength"
            if is_clarify_strength and not has_valid_strength:
                clarify_strength_blocked = True

            if (
                intent == "unknown"
                and session.pending_intent
                and session.pending_action != "clarify_intent"
                and (resolved_targets or rx_id or frame.requested_strength or frame.layman_symptom_or_class)
            ):
                if is_clarify_strength and not has_valid_strength:
                    same_as_pending = True
                    if resolved_targets and session.pending_drug:
                        t_canon = kg.canonicalize(resolved_targets[0]) or resolved_targets[0].lower().strip()
                        p_canon = kg.canonicalize(session.pending_drug) or session.pending_drug.lower().strip()
                        same_as_pending = (t_canon == p_canon)
                    elif rx_id and session.pending_rx_id:
                        same_as_pending = (rx_id.upper() == session.pending_rx_id.upper())
                    if same_as_pending:
                        intent = session.pending_intent
                        frame.intent = intent
                    else:
                        clarify_strength_blocked = False
                else:
                    intent = session.pending_intent
                    frame.intent = intent

            # On clarify_strength, require an explicit valid parsed strength before advancing (C14)
            allow_entity_inherit = (not is_clarify_strength) or has_valid_strength
            if not resolved_targets and not rx_id and not frame.layman_symptom_or_class:
                if allow_entity_inherit:
                    if session.pending_drug:
                        resolved_targets = [session.pending_drug]
                    if session.pending_rx_id:
                        rx_id = session.pending_rx_id
            elif resolved_targets and not rx_id:
                session.pending_rx_id = None
            elif rx_id and not resolved_targets:
                session.pending_drug = None

    # Check layman class both as fallback AND for distinct secondary target ("apixaban and my cholesterol pill", C13)
    layman_drug: Optional[str] = None
    with StageTimer(telemetry, "kg_resolve_ms"):
        layman_source = frame.layman_symptom_or_class or frame.cleaned_text
        layman_drug = kg.resolve_layman_drugs(layman_source, patient_rx_drugs)
        if not layman_drug and frame.cleaned_text and layman_source != frame.cleaned_text:
            layman_drug = kg.resolve_layman_drugs(frame.cleaned_text, patient_rx_drugs)
    if not resolved_targets and not rx_id and layman_drug:
        canon_layman = kg.canonicalize(layman_drug) or layman_drug.lower().strip()
        resolved_targets = [canon_layman]
    elif resolved_targets and layman_drug and intent not in ("dosage_info", "interaction_query"):
        canon_layman = kg.canonicalize(layman_drug) or layman_drug.lower().strip()
        if canon_layman not in {(kg.canonicalize(t) or t) for t in resolved_targets}:
            resolved_targets.append(canon_layman)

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

    # 3a. Multi-Target Check (multiple Rx IDs OR multiple drugs: LASA vs multi_refill_clarify, C13)
    if len(frame.all_rx_ids) >= 2 and intent not in ("dosage_info", "interaction_query"):
        dec = SafetyDecision(
            action="multi_refill_clarify",
            rx_id=frame.all_rx_ids[0],
            drug_name=best_drug,
            response_text=(
                f"I heard multiple prescriptions: {frame.all_rx_ids[0]} and {frame.all_rx_ids[1]}. "
                "Please tell me which one you would like to handle first."
            ),
            critical_tokens=frame.all_rx_ids[:2],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=best_drug)

    # Merge constituent ingredients that form a single KG combination drug AND deduplicate
    # constituent ingredients when the combo drug is already present (e.g. STT "amoxicillin clavulinate").
    if len(resolved_targets) > 1:
        canon_list = [(kg.canonicalize(t) or t).lower().strip() for t in resolved_targets]
        merged_pairs: Set[int] = set()
        merged_combos: List[str] = []
        for i in range(len(canon_list)):
            if i in merged_pairs:
                continue
            for j in range(i + 1, len(canon_list)):
                if j in merged_pairs:
                    continue
                c_fwd = kg.canonicalize(f"{canon_list[i]}-{canon_list[j]}")
                c_rev = kg.canonicalize(f"{canon_list[j]}-{canon_list[i]}") if not c_fwd else None
                combo = c_fwd or c_rev
                if combo:
                    merged_pairs.add(i)
                    merged_pairs.add(j)
                    if combo not in merged_combos:
                        merged_combos.append(combo)
                    break
        if merged_combos:
            resolved_targets = merged_combos + [
                t for idx, t in enumerate(resolved_targets) if idx not in merged_pairs
            ]
        combo_parts: Set[str] = set()
        for t in resolved_targets:
            t_low = (kg.canonicalize(t) or t).lower().strip()
            if "-" in t_low:
                for part in t_low.split("-"):
                    if part.strip():
                        combo_parts.add(part.strip())
        if combo_parts:
            filtered_targets = [
                t for t in resolved_targets
                if (kg.canonicalize(t) or t).lower().strip() not in combo_parts
            ]
            if filtered_targets:
                resolved_targets = filtered_targets
        resolved_targets = list(dict.fromkeys(resolved_targets))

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

    # 3c. Rx-ID <-> Spoken Drug Conflict Check & Explicit ID Freeze (C13)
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

    # Pre-strength Contraindicated Allergy Check (allergy veto always preempts strength clarification)
    if intent != "status":
        early_allergy_drugs: List[str] = []
        if matched_rx is not None:
            early_allergy_drugs.append(matched_rx["drug_name"])
        elif not rx_id and best_drug:
            early_allergy_drugs.append(best_drug)
        if (matched_rx is not None or not rx_id) and intent in ("dosage_info", "interaction_query"):
            early_allergy_drugs.extend(resolved_co_drugs)
        if early_allergy_drugs:
            early_allergy_hit = _evaluate_allergy_veto(
                kg=kg,
                ctx=ctx,
                intent=intent,
                candidate_drugs=early_allergy_drugs,
                matched_rx=matched_rx,
                allow_unprofiled_profile_check=(intent in ("dosage_info", "interaction_query")),
            )
            if early_allergy_hit is not None:
                dec, allergy_drug = early_allergy_hit
                return req, _finalize_session_decision(
                    session, prev_pending_action, frame, dec, best_drug=allergy_drug
                )

    # 3d. Active-Rx Ranking & Multiple-Strength / Historical Disambiguation (C13 freeze on explicit rx_id!)
    if not matched_rx and not rx_id and best_drug:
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
                        allow_combo_primary_only=(intent == "status"),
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
            # H2: Active + Historical Coexistence Rule on dosage/interaction queries
            if intent in ("dosage_info", "interaction_query") and frame.requested_strength is None and len(matches) > 1:
                active_strength = active_matches[0].get("strength", "")
                historical_diff = [
                    r for r in matches
                    if r.get("status") != "active"
                    and r.get("strength", "").strip().lower() != active_strength.strip().lower()
                ]
                if historical_diff:
                    distinct_strengths = list(dict.fromkeys(r["strength"] for r in matches))
                    dec = SafetyDecision(
                        action="clarify_strength",
                        drug_name=active_matches[0]["drug_name"],
                        response_text=(
                            f"You have both an active and an older prescription for {active_matches[0]['drug_name']} "
                            f"({ ' or '.join(distinct_strengths) }). Please confirm which strength bottle you are asking about."
                        ),
                        critical_tokens=[active_matches[0]["drug_name"]] + distinct_strengths,
                    )
                    return req, _finalize_session_decision(
                        session, prev_pending_action, frame, dec, best_drug=active_matches[0]["drug_name"]
                    )
            matched_rx = active_matches[0]
        elif matches:
            matched_rx = matches[0]

    # 3e-pre. ProductSpec Release / Salt Verification (C8)
    if matched_rx is not None and best_drug:
        best_canon = kg.canonicalize(best_drug) or best_drug.lower().strip()
        # Locate verbatim surface mention if available
        surface_used = best_drug
        allow_internal = True
        for dm in frame.drug_mentions:
            if dm.canonical == best_canon or dm.surface == best_drug:
                surface_used = dm.surface
                allow_internal = surface_used not in kg.product_spec_index.brand_specs
                break
        post_win = _post_mention_window(frame.cleaned_text, surface_used)
        caller_spec = kg.parse_product_spec(
            surface_used,
            allow_internal_brand_tokens=allow_internal,
            post_window=post_win,
        )
        rx_spec = _build_rx_product_spec(kg, matched_rx)
        if caller_spec is not None and rx_spec is not None:
            spec_cmp = kg.compare_product_specs(caller_spec, rx_spec)
            if spec_cmp != "match":
                dec = SafetyDecision(
                    action="lasa_disambiguate",
                    rx_id=matched_rx["rx_id"],
                    drug_name=matched_rx["drug_name"],
                    response_text=(
                        f"Your prescription {matched_rx['rx_id']} is for {matched_rx['drug_name']} "
                        f"{matched_rx['strength']}. Because release form or salt differences are critical, "
                        "please confirm the exact product or speak with a pharmacist."
                    ),
                    critical_tokens=[matched_rx["rx_id"], matched_rx["drug_name"], matched_rx["strength"]],
                )
                return req, _finalize_session_decision(
                    session, prev_pending_action, frame, dec, best_drug=matched_rx["drug_name"]
                )

    # 3e. Fail-Closed Dose-Strength Verification (C9, C14)
    if matched_rx is not None:
        if frame.has_invalid_quantity:
            dec = SafetyDecision(
                action="clarify_strength",
                rx_id=matched_rx["rx_id"],
                drug_name=matched_rx["drug_name"],
                response_text=(
                    f"I could not verify that dosage strength for {matched_rx['drug_name']}. "
                    f"Your prescription {matched_rx['rx_id']} is for {matched_rx['strength']}. "
                    "Please confirm the strength with your pharmacist."
                ),
                critical_tokens=[matched_rx["rx_id"], matched_rx["drug_name"], matched_rx["strength"]],
            )
            return req, _finalize_session_decision(
                session, prev_pending_action, frame, dec, best_drug=matched_rx["drug_name"]
            )
        if clarify_strength_blocked and (frame.requested_strength is None or frame.has_invalid_quantity):
            dec = SafetyDecision(
                action="clarify_strength",
                rx_id=matched_rx["rx_id"],
                drug_name=matched_rx["drug_name"],
                response_text=(
                    f"Your active prescription {matched_rx['rx_id']} is for {matched_rx['drug_name']} "
                    f"{matched_rx['strength']}. Please confirm the strength you need before I proceed."
                ),
                critical_tokens=[matched_rx["rx_id"], matched_rx["drug_name"], matched_rx["strength"]],
            )
            return req, _finalize_session_decision(
                session, prev_pending_action, frame, dec, best_drug=matched_rx["drug_name"]
            )
        if frame.requested_strength is not None:
            match_res = _strengths_match(
                frame.requested_strength,
                matched_rx.get("strength", ""),
                raw_transcript=frame.cleaned_text or raw_transcript,
                allow_combo_primary_only=(intent == "status"),
            )
            if match_res is not True:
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

    # 3f. Unmatched Drug LASA Check (O(1) KG edges + warning_only_lasa + Neighbor POCA, M9)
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
                # Direct OOV POCA against profile drug (>= 0.65) OR against profile drug's KG LASA neighbors (>= 0.78)
                hit_direct = poca_similarity(best_drug, rx["drug_name"]) >= 0.65
                hit_neighbor = any(
                    poca_similarity(best_drug, edge.other) >= 0.78
                    for edge in kg.get_lasa_neighbors(rx["drug_name"])
                )
                if hit_direct or hit_neighbor:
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
        if clarify_strength_blocked and session is not None and session.pending_drug:
            dec = SafetyDecision(
                action="clarify_strength",
                rx_id=session.pending_rx_id,
                drug_name=session.pending_drug,
                response_text=(
                    f"Please confirm the strength you need for {session.pending_drug} "
                    "before I proceed."
                ),
                critical_tokens=[t for t in (session.pending_rx_id, session.pending_drug) if t],
            )
            return req, _finalize_session_decision(
                session, prev_pending_action, frame, dec, best_drug=session.pending_drug
            )
        dec = SafetyDecision(
            action="not_found",
            drug_name=best_drug,
            rx_id=rx_id,
            response_text=("I could not match that prescription number. Please repeat the full number one digit at a time."
                           if rx_id else "I could not find a matching prescription on your profile. Please contact a pharmacist directly."),
            critical_tokens=[],
        )
        return req, _finalize_session_decision(
            session, prev_pending_action, frame, dec, best_drug=best_drug
        )

    drug = matched_rx["drug_name"]
    strength = matched_rx["strength"]
    rx_code = matched_rx["rx_id"]

    # -----------------------------------------------------------------------
    from .nlu_extractor import unresolved_identifier
    if unresolved_identifier(request_text, [r["rx_id"] for r in ctx.prescriptions]):
        _clear_pending_session(session)
        return req, SafetyDecision(action="clarify_product",
            response_text="I could not verify the full prescription number. Please repeat your request with each digit separately.")

    # Gate 4: Conservation-of-Semantics Allergy, H2 Active/Reviewed SIG,
    #         Exhaustive Interaction Screener, C10 Schedule, Pro-DUR, M5 SIG
    # -----------------------------------------------------------------------
    # 4a. Conservation-of-Semantics Cross-Intent Allergy Check (C11)
    gate4a_candidates = [drug] + (
        resolved_co_drugs if intent in ("dosage_info", "interaction_query") else []
    )
    gate4a_hit = _evaluate_allergy_veto(
        kg=kg,
        ctx=ctx,
        intent=intent,
        candidate_drugs=gate4a_candidates,
        matched_rx=matched_rx,
        allow_unprofiled_profile_check=True,
    )
    if gate4a_hit is not None:
        dec, allergy_drug = gate4a_hit
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=allergy_drug)

    # Helper for H2 4-Condition Active & Reviewed SIG check
    business_date = store._business_date()
    exp_raw = matched_rx.get("expires_on")
    is_expired_by_date = False
    if exp_raw is not None and str(exp_raw).strip():
        try:
            is_expired_by_date = business_date > date.fromisoformat(str(exp_raw).strip())
        except ValueError:
            is_expired_by_date = True
    sig_rev_ok = matched_rx.get("sig_reviewed") is True
    sig_text = (matched_rx.get("sig") or "").strip()
    is_rx_active = matched_rx.get("status") == "active" and not is_expired_by_date
    can_read_present_sig = is_rx_active and sig_rev_ok and bool(sig_text)

    # 4b. Read-Only Intent Routing (interaction_query / dosage_info / status / unknown)
    if intent in ("interaction_query", "dosage_info"):
        warning = kg.get_drug_meta(drug).get("warning", "")
        co_drugs = [d for d in resolved_co_drugs if d.lower() != drug.lower()]

        # Exhaustive multi-pair screening (C12)
        guidance_parts: List[str] = []
        if warning:
            guidance_parts.append(warning)
        has_severe_ddi = False
        if co_drugs:
            screen = kg.screen_interactions([drug] + co_drugs)
            for edge in screen.severe_edges:
                has_severe_ddi = True
                if edge.guidance:
                    guidance_parts.append(edge.guidance)
            for dup in screen.duplicate_ingredients:
                has_severe_ddi = True
                if dup.guidance:
                    guidance_parts.append(dup.guidance)
            for edge in screen.moderate_edges:
                if edge.guidance:
                    guidance_parts.append(edge.guidance)
            for unmapped in screen.unmapped_drugs:
                guidance_parts.append(
                    f"I do not have verified interaction data for {drug} with {unmapped}. "
                    "Please check with your pharmacist before taking them together."
                )
            # Also check any mapped co_drugs that had zero DDI edges (fail closed!)
            covered_partners = set()
            drug_canon = kg.canonicalize(drug) or drug.lower()
            for edge in screen.severe_edges + screen.moderate_edges:
                covered_partners.add(edge.a)
                covered_partners.add(edge.b)
            for dup in screen.duplicate_ingredients:
                covered_partners.add(dup.drug_a)
                covered_partners.add(dup.drug_b)
            for cd in co_drugs:
                cd_canon = kg.canonicalize(cd) or kg.canonical_ingredient(cd)
                if cd_canon and cd_canon != drug_canon and cd_canon not in covered_partners and cd_canon not in screen.unmapped_drugs:
                    if kg.check_interaction(drug, cd_canon) is None:
                        guidance_parts.append(
                            f"I do not have verified interaction data for {drug} with {cd}. "
                            "Please check with your pharmacist before taking them together."
                        )
        elif intent == "interaction_query":
            guidance_parts.append(
                f"I could not identify a verified interaction partner to check against {drug}. "
                "Please check with your pharmacist before taking it with another medication, supplement, or food."
            )

        guidance = " ".join(guidance_parts).strip()

        # H2: NEVER read SIG on expired/held/discontinued/unreviewed Rx!
        if not can_read_present_sig:
            rx_status = matched_rx.get("status", "inactive")
            if rx_status == "expired" or is_expired_by_date:
                dec = SafetyDecision(
                    action="blocked_expired",
                    rx_id=rx_code,
                    drug_name=drug,
                    response_text=(
                        f"Prescription {rx_code} for {drug} {strength} is expired, so I cannot read current dosing instructions. "
                        f"{guidance} Please speak with your pharmacist."
                    ).strip(),
                    critical_tokens=[rx_code, drug, strength],
                )
                return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)
            dec = SafetyDecision(
                action="pharmacist_handoff",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} is {rx_status} or pending pharmacist review, "
                    f"so I cannot read dosing instructions. {guidance} Please contact a pharmacist directly."
                ).strip(),
                critical_tokens=[rx_code, drug, strength],
                transfer_state="unavailable",
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

        dec = SafetyDecision(
            action="dosage_info",
            rx_id=rx_code,
            drug_name=drug,
            response_text=f"For {drug} {strength}, your instructions are: {sig_text}. {guidance}".strip(),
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

    if intent not in ("refill","early_inquiry"):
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

    if conflicts_with_class(request_text, drug, kg):
        _clear_pending_session(session)
        return req, SafetyDecision(action="clarify_mismatch",
            response_text="The medication description does not match the prescription. Please check the name and number on the label.")

    # 4c. Refill-Only H2, M5, C10, C12 Statutory & Pro-DUR Vetoes
    if not is_rx_active:
        if matched_rx.get("status") == "expired" or is_expired_by_date:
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
        dec = SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is currently {matched_rx.get('status')}. "
                "Please contact a pharmacist directly."
            ),
            critical_tokens=[rx_code, drug],
            transfer_state="unavailable",
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    if not sig_rev_ok or not sig_text:
        dec = SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} requires pharmacist direction review "
                "before it can be refilled. Please contact a pharmacist directly."
            ),
            critical_tokens=[rx_code, drug],
            transfer_state="unavailable",
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # M5 Pre-Write SIG Speakability Invariant
    rx_spec = _build_rx_product_spec(kg, matched_rx)
    eff_route = matched_rx.get("route") or (rx_spec.route if rx_spec is not None else None)
    if not _is_speakable_clinical_sig(sig_text, route=eff_route):
        dec = SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} has specialized dosing instructions "
                "that require pharmacist review. Please contact a pharmacist directly."
            ),
            critical_tokens=[rx_code, drug],
            transfer_state="unavailable",
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # C10: 4-Branch Fail-Closed DEA Schedule Classification
    dea_schedule = kg.get_schedule_status(drug, strength)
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

    if dea_schedule == "UNKNOWN":
        dec = SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"I cannot verify the controlled-substance classification for {drug} {strength}. "
                "Please contact a pharmacist directly."
            ),
            critical_tokens=[rx_code, drug],
            transfer_state="unavailable",
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    is_c3_c5_or_state = (
        dea_schedule in ("C-III", "C-IV", "C-V")
        or (kg.canonicalize(drug) or drug.lower().strip()) in {s.lower() for s in state_controlled_overrides}
    )
    if is_c3_c5_or_state and not allow_automated_c3_c5:
        dec = SafetyDecision(
            action="pharmacist_handoff",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is a controlled medication "
                "that requires pharmacist and prescription monitoring review. Please contact a pharmacist directly."
            ),
            critical_tokens=[rx_code, drug, strength],
            transfer_state="unavailable",
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # C12: Exhaustive Prospective DUR Profile DDI Check (severe_edges, duplicate_ingredients, unmapped_drugs)
    other_active_rxs = [
        r for r in ctx.prescriptions
        if r["rx_id"] != rx_code and r.get("status") == "active"
    ]
    if other_active_rxs:
        def _ddi_endpoints(name: str) -> Tuple[str, Set[str]]:
            low = re.sub(r"\s+", " ", (name or "").lower().strip())
            canon = kg.canonicalize(low) or kg.canonical_ingredient(low) or low
            units = {canon} | set(kg.drug_to_ingredients.get(canon, ()))
            eps: Set[str] = set(units)
            for u in units:
                eps.update(kg.drug_to_classes.get(u, ()))
            return canon, eps

        drug_canon_ddi, drug_endpoints = _ddi_endpoints(drug)
        produr_screen = kg.screen_interactions([drug] + [r["drug_name"] for r in other_active_rxs])

        matched_severe: Optional[Tuple[Any, str]] = None
        for edge in produr_screen.severe_edges:
            partner_match = next(
                (
                    r["drug_name"]
                    for r in other_active_rxs
                    if (
                        (r_ep := _ddi_endpoints(r["drug_name"]))[0] != drug_canon_ddi
                        and (
                            (edge.a in drug_endpoints and edge.b in r_ep[1])
                            or (edge.b in drug_endpoints and edge.a in r_ep[1])
                        )
                    )
                ),
                None,
            )
            if partner_match is not None:
                matched_severe = (edge, partner_match)
                break

        if matched_severe is not None:
            edge, partner_name = matched_severe
            store.write_audit_log_async(
                patient_id,
                rx_code,
                "BLOCKED_DDI",
                f"{drug} + {partner_name} ({edge.severity})",
            )
            dec = SafetyDecision(
                action="blocked_ddi",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Safety alert: {drug} has a major interaction with {partner_name} on your profile. "
                    "I cannot process this refill automatically. Please speak with your pharmacist."
                ),
                critical_tokens=[drug, partner_name],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

        matched_dup = next(
            (
                dup for dup in produr_screen.duplicate_ingredients
                if drug_canon_ddi in (dup.drug_a, dup.drug_b)
            ),
            None,
        )
        if matched_dup is not None:
            dup = matched_dup
            other_canon = dup.drug_b if dup.drug_a == drug_canon_ddi else dup.drug_a
            other_name = next(
                (
                    r["drug_name"]
                    for r in other_active_rxs
                    if _ddi_endpoints(r["drug_name"])[0] == other_canon
                ),
                other_canon,
            )
            store.write_audit_log_async(
                patient_id,
                rx_code,
                "BLOCKED_DDI",
                f"duplicate_ingredient:{dup.ingredient} ({drug} + {other_name})",
            )
            dec = SafetyDecision(
                action="blocked_ddi",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Safety alert: {drug} shares active ingredient {dup.ingredient} with {other_name} on your profile. "
                    "I cannot process this refill automatically. Please speak with your pharmacist."
                ),
                critical_tokens=[drug, other_name],
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)
        if produr_screen.unmapped_drugs:
            dec = SafetyDecision(
                action="pharmacist_handoff",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Your profile includes a medication ({produr_screen.unmapped_drugs[0]}) that cannot be "
                    "automatically screened for interactions. Please contact a pharmacist directly."
                ),
                critical_tokens=[drug, produr_screen.unmapped_drugs[0]],
                transfer_state="unavailable",
            )
            return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    # C13: Fuzzy-provenance write guard (fuzzy typo cannot silently auto-commit without confirmation)
    drug_canon = kg.canonicalize(drug) or drug.lower().strip()
    is_fuzzy_only = (drug_canon in fuzzy_targets) and not rx_id

    min_elapsed_pct = 90 if is_c3_c5_or_state else 75

    # -----------------------------------------------------------------------
    # Stage 3: Mandatory Confirmation OfferToken (C3) or Atomic Sink Execution
    # -----------------------------------------------------------------------
    if require_confirmation or is_fuzzy_only or intent == "early_inquiry" or frame.inquiry_only:
        if isinstance(active_sink, SyntheticFulfillment) and store.review_pending(patient_id, rx_code):
            _clear_pending_session(session)
            return req, _format_sink_failure("pending_review", {}, rx_code=rx_code,
                                             drug=drug, strength=strength)
        issue = store._validate_rx_eligibility_in_tx(
            matched_rx, business_date=business_date, min_elapsed_pct=min_elapsed_pct,
            dea_schedule=dea_schedule)
        if issue:
            _clear_pending_session(session)
            return req, _format_sink_failure(issue["reason"], issue, rx_code=rx_code,
                                             drug=drug, strength=strength)
    if intent=="early_inquiry" or frame.inquiry_only:
        _clear_pending_session(session)
        return req, SafetyDecision(action="eligibility_info",rx_id=rx_code,drug_name=drug,
            response_text="You can request a refill now. I haven't submitted anything. To go ahead, say refill and the prescription number.",
            critical_tokens=[])
    if require_confirmation or is_fuzzy_only:
        review_only = isinstance(active_sink, PendingRequestSink) or (
            isinstance(active_sink, SyntheticFulfillment) and active_sink.needs_review(dea_schedule, matched_rx))
        if session is not None:
            session._receipt = None
            pb_gen = (playback_gate.begin_playback() if hasattr(playback_gate, "begin_playback")
                      else getattr(playback_gate, "generation", 0))
            req_pb_gate = playback_gate is not None
            offer = OfferToken(
                offer_id=str(uuid.uuid4()),
                call_id=session.call_id,
                incarnation_id=session.incarnation_id,
                patient_id=patient_id,
                rx_id=rx_code,
                product_fingerprint=f"{drug}|{strength}|{matched_rx.get('product_code') or ''}",
                profile_digest=ctx.profile_digest,
                kg_version_sha256=kg.version_sha256,
                policy_version=POLICY_VERSION,
                turn_seq=session.turn_seq,
                playback_generation=pb_gen,
                requires_playback_gate=req_pb_gate,
                expires_at_mono=time.monotonic() + DEFAULT_OFFER_TTL_SEC,
                review_only=review_only,
                spent=False,
                drug_name=drug,
                strength=strength,
                sig=sig_text,
                dea_schedule=dea_schedule,
                min_elapsed_pct=min_elapsed_pct,
            )
            session.active_offer = offer
            session.products = products if drug in products else ()
        dec = SafetyDecision(
            action="confirm_refill",
            offer_id=offer.offer_id if session is not None else None,
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"I found {drug} {strength}, prescription {rx_code}. {sig_text}. "
                + ("This submits a request for pharmacist review only. " if review_only else "")
                + "Say confirm refill or press 1. Say cancel or press 2."
            ),
            critical_tokens=[rx_code, drug, strength],
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    if telemetry is not None and _gate_clock is not None and _gate_clock[0] is not None:
        telemetry.safety_gates_ms += (time.perf_counter() - _gate_clock[0]) * 1000.0
        _gate_clock[0] = None

    try:
        with StageTimer(telemetry, "sqlite_commit_ms"):
            commit = active_sink.submit(
                store,
                patient_id=patient_id,
                rx=matched_rx,
                offer=None,
                expected_profile_digest=ctx.profile_digest,
                expected_kg_version=kg.version_sha256,
                min_elapsed_pct=min_elapsed_pct,
                dea_schedule=dea_schedule,
            )
    except StoreBusyError:
        commit = {"ok": False, "reason": "store_busy"}

    if not commit.get("ok"):
        dec = _format_sink_failure(
            commit.get("reason", ""),
            commit,
            rx_code=rx_code,
            drug=drug,
            strength=strength,
        )
        return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)

    dec = _format_sink_success(commit.get("action", "refill_confirmed"), commit, matched_rx)
    return req, _finalize_session_decision(session, prev_pending_action, frame, dec, best_drug=drug)


# ---------------------------------------------------------------------------
# Supervised Production Gateway (C5, C6, C10, C16, H3)
# ---------------------------------------------------------------------------


_ALLOWED_PRODUCTION_DATA_BOUNDARIES: FrozenSet[str] = frozenset({"local", "in_vpc", "baa_zdr"})


class PharmacyVoiceGateway:
    """Supervised production gateway hard-enforcing clinical, privacy, and write invariants.

    Non-overridable invariants:
      - require_auth = True
      - require_confirmation = True (inert OfferToken + closed confirmation/DTMF)
      - PendingRequestSink (never directly decrements refills_remaining)
      - allow_automated_c3_c5 = False (controlled substances go to pharmacist/PMS review)
      - allow_empty_last_filled = False (first-fill / missing history fails closed)
      - Explicit valid IANA pharmacy_tz required
      - Allowlists nlu, voice_transport, and semantic_verifier to data_boundary in ("local", "in_vpc", "baa_zdr")
      - Forbids verify_mode="async_audit" on clinical speech; clears telemetry.case_id in production
    """

    def __init__(
        self,
        store: PharmacyMemoryStore,
        *,
        pharmacy_tz: str,
        nlu: Optional[Any] = None,
        voice_transport: Optional[Any] = None,
        semantic_verifier: Optional[SemanticVerifier] = None,
        state_controlled_overrides: FrozenSet[str] = frozenset(),
        playback_gate: Optional[Any] = None,
    ):
        if not pharmacy_tz or not isinstance(pharmacy_tz, str):
            raise ValueError("PharmacyVoiceGateway requires an explicit valid IANA pharmacy_tz")
        try:
            ZoneInfo(pharmacy_tz)
        except Exception as exc:
            raise ValueError(f"Invalid pharmacy_tz {pharmacy_tz!r}: {exc}") from exc

        if store.pharmacy_tz != pharmacy_tz or store.allow_empty_last_filled is not False:
            # Ensure store enforces gateway's dispensing timezone and fail-closed fill history
            store = PharmacyMemoryStore(
                data_dir=store.data_dir,
                db_path=store.db_path,
                kg=store.kg,
                pharmacy_tz=pharmacy_tz,
                allow_empty_last_filled=False,
                max_patients=store.max_patients,
            )
            if store.kg is None:
                store.preload()

        self.store = store
        self.pharmacy_tz = pharmacy_tz
        self.nlu = nlu if nlu is not None else DeterministicNLUExtractor(kg=store.kg)
        self.voice_transport = voice_transport
        self.semantic_verifier = semantic_verifier
        self.state_controlled_overrides = state_controlled_overrides
        self.playback_gate = playback_gate
        self._sink = PendingRequestSink()

        nlu_boundary = getattr(self.nlu, "data_boundary", None)
        if nlu_boundary not in _ALLOWED_PRODUCTION_DATA_BOUNDARIES:
            raise PermissionError(
                "PharmacyVoiceGateway requires an allowlisted data_boundary "
                f"('local', 'in_vpc', 'baa_zdr') for NLU extractors, got {nlu_boundary!r} (C5)."
            )
        if self.voice_transport is not None:
            vt_boundary = getattr(self.voice_transport, "data_boundary", None)
            if vt_boundary not in _ALLOWED_PRODUCTION_DATA_BOUNDARIES:
                raise PermissionError(
                    "PharmacyVoiceGateway requires an allowlisted data_boundary "
                    f"('local', 'in_vpc', 'baa_zdr') for voice transports, got {vt_boundary!r} (C5)."
                )
            vt_verify_mode = getattr(self.voice_transport, "verify_mode", "sync")
            if vt_verify_mode != "sync":
                raise ValueError(
                    f"PharmacyVoiceGateway forbids verify_mode={vt_verify_mode!r}; clinical speech requires 'sync' (H5)."
                )
        if self.semantic_verifier is not None:
            sv_boundary = getattr(self.semantic_verifier, "data_boundary", None)
            if sv_boundary not in _ALLOWED_PRODUCTION_DATA_BOUNDARIES:
                raise PermissionError(
                    "PharmacyVoiceGateway requires an allowlisted data_boundary "
                    f"('local', 'in_vpc', 'baa_zdr') for semantic verifiers, got {sv_boundary!r} (C5)."
                )

    def handle_turn(
        self,
        raw_transcript: str,
        patient_id: str,
        *,
        session: Optional[CallSession] = None,
        caller_name: Optional[str] = None,
        caller_dob: Optional[str] = None,
        dtmf_digit: Optional[str] = None,
        is_final: bool = True,
        verify_mode: str = "sync",
        telemetry: Optional[TurnTelemetry] = None,
    ) -> Tuple[ExtractedRequest, SafetyDecision]:
        if verify_mode != "sync":
            raise ValueError(
                f"PharmacyVoiceGateway forbids verify_mode={verify_mode!r}; clinical speech requires 'sync' (H5)."
            )
        if telemetry is not None:
            if telemetry.verify_mode != "sync":
                raise ValueError(
                    f"PharmacyVoiceGateway forbids telemetry verify_mode={telemetry.verify_mode!r} (H5)."
                )
            telemetry.case_id = ""
        active_session = session if session is not None else CallSession()
        return process_caller_request(
            raw_transcript,
            patient_id,
            self.store,
            session=active_session,
            require_auth=True,
            caller_name=caller_name,
            caller_dob=caller_dob,
            nlu=self.nlu,
            telemetry=telemetry,
            require_confirmation=True,
            sink=self._sink,
            allow_automated_c3_c5=False,
            state_controlled_overrides=self.state_controlled_overrides,
            semantic_verifier=self.semantic_verifier,
            playback_gate=self.playback_gate,
            dtmf_digit=dtmf_digit,
            is_final=is_final,
        )

    def synthesize_clinical_speech(
        self,
        raw_text: str,
        *,
        critical_tokens: Optional[List[str]] = None,
        verify_mode: str = "sync",
        voice_id: Optional[str] = None,
        use_streaming: bool = False,
        static_clip: Optional[bytes] = None,
        static_clip_sha256: Optional[str] = None,
        approved: Optional[bool] = None,
    ) -> SynthesisResult:
        """Enforce H5 sync verification (or approved SHA-256 static clip) over voice_transport."""
        if verify_mode != "sync":
            raise ValueError(
                f"PharmacyVoiceGateway forbids verify_mode={verify_mode!r}; clinical speech requires 'sync' (H5)."
            )

        tokens = list(critical_tokens or [])
        if static_clip is not None:
            if type(approved) is not bool or approved is not True:
                raise PermissionError("Static clinical clip requires strict approved=True boolean (H5).")
            if not static_clip_sha256 or hashlib.sha256(static_clip).hexdigest() != static_clip_sha256:
                raise PermissionError("Static clinical clip SHA-256 digest mismatch (H5).")
            audio_ok, _ = _check_pcm_integrity(static_clip, raw_text)
            if not audio_ok:
                return SynthesisResult(
                    wav_bytes=static_clip,
                    spoken_text=raw_text,
                    tts_ms=0.0,
                    roundtrip_transcript="",
                    verification_status="rejected",
                )
            return SynthesisResult(
                wav_bytes=static_clip,
                spoken_text=raw_text,
                tts_ms=0.0,
                roundtrip_transcript=raw_text,
                verification_status="verified",
            )

        if self.voice_transport is None:
            raise RuntimeError("PharmacyVoiceGateway requires a configured voice_transport for speech synthesis.")
        vt_boundary = getattr(self.voice_transport, "data_boundary", None)
        if vt_boundary not in _ALLOWED_PRODUCTION_DATA_BOUNDARIES:
            raise PermissionError(
                "PharmacyVoiceGateway requires an allowlisted data_boundary "
                f"('local', 'in_vpc', 'baa_zdr') for voice transports, got {vt_boundary!r} (C5)."
            )
        vt_verify_mode = getattr(self.voice_transport, "verify_mode", "sync")
        if vt_verify_mode != "sync":
            raise ValueError(
                f"PharmacyVoiceGateway forbids verify_mode={vt_verify_mode!r}; clinical speech requires 'sync' (H5)."
            )

        speak_fn = getattr(self.voice_transport, "speak_and_verify", None)
        if callable(speak_fn):
            res = speak_fn(
                raw_text,
                critical_tokens=tokens,
                voice_id=voice_id,
                use_streaming=use_streaming,
                verify_mode="sync",
            )
            if getattr(res, "verification_status", None) != "verified" and hasattr(res, "verification_status"):
                return SynthesisResult(
                    wav_bytes=res.wav_bytes,
                    spoken_text=res.spoken_text,
                    tts_ms=res.tts_ms,
                    roundtrip_transcript=res.roundtrip_transcript,
                    retried_with_phonetics=res.retried_with_phonetics,
                    duration_sec=res.duration_sec,
                    ttfa_ms=res.ttfa_ms,
                    normalize_ms=res.normalize_ms,
                    verification_status="rejected",
                    tts_cache_hit=res.tts_cache_hit,
                    stt_cache_hit=res.stt_cache_hit,
                    pass1_passed=res.pass1_passed,
                    retry_count=res.retry_count,
                )
            return res

        norm = ClinicalNormalizer(kg=self.store.kg)
        spoken = norm.normalize(raw_text, use_phonetics=False)
        wav_bytes, ttfa_ms, tts_ms = self.voice_transport.synthesize(
            spoken, voice_id=voice_id, use_streaming=use_streaming
        )
        audio_ok, _ = _check_pcm_integrity(wav_bytes, spoken)
        rt_text, _ = self.voice_transport.transcribe(wav_bytes)
        crit_ok, _ = check_critical_tokens(rt_text, tokens, kg=self.store.kg)
        rb_ok, _ = verify_readback(spoken, rt_text, kg=self.store.kg, critical_tokens=tokens)
        passed = audio_ok and crit_ok and rb_ok
        return SynthesisResult(
            wav_bytes=wav_bytes,
            spoken_text=spoken,
            tts_ms=tts_ms,
            roundtrip_transcript=rt_text,
            ttfa_ms=ttfa_ms,
            verification_status="verified" if passed else "rejected",
        )

    def speak_decision(
        self,
        decision: SafetyDecision,
        *,
        verify_mode: str = "sync",
        voice_id: Optional[str] = None,
        use_streaming: bool = False,
    ) -> SynthesisResult:
        """Synthesize and synchronously L4-verify a SafetyDecision's clinical speech."""
        return self.synthesize_clinical_speech(
            decision.response_text,
            critical_tokens=list(decision.critical_tokens),
            verify_mode=verify_mode,
            voice_id=voice_id,
            use_streaming=use_streaming,
        )


__all__ = [
    "CallSession",
    "DeterministicNLUExtractor",
    "ExtractedRequest",
    "HybridNLUExtractor",
    "LegacyDirectSink",
    "NLUFrame",
    "NullSemanticVerifier",
    "OfferToken",
    "POLICY_VERSION",
    "PendingRequestSink",
    "PharmacyVoiceGateway",
    "RefillFulfillmentSink",
    "SafetyDecision",
    "SemanticVerifier",
    "StrengthSpec",
    "VALID_SAFETY_ACTIONS",
    "_phonetic_key",
    "bisim_similarity",
    "clean_disfluencies",
    "detect_intent",
    "extract_requested_strength",
    "extract_rx_id",
    "normalize_strength_to_mg",
    "poca_similarity",
    "process_caller_request",
    "resolve_drugs",
]
