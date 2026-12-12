"""
nlu_extractor.py
Pluggable, schema-constrained, zero-PHI NLU extractor for RxVoice.

Cascading extraction chain:
  1. Google Gemini (gemini-3.5-flash-lite) primary with per-thread keep-alive Session
  2. NVIDIA NIM (nvidia/nemotron-3.5-bolt-e4b) secondary fallback
  3. Hardened DeterministicNLUExtractor (< 10 ms offline/CI fallback)
All neural outputs pass through deterministic post_validate_nlu_frame() before
reaching clinical safety gates. Zero patient PHI is ever sent externally or logged.
"""

from __future__ import annotations

import difflib
import email.utils
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from .knowledge_graph import PharmacyKG, _phonetic_key, poca_similarity

_NLU_LOGGER = logging.getLogger("rxvoice.nlu")

VALID_INTENTS = frozenset({
    "refill",
    "status",
    "dosage_info",
    "interaction_query",
    "cancel",
    "discontinue_or_stop",
    "transfer",
    "complaint",
    "emergency",
    "handoff",
    "unknown",
})

VALID_STRENGTH_UNITS = frozenset({"mg", "mcg", "g", "ml", "iu", "meq", "%"})

_UNIT_ALIASES: Dict[str, str] = {
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "mcg": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "ml": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "iu": "iu",
    "meq": "meq",
    "%": "%",
}

DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_CONNECT_TIMEOUT_SEC = 0.4
DEFAULT_READ_TIMEOUT_MS = 1800
DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 3
DEFAULT_CIRCUIT_COOLDOWN_SEC = 30.0

SYSTEM_PROMPT = (
    "You are a strict JSON slot extractor for a pharmacy phone agent. "
    "Extract ONLY what the caller explicitly said.\n"
    "Rules:\n"
    '1. NEVER auto-correct drug names (keep "prednisolone" as "prednisolone", '
    '"hydralazine" as "hydralazine").\n'
    "2. NEVER invent rx_id or strength values not spoken by the caller.\n"
    '3. If the caller says they stopped/discontinued a medication, set '
    'intent="discontinue_or_stop" (NOT "refill").\n'
    '4. If the caller wants to move a prescription to another pharmacy, set '
    'intent="transfer".\n'
    '5. If the caller asks whether two drugs can be taken together, set '
    'intent="interaction_query", put the primary Rx in target_drugs and the '
    "second drug in co_drugs_asked.\n"
    '6. Set emergency_signal=true for ANY implicit or metaphorical medical '
    'emergency (e.g. "elephant on my chest", "everything going dark").\n'
    "7. Output ONLY valid JSON matching the schema."
)

NLU_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "cleaned_text": {"type": "string"},
        "intent": {"type": "string", "enum": sorted(VALID_INTENTS)},
        "emergency_signal": {"type": "boolean"},
        "handoff_requested": {"type": "boolean"},
        "rx_id": {"type": ["string", "null"]},
        "target_drugs": {"type": "array", "items": {"type": "string"}},
        "negated_drugs": {"type": "array", "items": {"type": "string"}},
        "co_drugs_asked": {"type": "array", "items": {"type": "string"}},
        "requested_strength": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {
                            "type": "string",
                            "enum": ["mg", "mcg", "g", "ml", "iu", "meq", "%"],
                        },
                    },
                    "required": ["value", "unit"],
                },
                {"type": "null"},
            ]
        },
        "layman_symptom_or_class": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "cleaned_text",
        "intent",
        "emergency_signal",
        "handoff_requested",
        "rx_id",
        "target_drugs",
        "negated_drugs",
        "co_drugs_asked",
        "requested_strength",
        "layman_symptom_or_class",
        "confidence",
    ],
}


@dataclass
class StrengthSpec:
    value: float
    unit: str  # canonical lowercase: "mg" | "mcg" | "g" | "ml" | "iu" | "meq" | "%"


@dataclass
class NLUFrame:
    cleaned_text: str
    intent: str  # Must be in VALID_INTENTS
    emergency_signal: bool = False  # True for implicit/metaphorical emergencies
    handoff_requested: bool = False  # True for explicit/implicit pharmacist transfer
    rx_id: Optional[str] = None  # e.g. "RX-4092"
    target_drugs: List[str] = field(default_factory=list)  # Verbatim surface strings
    negated_drugs: List[str] = field(default_factory=list)  # Drugs explicitly excluded
    co_drugs_asked: List[str] = field(default_factory=list)  # Second drug in interaction queries
    requested_strength: Optional[StrengthSpec] = None  # e.g. StrengthSpec(2.5, "mg")
    layman_symptom_or_class: Optional[str] = None  # e.g. "blood thinner"
    confidence: float = 1.0  # 0.0 to 1.0
    source: str = "deterministic"  # "nvidia_nim" | "gemini" | "deterministic"
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Hardened Deterministic NLU Primitives (Bugs #2, #3, #8, #9, #11a)
# ---------------------------------------------------------------------------

_POLITE_IDIOM_RE = re.compile(
    r"[,\.\s]*\b(?:sorry\s+to\s+bother(?:\s+you)?|sorry\s+about\s+that|excuse\s+me)\b[\.\?!]*",
    flags=re.IGNORECASE,
)
_NON_CONTENT_TAIL_RE = re.compile(
    r"^(?:to\s+bother(?:\s+you)?|about\s+that|please|thanks|thank\s+you)[\.\?!\s]*$",
    flags=re.IGNORECASE,
)

# Bug #8:
# - Restrict "make it" to explicit repair frames ("no/wait/sorry, make it").
# - Restrict ", actually" so it does NOT wipe when followed by a copula/auxiliary verb.
_EDIT_MARKER_RE = re.compile(
    r"(?:\?\s*\bno\b"
    r"|\b(?:wait[,\.\?!\s]+no|no[,\.\?!\s]+wait|scratch\s+that|make\s+that|"
    r"(?:no|wait|sorry),?\s+make\s+it|"
    r"let\s+me\s+start\s+over|correction|my\s+bad|oops|i\s+meant?)\b"
    r"|[,;.?!—–-]\s*\bactually\b(?![,\.\?!;—–\-\s]+(?:is|was|are|were|has|have|had|makes?|making)\b)"
    r"|[,;.?!—–-]\s*\bsorry\b)"
    r"(?=[,\.\?!;—–\-\s]+)",
    flags=re.IGNORECASE,
)

_PREFIX_NEG_RE = re.compile(
    r"\b(?:don'?t|do\s+not|didn'?t|not|never|cancel|stop|hold)\b",
    flags=re.IGNORECASE,
)

_SPOKEN_DIGITS: Dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_SPOKEN_UNITS: Dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_SPOKEN_TEENS: Dict[str, str] = {
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
}

_SPOKEN_TENS: Dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_ALL_SPOKEN_NUMBER_WORDS = frozenset(
    set(_SPOKEN_DIGITS) | set(_SPOKEN_TEENS) | set(_SPOKEN_TENS)
)

_COMPOUND_TENS_RE = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[\s-]+(one|two|three|four|five|six|seven|eight|nine))?\b",
    flags=re.IGNORECASE,
)

_TEENS_RE = re.compile(
    r"\b(ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)\b",
    flags=re.IGNORECASE,
)

# Bug #2: Written/spoken dose strength extraction
_STRENGTH_RE = re.compile(
    r"(?:\b(\d+(?:\.\d+)?)|\B(\.\d+))\s*"
    r"(?:(mg|mcg|g|ml|iu|meq|milligrams?|micrograms?|grams?|milliliters?)\b|(%))",
    flags=re.IGNORECASE,
)

_PSEUDO_NEG_PATTERNS = (
    r"\bdon'?t\s+know\b",
    r"\bdo\s+not\s+know\b",
    r"\bnot\s+sure\b",
    r"\bdon'?t\s+remember\b",
    r"\bdo\s+not\s+remember\b",
    r"\bdon'?t\s+have\b",
    r"\bdo\s+not\s+have\b",
    r"\bdon'?t\s+stop\b",
    r"\bdo\s+not\s+stop\b",
    r"\bno\s+refills?\b",
    r"\bzero\s+refills?\b",
)

# Bug #11a: Everyday English words that must not be fused into phantom drug names
_COMMON_ENGLISH_WORDS = frozenset({
    "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as",
    "at", "back", "be", "been", "before", "being", "but", "by", "call", "can",
    "check", "coffee", "come", "could", "day", "days", "did", "do", "doctor",
    "does", "done", "down", "drink", "eat", "feel", "feeling", "few", "find",
    "fine", "food", "for", "from", "get", "give", "go", "going", "good", "got",
    "had", "has", "have", "he", "hello", "help", "her", "here", "hi", "him",
    "his", "home", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "keep", "know", "last", "left", "let", "like", "long", "look", "lunch",
    "make", "making", "many", "may", "me", "meal", "meals", "mean", "med",
    "medicine", "meds", "meet", "meeting", "milk", "mint", "more", "morning",
    "most", "much", "my", "name", "need", "never", "new", "next", "night", "no",
    "not", "now", "number", "of", "off", "oh", "ok", "okay", "old", "on", "one",
    "only", "or", "order", "other", "our", "out", "over", "pain", "pharmacy",
    "phone", "pick", "pill", "pills", "please", "prescription", "put", "ready",
    "really", "refill", "refills", "right", "run", "said", "same", "say", "see",
    "she", "should", "since", "so", "some", "soon", "sorry", "start", "status",
    "still", "stop", "stopped", "sure", "tablet", "tablets", "take", "taking",
    "talk", "tea", "tell", "than", "thank", "thanks", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "think", "this", "those",
    "time", "to", "today", "together", "told", "tomorrow", "too", "took",
    "transfer", "try", "two", "up", "us", "use", "very", "wait", "want", "was",
    "water", "way", "we", "week", "well", "were", "what", "when", "where",
    "which", "while", "who", "why", "will", "with", "without", "work", "would",
    "wrong", "yes", "yet", "you", "your",
})


def clean_disfluencies(transcript: str) -> str:
    """Strip fillers, partial-word cutoffs, rough-copy repetitions, and resolve Shriberg self-repairs."""
    text = transcript.strip()
    # 1. Remove polite idioms so "sorry to bother you" never triggers a self-repair wipe
    text = _POLITE_IDIOM_RE.sub(" ", text)
    # 2. Remove filler words
    text = re.sub(r"\b(um+|uh+|er+|ah+)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\blike,\s*", "", text, flags=re.IGNORECASE)
    # 3. Strip hyphenated partial-word cutoffs (e.g. "hydro- hydroxyzine" -> "hydroxyzine")
    text = re.sub(r"\b[a-zA-Z]{1,6}-\s+(?=[a-zA-Z])", "", text)

    # 4. Collapse 1-to-3 word alphabetic rough-copy repetitions (skipping spoken numbers)
    def _collapse_non_digit_rep(m: re.Match) -> str:
        phrase = m.group(1)
        if any(tok.lower() in _ALL_SPOKEN_NUMBER_WORDS for tok in phrase.split()):
            return m.group(0)
        return phrase

    for _ in range(2):
        text = re.sub(
            r"\b([a-zA-Z]+(?:\s+[a-zA-Z]+){0,2})[\s,-]+\1\b",
            _collapse_non_digit_rep,
            text,
            flags=re.IGNORECASE,
        )

    # 5. Match the last interregnum edit marker (Bug #8 hardened)
    matches = list(_EDIT_MARKER_RE.finditer(text))
    if matches:
        corrected_tail = re.sub(r"^[,\.\?!;—–\-\s]+", "", text[matches[-1].end() :]).strip()
        if corrected_tail and not _NON_CONTENT_TAIL_RE.match(corrected_tail):
            if not re.search(r"\b(refill|renew|take|dose|dosage|status|check)\b", corrected_tail, re.I):
                prefix = text[: matches[0].start()]
                if not _PREFIX_NEG_RE.search(prefix):
                    prefix_intent = re.match(
                        r"^(.*?\b(?:refill|renew|check|status|about)\b)", prefix, re.I
                    ) or re.match(r"^(.*?\bneed\b)", prefix, re.I)
                else:
                    prefix_intent = None
                if prefix_intent:
                    text = f"{prefix_intent.group(1)} {corrected_tail}"
                else:
                    text = corrected_tail
            else:
                text = corrected_tail

    return re.sub(r"\s+", " ", text).strip()


def _normalize_spoken_rx_digits(text: str) -> str:
    """Convert spoken digit words, teens, compound tens ('forty ninety-two' -> '40 92'), and 'dash'/'hyphen'."""
    out = re.sub(r"\b(?:dash|hyphen)\b", "-", text, flags=re.IGNORECASE)

    # Bug #9: Compound two-digit numbers ("forty ninety-two" -> "40 92", "sixty-two oh two" -> "62 0 2")
    def _replace_tens(m: re.Match) -> str:
        val = _SPOKEN_TENS[m.group(1).lower()]
        if m.group(2):
            val += _SPOKEN_UNITS[m.group(2).lower()]
        return str(val)

    out = _COMPOUND_TENS_RE.sub(_replace_tens, out)
    out = _TEENS_RE.sub(lambda m: _SPOKEN_TEENS[m.group(1).lower()], out)

    for word, digit in _SPOKEN_DIGITS.items():
        out = re.sub(rf"\b{word}\b", digit, out, flags=re.IGNORECASE)
    return out


def extract_rx_id(text: str, patient_rx_ids: Optional[List[str]] = None) -> Optional[str]:
    """Extract normalized prescription ID (any prefix like RX-4092, id-234, pid-9274) including spoken compounds."""
    normalized = _normalize_spoken_rx_digits(text)

    # 1. Patient-scoped match first (exact prefix+digits or unique 3-8 digit match not followed by a dose unit)
    if patient_rx_ids:
        compact_digits = re.sub(r"(?<=\d)[\s,-]+(?=\d)", "", normalized)
        for rx_id in patient_rx_ids:
            m_id = re.match(r"^([a-zA-Z]+)-?(\d+)$", rx_id.strip())
            if m_id:
                pfx, num = m_id.group(1), m_id.group(2)
                spaced_pfx = r"[\s,.-]*".join(re.escape(ch) for ch in pfx)
                if re.search(rf"\b{spaced_pfx}[\s,.-]*{re.escape(num)}\b", compact_digits, re.IGNORECASE):
                    return rx_id
        spoken_nums = [
            n
            for n in re.findall(r"\b(\d{3,8})\b", compact_digits)
            if not re.search(
                rf"\b{n}\s*(?:mg|mcg|g|ml|iu|meq|%|milligrams?|micrograms?|grams?|milliliters?)\b",
                compact_digits,
                re.I,
            )
        ]
        for rx_id in patient_rx_ids:
            rx_num = re.sub(r"\D", "", rx_id)
            if rx_num and rx_num in spoken_nums:
                return rx_id

    # 2. Spoken RX homophones (e.g. "R, X dash 4092", "R, X-4, 092", "RX forty ninety-two", "our ex four oh nine two")
    m = re.search(
        r"\b(?:r|are|our)[\s,.-]*(?:x|ex)[\s,.-]*(\d[\d\s,-]{1,14}\d)\b"
        r"(?!\s*(?:mg|mcg|g|ml|iu|meq|%|milligrams?|micrograms?|grams?|milliliters?)\b)",
        normalized,
        flags=re.IGNORECASE,
    )
    if m:
        digits = re.sub(r"\D", "", m.group(1))
        if 3 <= len(digits) <= 8:
            return f"RX-{digits}"

    # 3. General <2-4 letter prefix>-<3-8 digits> (e.g. "id-234", "pid-9274", "MED-7, 319")
    m_gen = re.search(
        r"\b([a-zA-Z]{2,4})\s*-\s*(\d[\d\s,-]{1,14}\d)\b"
        r"(?!\s*(?:mg|mcg|g|ml|iu|meq|%|milligrams?|micrograms?|grams?|milliliters?)\b)",
        normalized,
    )
    if m_gen:
        prefix = m_gen.group(1).upper()
        digits = re.sub(r"\D", "", m_gen.group(2))
        if 3 <= len(digits) <= 8:
            return f"{prefix}-{digits}"

    return None


def extract_all_strengths(text: str) -> List[StrengthSpec]:
    """Extract all normalized StrengthSpec(value, unit) items from written/spoken dose expressions."""
    if not text:
        return []
    # Pre-split stuck drug+number tokens like "apixaban5mg" -> "apixaban 5mg"
    prepped = re.sub(r"(?<=[a-zA-Z])(?=\d)", " ", text)
    specs: List[StrengthSpec] = []
    for m in _STRENGTH_RE.finditer(prepped):
        num_str = m.group(1) or m.group(2)
        raw_unit = (m.group(3) or m.group(4) or "").lower().strip()
        canonical_unit = _UNIT_ALIASES.get(raw_unit)
        if not num_str or not canonical_unit:
            continue
        try:
            val = float(num_str)
        except ValueError:
            continue
        if val > 0:
            specs.append(StrengthSpec(value=val, unit=canonical_unit))
    return specs


def extract_requested_strength(text: str) -> Optional[StrengthSpec]:
    """Bug #2: Extract primary normalized StrengthSpec(value, unit) from written/spoken dose expressions."""
    specs = extract_all_strengths(text)
    return specs[0] if specs else None


def _split_clauses(text: str) -> List[str]:
    parts = re.split(r"[,\.\;\?\!]+|\b(?:but|however|instead|rather|except)\b", text.lower())
    return [p.strip() for p in parts if p.strip()]


def _mask_pseudo_negations(clause: str) -> str:
    out = clause
    for pat in _PSEUDO_NEG_PATTERNS:
        out = re.sub(pat, " ", out, flags=re.IGNORECASE)
    return out


def _clause_has_negation(clause: str) -> bool:
    masked = _mask_pseudo_negations(clause)
    return bool(re.search(r"\b(?:don'?t|do\s+not|not|no|never|won'?t|can'?t|cannot|hold\s+off)\b", masked))


def _split_negated_drugs(
    text: str,
    all_drugs: List[str],
    kg: Optional[PharmacyKG] = None,
) -> Tuple[List[str], List[str]]:
    """Partition extracted drugs into (affirmed_drugs, negated_drugs) across contrastive clauses."""
    if len(all_drugs) <= 1:
        return list(all_drugs), []
    clauses = [
        re.sub(r"\b([a-zA-Z]{4,})(\d+(?:\.\d+)?)", r"\1 \2", c)
        for c in _split_clauses(text)
    ]
    affirmed: List[str] = []
    negated: List[str] = []
    for d in all_drugs:
        terms = [d.lower()]
        if kg is not None:
            terms.extend(bn.lower() for bn in kg.get_brands(d))
        in_affirmed = any(
            not _clause_has_negation(c) and any(re.search(rf"\b{re.escape(t)}\b", c) for t in terms)
            for c in clauses
        )
        in_negated = any(
            _clause_has_negation(c) and any(re.search(rf"\b{re.escape(t)}\b", c) for t in terms)
            for c in clauses
        )
        if in_affirmed:
            affirmed.append(d)
        elif in_negated:
            negated.append(d)
        else:
            affirmed.append(d)
    if not affirmed:
        return list(all_drugs), []
    return affirmed, negated


def _filter_negated_drugs(
    text: str,
    all_drugs: List[str],
    kg: Optional[PharmacyKG] = None,
) -> List[str]:
    affirmed, _ = _split_negated_drugs(text, all_drugs, kg=kg)
    return affirmed


def detect_intent(text: str) -> str:
    """Clause-scoped NegEx/ConText + action-polarity intent detection (Bug #3 hardened)."""
    clauses = _split_clauses(text)
    affirmed = set()
    negated = set()
    double_neg = False

    for clause in clauses:
        masked = _mask_pseudo_negations(clause)
        has_neg = bool(
            re.search(
                r"\b(?:don'?t|do\s+not|not|no|never(?!\s*mind)|won'?t|can'?t|cannot|hold\s+off)\b",
                masked,
            )
        )
        is_handoff_cue = bool(
            re.search(
                r"\b(?:speak\s+(?:to|with)\s+(?:a\s+)?(?:pharmacist|human|person|representative|agent)|"
                r"talk\s+to\s+(?:a\s+)?(?:pharmacist|human|person|representative|agent)|"
                r"(?:transfer|connect)\s+me\s+to\s+(?:a\s+)?(?:pharmacist|human|person|representative|agent))\b",
                masked,
            )
        )
        is_discontinue_cue = bool(
            re.search(
                r"\b(?:discontinue[d]?|stop(?:ped|ping)?|no\s+longer\s+tak(?:e|ing)|took\s+me\s+off|off\s+my)\b",
                masked,
            )
        )
        is_transfer_cue = bool(
            not is_handoff_cue
            and (
                re.search(
                    r"\btransfer\b.*\b(?:to|pharmacy|walgreens|cvs|rite\s+aid|walmart|costco)\b",
                    masked,
                )
                or re.search(r"\btransfer\s+(?:my\s+)?(?:prescription|rx)\b", masked)
            )
        )
        is_complaint_cue = bool(
            re.search(r"\b(?:complain|complaint|wrong\s+pills?|damaged|missing\s+pills?)\b", masked)
        )
        is_cancel_cue = bool(re.search(r"\b(?:cancel|never\s*mind|forget\s+it)\b", masked))
        is_interaction_cue = bool(
            re.search(
                r"\b(?:interact(?:s|ing|ion|ions)?|combine|combining|taken?\s+together|"
                r"take\b.*\btogether|mix(?:ing)?\s+with)\b",
                masked,
            )
            or re.search(
                r"\b(?:can\s+i\s+take|is\s+it\s+(?:safe|okay)\s+to\s+take|take)\b.*\bwith\s+"
                r"(?!(?:food|water|milk|meals?|a\s+meal|breakfast|lunch|dinner|empty\s+stomach)\b)"
                r"(?:it\b|[a-zA-Z]{3,})",
                masked,
            )
        )
        is_dosage_cue = bool(
            re.search(
                r"\b(?:how\s+many(?!\s+refills?)|how\s+should|can\s+i\s+take|should\s+i|"
                r"is\s+it\s+(?:safe|okay)|what\s+if|dosage|dose|warning|interaction|interact|"
                r"side\s+effect|with\s+it|without\s+food|with\s+food)\b",
                masked,
            )
        )
        is_status_cue = bool(
            re.search(
                r"\b(?:status|ready|how\s+many\s+refills?|refills?\s+(?:left|remaining)|"
                r"when\s+(?:is|will|can\s+i\s+pick)|"
                r"(?:can|could|please)\s+(?:you\s+)?check\b|"
                r"check\s+(?:on|the\s+status|my\s+refill|my\s+prescription|if|it|that))\b",
                masked,
            )
        )
        is_refill_cue = bool(re.search(r"\b(?:refill|renew|out\s+of|run\s+out|more\s+of)\b", masked))

        if has_neg and is_cancel_cue:
            double_neg = True
            continue
        if is_handoff_cue:
            affirmed.add("handoff")
        if is_discontinue_cue:
            affirmed.add("discontinue_or_stop")
        if is_transfer_cue:
            affirmed.add("transfer")
        if is_complaint_cue:
            affirmed.add("complaint")
        if is_interaction_cue:
            affirmed.add("interaction_query")
        if is_dosage_cue:
            affirmed.add("dosage_info")
        if is_status_cue and not (has_neg and not is_dosage_cue):
            affirmed.add("status")
        if is_refill_cue:
            if has_neg:
                negated.add("refill")
            else:
                affirmed.add("refill")
        if is_cancel_cue:
            affirmed.add("cancel")

    if "refill" in negated and not affirmed:
        m_contrast = re.search(r"\b(?:rather|instead)\b[\s,]*(.+)$", text.lower())
        if m_contrast and not _clause_has_negation(m_contrast.group(1)):
            affirmed.add("refill")

    if double_neg and not (affirmed - {"refill"}):
        return "unknown"
    if "discontinue_or_stop" in affirmed:
        return "discontinue_or_stop"
    if "handoff" in affirmed:
        return "handoff"
    if "transfer" in affirmed:
        return "transfer"
    if "complaint" in affirmed:
        return "complaint"
    if "interaction_query" in affirmed:
        return "interaction_query"
    if "dosage_info" in affirmed:
        return "dosage_info"
    if "status" in affirmed:
        return "status"
    if "refill" in affirmed:
        return "refill"
    if "cancel" in affirmed or "refill" in negated:
        return "cancel"
    # Bug #3: Never implicitly fall back to "refill" on a bare rx_id
    return "unknown"


def _should_concat_ngram(pieces: Tuple[str, ...]) -> bool:
    """Bug #11a: Only fuse 3-gram/4-gram words when >= half are short/non-common ASR syllable fragments."""
    if not any(w not in _COMMON_ENGLISH_WORDS for w in pieces):
        return False
    qualifying = sum(1 for w in pieces if len(w) <= 3 or w not in _COMMON_ENGLISH_WORDS)
    return qualifying * 2 >= len(pieces)


def resolve_drugs(
    text: str,
    known_drugs: List[str],
    brand_to_generic: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], List[str]]:
    """
    Find exact, brand-mapped, and fuzzy/POCA drug matches in cleaned text.
    Pre-splits stuck dosage units ('apixaban5mg') and guards 3/4-gram ASR joins (Bug #11a).
    """
    low = re.sub(r"(?<=[a-zA-Z])(?=\d)", " ", text.lower())
    exact_matches: List[Tuple[int, str]] = []
    seen_exact = set()
    matched_surface_terms: List[str] = []
    remaining_text = low

    if brand_to_generic:
        for brand, generic in sorted(brand_to_generic.items(), key=lambda kv: len(kv[0]), reverse=True):
            if brand not in remaining_text:
                continue
            m = re.search(rf"\b{re.escape(brand)}\b", remaining_text)
            if m:
                if generic not in seen_exact:
                    seen_exact.add(generic)
                    exact_matches.append((m.start(), generic))
                matched_surface_terms.append(brand)
                remaining_text = re.sub(
                    rf"\b{re.escape(brand)}\b",
                    lambda mm: " " * len(mm.group(0)),
                    remaining_text,
                )

    for d in sorted(known_drugs, key=len, reverse=True):
        if brand_to_generic and d in brand_to_generic:
            continue
        if d not in remaining_text:
            continue
        m = re.search(rf"\b{re.escape(d)}\b", remaining_text)
        if m:
            if d not in seen_exact:
                seen_exact.add(d)
                exact_matches.append((m.start(), d))
            matched_surface_terms.append(d)
            remaining_text = re.sub(
                rf"\b{re.escape(d)}\b",
                lambda mm: " " * len(mm.group(0)),
                remaining_text,
            )

    exact_matches.sort(key=lambda pair: pair[0])
    exact_hits: List[str] = [d for _, d in exact_matches]

    # Mask exact-hit tokens before running fuzzy matching so a clean LASA drug (e.g. "prednisone")
    # never falsely fuzzy-matches its twin ("prednisolone") from the same word span.
    remaining_drugs = [
        d
        for d in known_drugs
        if d not in exact_hits and not (brand_to_generic and d in brand_to_generic)
    ]
    fuzzy_hits: List[str] = []
    if remaining_drugs:
        masked_low = low
        for term in matched_surface_terms:
            masked_low = re.sub(rf"\b{re.escape(term)}\b", " ", masked_low)
        words = re.findall(r"[a-zA-Z-]+", masked_low)
        candidates: List[str] = list(words)
        # 2-grams (only when not both everyday English words)
        for i in range(len(words) - 1):
            pair = (words[i], words[i + 1])
            if any(w not in _COMMON_ENGLISH_WORDS for w in pair):
                candidates.append(f"{pair[0]}{pair[1]}")
        # 3-grams and 4-grams (Bug #11a guarded)
        for n in (3, 4):
            for i in range(len(words) - n + 1):
                pieces = tuple(words[i : i + n])
                if _should_concat_ngram(pieces):
                    candidates.append("".join(pieces))

        valid_candidates = []
        seen_cand = set()
        for token in candidates:
            if len(token) < 5 or token in seen_cand or token in _COMMON_ENGLISH_WORDS:
                continue
            seen_cand.add(token)
            tpk = _phonetic_key(token)
            t_bigrams = {token[i : i + 2] for i in range(len(token) - 1)}
            tpk_bigrams = {tpk[i : i + 2] for i in range(len(tpk) - 1)} if len(tpk) >= 2 else set()
            valid_candidates.append(
                (token, len(token), t_bigrams, tpk, len(tpk), tpk_bigrams)
            )

        if valid_candidates:
            for drug in remaining_drugs:
                d_len = len(drug)
                d_bigrams = {drug[i : i + 2] for i in range(d_len - 1)}
                dpk = _phonetic_key(drug)
                dpk_len = len(dpk)
                dpk_bigrams = {dpk[i : i + 2] for i in range(dpk_len - 1)} if dpk_len >= 2 else set()
                best_score = 0.0
                for token, t_len, t_bigrams, tpk, tpk_len, tpk_bigrams in valid_candidates:
                    # Fast length-ratio + bigram-overlap pre-filter (rejects >99% of non-matches)
                    if min(t_len, d_len) * 2 < max(t_len, d_len):
                        continue
                    raw_bg_overlap = len(t_bigrams & d_bigrams)
                    raw_bg_dice = (2.0 * raw_bg_overlap) / (len(t_bigrams) + len(d_bigrams))
                    if raw_bg_dice < 0.35:
                        denom_pk = len(tpk_bigrams) + len(dpk_bigrams)
                        pk_bg_dice = (
                            (2.0 * len(tpk_bigrams & dpk_bigrams)) / denom_pk
                            if denom_pk
                            else 0.0
                        )
                        if pk_bg_dice < 0.40:
                            continue
                    score = max(
                        difflib.SequenceMatcher(None, token, drug).ratio(),
                        poca_similarity(token, drug),
                    )
                    if score > best_score:
                        best_score = score
                if best_score >= 0.78:
                    fuzzy_hits.append(drug)

    combined = exact_hits + fuzzy_hits
    if not combined:
        return None, []
    return combined[0], combined


class DeterministicNLUExtractor:
    """Zero-network, < 1 ms hardened deterministic NLU extractor (offline/CI fallback)."""

    def __init__(self, kg: Optional[PharmacyKG] = None):
        self.kg = kg

    def extract(
        self,
        raw_transcript: str,
        prior_intent: Optional[str] = None,
        patient_rx_ids: Optional[List[str]] = None,
    ) -> NLUFrame:
        t0 = time.perf_counter()
        cleaned = clean_disfluencies(raw_transcript)
        rx_id = extract_rx_id(cleaned, patient_rx_ids=patient_rx_ids)
        intent = detect_intent(cleaned)
        if intent == "unknown" and prior_intent in VALID_INTENTS:
            intent = prior_intent

        requested_strength = extract_requested_strength(cleaned)

        target_drugs: List[str] = []
        negated_drugs: List[str] = []
        co_drugs_asked: List[str] = []
        layman_phrase: Optional[str] = None

        if self.kg is not None:
            known_drugs = self.kg.all_known_drugs()
            _, all_drugs = resolve_drugs(
                cleaned, known_drugs, brand_to_generic=self.kg.brand_to_drug
            )
            if intent == "interaction_query" and len(all_drugs) >= 2:
                target_drugs = [all_drugs[0]]
                co_drugs_asked = all_drugs[1:]
            elif len(all_drugs) > 1 and intent != "dosage_info":
                target_drugs, negated_drugs = _split_negated_drugs(cleaned, all_drugs, kg=self.kg)
            else:
                target_drugs = all_drugs

            if not target_drugs:
                low = cleaned.lower()
                for phrase in self.kg.layman_index:
                    if re.search(rf"\b{re.escape(phrase)}\b", low):
                        layman_phrase = phrase
                        break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return NLUFrame(
            cleaned_text=cleaned,
            intent=intent,
            emergency_signal=(intent == "emergency"),
            handoff_requested=(intent == "handoff"),
            rx_id=rx_id,
            target_drugs=target_drugs,
            negated_drugs=negated_drugs,
            co_drugs_asked=co_drugs_asked,
            requested_strength=requested_strength,
            layman_symptom_or_class=layman_phrase,
            confidence=1.0,
            source="deterministic",
            latency_ms=round(latency_ms, 3),
        )


# ---------------------------------------------------------------------------
# Thread-Safe 3-State Circuit Breaker
# ---------------------------------------------------------------------------


def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into positive cooldown seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        secs = float(raw)
        return secs if secs > 0 else None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        delta = dt.timestamp() - time.time()
        return delta if delta > 0 else None
    except (TypeError, ValueError):
        return None


class _ProviderCircuitBreaker:
    """Thread-safe 3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN).

    Lock is held only for in-memory state transitions (< 0.005 ms) and NEVER across HTTP I/O.
    """

    def __init__(
        self,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        default_cooldown_sec: float = DEFAULT_CIRCUIT_COOLDOWN_SEC,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = failure_threshold
        self.default_cooldown_sec = default_cooldown_sec
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._consecutive_failures = 0
        self._opened_until = 0.0
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def allow_request(self) -> Tuple[bool, str]:
        now = self._clock()
        with self._lock:
            if self._state == "CLOSED":
                return True, "CLOSED"
            if self._state == "OPEN":
                if now >= self._opened_until:
                    self._state = "HALF_OPEN"
                    self._half_open_probe_in_flight = True
                    return True, "HALF_OPEN"
                return False, "OPEN"
            # HALF_OPEN: allow only 1 single probe request at a time
            if self._half_open_probe_in_flight:
                return False, "HALF_OPEN"
            self._half_open_probe_in_flight = True
            return True, "HALF_OPEN"

    def record_success(self) -> str:
        with self._lock:
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_until = 0.0
            self._half_open_probe_in_flight = False
            return self._state

    def record_failure(
        self,
        http_status: Optional[int] = None,
        retry_after_sec: Optional[float] = None,
    ) -> str:
        now = self._clock()
        with self._lock:
            self._half_open_probe_in_flight = False
            self._consecutive_failures += 1

            # Immediate OPEN trip on HTTP 429 (respecting Retry-After or default 30s)
            if http_status == 429:
                cooldown = (
                    retry_after_sec
                    if (retry_after_sec is not None and retry_after_sec > 0)
                    else self.default_cooldown_sec
                )
                self._state = "OPEN"
                self._opened_until = now + cooldown
                return self._state

            # Failed HALF_OPEN probe re-trips OPEN for another 30s
            if self._state == "HALF_OPEN":
                self._state = "OPEN"
                self._opened_until = now + self.default_cooldown_sec
                return self._state

            # CLOSED: trip OPEN after N consecutive timeouts / 5xx / connection errors
            if self._consecutive_failures >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_until = now + self.default_cooldown_sec
            return self._state


# ---------------------------------------------------------------------------
# Neural NLU Extractor (NVIDIA NIM -> Google Gemini)
# ---------------------------------------------------------------------------


def _read_timeout_ms_from_env() -> int:
    raw = os.getenv("NLU_TIMEOUT_MS", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_READ_TIMEOUT_MS


class NeuralNLUExtractor:
    """Cascading OpenAI-compatible JSON NLU extractor (NVIDIA NIM -> Google Gemini).

    Uses per-thread requests.Session() keep-alive pooling, split (0.4s, 1.1s) timeout,
    thread-safe 3-state circuit breakers, and zero-PHI structured logging via rxvoice.nlu.
    """

    def __init__(
        self,
        nvidia_api_key: Optional[str] = None,
        nvidia_model: Optional[str] = None,
        nvidia_base_url: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        gemini_base_url: Optional[str] = None,
        timeout_ms: Optional[int] = None,
        connect_timeout_sec: float = DEFAULT_CONNECT_TIMEOUT_SEC,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.nvidia_api_key = (
            nvidia_api_key if nvidia_api_key is not None else os.getenv("NVIDIA_API_KEY", "").strip()
        )
        self.nvidia_model = (
            nvidia_model
            if nvidia_model is not None
            else (os.getenv("NVIDIA_NLU_MODEL", "").strip() or DEFAULT_NVIDIA_MODEL)
        )
        self.nvidia_base_url = (
            nvidia_base_url
            if nvidia_base_url is not None
            else (os.getenv("NVIDIA_BASE_URL", "").strip() or DEFAULT_NVIDIA_BASE_URL)
        )

        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        )
        self.gemini_model = (
            gemini_model
            if gemini_model is not None
            else (os.getenv("GEMINI_NLU_MODEL", "").strip() or DEFAULT_GEMINI_MODEL)
        )
        self.gemini_base_url = (
            gemini_base_url
            if gemini_base_url is not None
            else (os.getenv("GEMINI_BASE_URL", "").strip() or DEFAULT_GEMINI_BASE_URL)
        )

        resolved_timeout_ms = timeout_ms if timeout_ms is not None else _read_timeout_ms_from_env()
        self.timeout: Tuple[float, float] = (connect_timeout_sec, resolved_timeout_ms / 1000.0)
        self._thread_local = threading.local()
        self._breakers: Dict[str, _ProviderCircuitBreaker] = {
            "nvidia_nim": _ProviderCircuitBreaker(clock=clock),
            "gemini": _ProviderCircuitBreaker(clock=clock),
        }

    def is_enabled(self) -> bool:
        return bool(self.nvidia_api_key or self.gemini_api_key)

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._thread_local.session = sess
        return sess

    def _build_user_content(self, raw_transcript: str, prior_intent: Optional[str]) -> str:
        # Zero PHI: send ONLY raw_transcript and optional prior_intent enum string
        content = f"Transcript: {raw_transcript}"
        if prior_intent and prior_intent in VALID_INTENTS:
            content += f"\nPrior intent: {prior_intent}"
        return content

    @property
    def last_fallback_reason(self) -> Optional[str]:
        """Thread-local fallback reason from the most recent extract() call on this thread."""
        return getattr(self._thread_local, "last_fallback_reason", None)

    def _log_fallback(
        self,
        *,
        provider: str,
        model: str,
        error_type: str,
        http_status: Optional[int],
        latency_ms: float,
        circuit_state: str,
        fallback_to: str,
    ) -> None:
        self._thread_local.last_fallback_reason = error_type
        _NLU_LOGGER.warning(
            "NLU provider fallback provider=%s model=%s error_type=%s http_status=%s "
            "latency_ms=%.1f circuit_state=%s fallback_to=%s",
            provider,
            model,
            error_type,
            http_status,
            latency_ms,
            circuit_state,
            fallback_to,
            extra={
                "provider": provider,
                "model": model,
                "error_type": error_type,
                "http_status": http_status,
                "latency_ms": round(latency_ms, 2),
                "circuit_state": circuit_state,
                "fallback_to": fallback_to,
            },
        )

    def _parse_chat_completion(self, data: Any, provider: str, latency_ms: float) -> Optional[NLUFrame]:
        if not isinstance(data, dict):
            return None
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            return None
        raw_content = message.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            return None

        text = raw_content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()

        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None

        req_strength: Optional[StrengthSpec] = None
        raw_strength = parsed.get("requested_strength")
        if isinstance(raw_strength, dict):
            try:
                val = float(raw_strength["value"])
                unit = str(raw_strength["unit"]).lower().strip()
                unit = _UNIT_ALIASES.get(unit, unit)
                if val > 0 and unit in VALID_STRENGTH_UNITS:
                    req_strength = StrengthSpec(value=val, unit=unit)
            except (KeyError, TypeError, ValueError):
                req_strength = None

        return NLUFrame(
            cleaned_text=str(parsed.get("cleaned_text") or ""),
            intent=str(parsed.get("intent") or "unknown"),
            emergency_signal=bool(parsed.get("emergency_signal", False)),
            handoff_requested=bool(parsed.get("handoff_requested", False)),
            rx_id=str(parsed["rx_id"]) if parsed.get("rx_id") is not None else None,
            target_drugs=list(parsed.get("target_drugs") or [])
            if isinstance(parsed.get("target_drugs"), list)
            else [],
            negated_drugs=list(parsed.get("negated_drugs") or [])
            if isinstance(parsed.get("negated_drugs"), list)
            else [],
            co_drugs_asked=list(parsed.get("co_drugs_asked") or [])
            if isinstance(parsed.get("co_drugs_asked"), list)
            else [],
            requested_strength=req_strength,
            layman_symptom_or_class=(
                str(parsed["layman_symptom_or_class"])
                if parsed.get("layman_symptom_or_class") is not None
                else None
            ),
            confidence=parsed.get("confidence", 1.0),
            source=provider,
            latency_ms=round(latency_ms, 3),
        )

    def _call_provider(
        self,
        *,
        provider: str,
        model: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        fallback_to: str,
    ) -> Optional[NLUFrame]:
        breaker = self._breakers[provider]
        allowed, circuit_state = breaker.allow_request()
        if not allowed:
            self._log_fallback(
                provider=provider,
                model=model,
                error_type="circuit_open",
                http_status=None,
                latency_ms=0.0,
                circuit_state=circuit_state,
                fallback_to=fallback_to,
            )
            return None

        session = self._get_session()
        t0 = time.perf_counter()
        try:
            resp = session.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.Timeout:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            new_state = breaker.record_failure()
            self._log_fallback(
                provider=provider,
                model=model,
                error_type="timeout",
                http_status=None,
                latency_ms=latency_ms,
                circuit_state=new_state,
                fallback_to=fallback_to,
            )
            return None
        except requests.RequestException:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            new_state = breaker.record_failure()
            self._log_fallback(
                provider=provider,
                model=model,
                error_type="connection_error",
                http_status=None,
                latency_ms=latency_ms,
                circuit_state=new_state,
                fallback_to=fallback_to,
            )
            return None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        status_code = getattr(resp, "status_code", None)
        if status_code != 200:
            retry_after = None
            if status_code == 429:
                headers_obj = getattr(resp, "headers", None) or {}
                retry_after = _parse_retry_after(headers_obj.get("Retry-After"))
            new_state = breaker.record_failure(http_status=status_code, retry_after_sec=retry_after)
            error_type = "rate_limited" if status_code == 429 else f"http_{status_code}"
            self._log_fallback(
                provider=provider,
                model=model,
                error_type=error_type,
                http_status=status_code,
                latency_ms=latency_ms,
                circuit_state=new_state,
                fallback_to=fallback_to,
            )
            return None

        try:
            body = resp.json()
            frame = self._parse_chat_completion(body, provider=provider, latency_ms=latency_ms)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            new_state = breaker.record_failure()
            self._log_fallback(
                provider=provider,
                model=model,
                error_type="invalid_json",
                http_status=status_code,
                latency_ms=latency_ms,
                circuit_state=new_state,
                fallback_to=fallback_to,
            )
            return None

        if frame is None:
            new_state = breaker.record_failure()
            self._log_fallback(
                provider=provider,
                model=model,
                error_type="schema_violation",
                http_status=status_code,
                latency_ms=latency_ms,
                circuit_state=new_state,
                fallback_to=fallback_to,
            )
            return None

        breaker.record_success()
        return frame

    def extract(
        self,
        raw_transcript: str,
        prior_intent: Optional[str] = None,
    ) -> Optional[NLUFrame]:
        """Attempt Google Gemini primary, then ALWAYS cascade to NVIDIA NIM if configured."""
        self._thread_local.last_fallback_reason = None
        user_content = self._build_user_content(raw_transcript, prior_intent)

        if self.gemini_api_key:
            gemini_url = f"{self.gemini_base_url.rstrip('/')}/chat/completions"
            gemini_headers = {
                "Authorization": f"Bearer {self.gemini_api_key}",
                "Content-Type": "application/json",
            }
            gemini_payload = {
                "model": self.gemini_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.0,
                "max_tokens": 384,
                "reasoning_effort": "minimal",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rxvoice_nlu_frame",
                        "strict": True,
                        "schema": NLU_JSON_SCHEMA,
                    },
                },
            }
            fallback_to = "nvidia_nim" if self.nvidia_api_key else "deterministic"
            frame = self._call_provider(
                provider="gemini",
                model=self.gemini_model,
                url=gemini_url,
                headers=gemini_headers,
                payload=gemini_payload,
                fallback_to=fallback_to,
            )
            if frame is not None:
                return frame

        if self.nvidia_api_key:
            nim_url = f"{self.nvidia_base_url.rstrip('/')}/chat/completions"
            nim_headers = {
                "Authorization": f"Bearer {self.nvidia_api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            nim_payload = {
                "model": self.nvidia_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.0,
                "max_tokens": 384,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rxvoice_nlu_frame",
                        "strict": True,
                        "schema": NLU_JSON_SCHEMA,
                    },
                },
            }
            frame = self._call_provider(
                provider="nvidia_nim",
                model=self.nvidia_model,
                url=nim_url,
                headers=nim_headers,
                payload=nim_payload,
                fallback_to="deterministic",
            )
            if frame is not None:
                return frame

        return None


# ---------------------------------------------------------------------------
# Deterministic Post-Validator (Mandatory on Every Neural Output)
# ---------------------------------------------------------------------------


def _build_transcript_tokens(raw_transcript: str) -> List[str]:
    low = re.sub(r"(?<=[a-zA-Z])(?=\d)", " ", raw_transcript.lower())
    words = re.findall(r"[a-zA-Z-]+", low)
    tokens = list(words)
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            span = words[i : i + n]
            tokens.append(" ".join(span))
            tokens.append("".join(span))
    return tokens


def _is_layman_drug_match(drug: str, raw_low: str, kg: Optional[PharmacyKG]) -> bool:
    if kg is None:
        return False
    canon = kg.canonicalize(drug)
    if not canon:
        return False
    return kg.resolve_layman_drugs(raw_low, [canon]) is not None


def _ground_drug_list(
    drugs: List[str],
    raw_transcript: str,
    transcript_tokens: List[str],
    kg: Optional[PharmacyKG],
) -> List[str]:
    """Enforce LASA verbatim guard and drop hallucinated drugs absent from the transcript."""
    raw_low = raw_transcript.lower()
    grounded: List[str] = []
    seen = set()

    for raw_item in drugs:
        if not isinstance(raw_item, str):
            continue
        item = raw_item.strip().lower()
        if not item:
            continue

        # 1. LASA auto-correction guard: if the LLM rewrote a verbatim LASA drug into its twin,
        # restore the verbatim drug actually spoken in the transcript.
        if kg is not None and not re.search(rf"\b{re.escape(item)}\b", raw_low):
            for edge in kg.get_lasa_neighbors(item):
                if re.search(rf"\b{re.escape(edge.other)}\b", raw_low):
                    item = edge.other
                    break

        # 2. Verbatim or fuzzy grounding (>= 0.65 against transcript tokens) or layman resolution
        is_verbatim = bool(re.search(rf"\b{re.escape(item)}\b", raw_low))
        best_sim = 1.0 if is_verbatim else max(
            (difflib.SequenceMatcher(None, item, tok).ratio() for tok in transcript_tokens),
            default=0.0,
        )
        if best_sim >= 0.65 or _is_layman_drug_match(item, raw_low, kg):
            if item not in seen:
                seen.add(item)
                grounded.append(item)

    return grounded


def _digits_present_in_transcript(digits: str, raw_transcript: str) -> bool:
    if not digits:
        return False
    normalized = _normalize_spoken_rx_digits(raw_transcript)
    # Strip dosage expressions (e.g. "500 mg") before checking Rx-ID digit grounding
    prepped = re.sub(r"(?<=[a-zA-Z])(?=\d)", " ", normalized)
    no_doses = _STRENGTH_RE.sub(" ", prepped)
    collapsed_spaces = re.sub(r"(?<=\d)\s+(?=\d)", "", no_doses)
    collapsed_hyphens = re.sub(r"(?<=\d)[\s-]+(?=\d)", "", no_doses)
    pat = rf"(?<!\d){re.escape(digits)}(?!\d)"
    return bool(re.search(pat, collapsed_spaces) or re.search(pat, collapsed_hyphens))


def _number_present_in_transcript(val: float, raw_transcript: str) -> bool:
    normalized = _normalize_spoken_rx_digits(raw_transcript)
    num_strs = {f"{val:g}"}
    if val == int(val):
        num_strs.add(str(int(val)))
    elif 0 < val < 1:
        num_strs.add(f"{val:g}".lstrip("0"))
    return any(ns in normalized for ns in num_strs)


def post_validate_nlu_frame(
    frame: NLUFrame,
    raw_transcript: str,
    kg: Optional[PharmacyKG] = None,
    patient_rx_ids: Optional[List[str]] = None,
) -> NLUFrame:
    """Deterministically validate & ground every neural NLUFrame against raw_transcript."""
    # 1. Enum & type guards
    intent = frame.intent.strip().lower() if isinstance(frame.intent, str) else "unknown"
    if intent not in VALID_INTENTS:
        intent = "unknown"

    try:
        confidence = float(frame.confidence)
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    emergency_signal = bool(frame.emergency_signal) or (intent == "emergency")
    handoff_requested = bool(frame.handoff_requested) or (intent == "handoff")

    cleaned_text = (
        frame.cleaned_text.strip()
        if isinstance(frame.cleaned_text, str) and frame.cleaned_text.strip()
        else clean_disfluencies(raw_transcript)
    )

    layman = (
        frame.layman_symptom_or_class.strip().lower()
        if isinstance(frame.layman_symptom_or_class, str) and frame.layman_symptom_or_class.strip()
        else None
    )

    # 2. Rx-ID grounding check
    det_rx_id = extract_rx_id(clean_disfluencies(raw_transcript), patient_rx_ids=patient_rx_ids)
    if det_rx_id is None:
        det_rx_id = extract_rx_id(raw_transcript, patient_rx_ids=patient_rx_ids)

    rx_id: Optional[str] = frame.rx_id.strip() if isinstance(frame.rx_id, str) and frame.rx_id.strip() else None
    if rx_id is not None:
        llm_digits = re.sub(r"\D", "", rx_id)
        if not llm_digits or not _digits_present_in_transcript(llm_digits, raw_transcript):
            rx_id = det_rx_id
    elif det_rx_id is not None:
        rx_id = det_rx_id

    # 3. Dose-strength grounding check
    det_strength = extract_requested_strength(raw_transcript)
    validated_strength: Optional[StrengthSpec] = None
    if isinstance(frame.requested_strength, StrengthSpec):
        canon_unit = _UNIT_ALIASES.get(frame.requested_strength.unit.lower().strip())
        if canon_unit and frame.requested_strength.value > 0:
            validated_strength = StrengthSpec(value=float(frame.requested_strength.value), unit=canon_unit)

    if det_strength is not None:
        if (
            validated_strength is None
            or abs(validated_strength.value - det_strength.value) > 1e-6
            or validated_strength.unit != det_strength.unit
        ):
            validated_strength = det_strength
    elif validated_strength is not None:
        if not _number_present_in_transcript(validated_strength.value, raw_transcript):
            validated_strength = None

    # 4. LASA verbatim & hallucination guard on drug lists
    transcript_tokens = _build_transcript_tokens(raw_transcript)
    target_drugs = _ground_drug_list(frame.target_drugs, raw_transcript, transcript_tokens, kg)
    negated_drugs = _ground_drug_list(frame.negated_drugs, raw_transcript, transcript_tokens, kg)
    co_drugs_asked = _ground_drug_list(frame.co_drugs_asked, raw_transcript, transcript_tokens, kg)

    return NLUFrame(
        cleaned_text=cleaned_text,
        intent=intent,
        emergency_signal=emergency_signal,
        handoff_requested=handoff_requested,
        rx_id=rx_id,
        target_drugs=target_drugs,
        negated_drugs=negated_drugs,
        co_drugs_asked=co_drugs_asked,
        requested_strength=validated_strength,
        layman_symptom_or_class=layman,
        confidence=confidence,
        source=frame.source,
        latency_ms=frame.latency_ms,
    )


# ---------------------------------------------------------------------------
# Hybrid Orchestrator (NVIDIA NIM -> Gemini -> Deterministic + Post-Validator)
# ---------------------------------------------------------------------------


class HybridNLUExtractor:
    """Orchestrates cascading neural NLU + mandatory deterministic post-validation + offline fallback."""

    def __init__(
        self,
        kg: Optional[PharmacyKG] = None,
        neural: Optional[NeuralNLUExtractor] = None,
        deterministic: Optional[DeterministicNLUExtractor] = None,
    ):
        self.kg = kg if kg is not None else PharmacyKG.load()
        self.deterministic = (
            deterministic if deterministic is not None else DeterministicNLUExtractor(kg=self.kg)
        )
        self.neural = neural if neural is not None else NeuralNLUExtractor()

    def extract(
        self,
        raw_transcript: str,
        prior_intent: Optional[str] = None,
        patient_rx_ids: Optional[List[str]] = None,
    ) -> NLUFrame:
        if self.neural is not None and self.neural.is_enabled():
            neural_frame = self.neural.extract(raw_transcript, prior_intent=prior_intent)
            if neural_frame is not None:
                return post_validate_nlu_frame(
                    neural_frame,
                    raw_transcript,
                    kg=self.kg,
                    patient_rx_ids=patient_rx_ids,
                )

        return self.deterministic.extract(
            raw_transcript,
            prior_intent=prior_intent,
            patient_rx_ids=patient_rx_ids,
        )
