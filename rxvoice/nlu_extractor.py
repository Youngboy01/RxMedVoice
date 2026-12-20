"""
nlu_extractor.py
Pluggable, schema-constrained, zero-PHI NLU extractor for RxVoice.

Cascading extraction chain:
  1. Google Gemini (gemini-3.5-flash-lite) primary with per-thread keep-alive Session
  2. NVIDIA NIM (nvidia/nemotron-3.5-bolt-e4b) secondary fallback
  3. Hardened DeterministicNLUExtractor (< 10 ms offline/CI fallback)
All neural outputs pass through deterministic post_validate_nlu_frame() with
Quote-Verified Substring Span grounding and monotonic reconciliation before
reaching clinical safety gates. Zero patient PHI is ever sent externally or logged.
"""

from __future__ import annotations

import difflib
import email.utils
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple, Union

import requests

from .knowledge_graph import PharmacyKG, _phonetic_key, poca_similarity

_NLU_LOGGER = logging.getLogger("rxvoice.nlu")

PROVIDER_CASCADE_ORDER: Tuple[str, ...] = ("gemini", "nvidia_nim")

VALID_INTENTS: FrozenSet[str] = frozenset({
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

VALID_ESCALATION_ROUTES: FrozenSet[str] = frozenset({
    "none",
    "emergency_911",
    "emergency_988",
    "emergency_poison_control",
    "pharmacist_handoff",
})

VALID_STRENGTH_UNITS: FrozenSet[str] = frozenset({"mg", "mcg", "g", "ml", "l", "iu", "u", "meq", "%"})
VALID_DATA_BOUNDARIES: FrozenSet[str] = frozenset({"local", "in_vpc", "baa_zdr", "public_cloud"})

_UNIT_ALIASES: Dict[str, str] = {
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "mcg": "mcg",
    "ug": "mcg",
    "µg": "mcg",
    "μg": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "ml": "ml",
    "cc": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "l": "l",
    "liter": "l",
    "liters": "l",
    "iu": "iu",
    "unit": "u",
    "units": "u",
    "u": "u",
    "meq": "meq",
    "%": "%",
    "percent": "%",
}

_UNIT_DIM: Dict[str, str] = {
    "mg": "MASS",
    "mcg": "MASS",
    "g": "MASS",
    "ml": "VOLUME",
    "l": "VOLUME",
    "iu": "ACTIVITY",
    "u": "ACTIVITY",
    "meq": "EQUIV",
    "%": "PERCENT",
    "hr": "TIME",
    "h": "TIME",
    "hour": "TIME",
    "hours": "TIME",
    "day": "TIME",
    "days": "TIME",
    "min": "TIME",
    "minute": "TIME",
    "minutes": "TIME",
}

_MASS_TO_MCG: Dict[str, int] = {
    "g": 1_000_000,
    "mg": 1_000,
    "mcg": 1,
}

_VOL_TO_ML: Dict[str, int] = {
    "l": 1_000,
    "ml": 1,
}

DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_CONNECT_TIMEOUT_SEC = 0.4
DEFAULT_READ_TIMEOUT_MS = 1800
DEFAULT_TOTAL_BUDGET_MS = 2600
DEFAULT_MAX_TOKENS = 384
DEFAULT_MAX_INPUT_CHARS = 1000
DEFAULT_MAX_RESPONSE_BYTES = 65536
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
    '6. Set emergency_signal=true and clinical_escalation for ANY implicit or '
    'metaphorical medical emergency (e.g. "elephant on my chest", "everything going dark").\n'
    "7. Output ONLY valid JSON matching the schema."
)

NLU_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "cleaned_text": {"type": "string"},
        "intent": {"type": "string", "enum": sorted(VALID_INTENTS)},
        "clinical_escalation": {"type": "string", "enum": sorted(VALID_ESCALATION_ROUTES)},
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


@dataclass(frozen=True)
class ScalarQty:
    value: Fraction
    unit: str
    dim: str


@dataclass(frozen=True)
class RatioQty:
    num: ScalarQty
    den: ScalarQty


@dataclass(frozen=True)
class ComboQty:
    parts: Tuple[ScalarQty, ...]


@dataclass(frozen=True)
class InvalidOrAmbiguousQty:
    raw: str
    reason: str


QuantityExpr = Union[ScalarQty, RatioQty, ComboQty, InvalidOrAmbiguousQty]


@dataclass(frozen=True)
class DrugMention:
    surface: str
    canonical: str
    kind: str  # "exact_formulary" | "warning_only_lasa" | "fuzzy_formulary" | "ambiguous_lasa" | "oov_candidate"
    start: int
    end: int
    candidates: Tuple[str, ...] = ()


@dataclass
class NLUFrame:
    cleaned_text: str
    intent: str  # Must be in VALID_INTENTS
    emergency_signal: bool = False  # True for implicit/metaphorical emergencies
    handoff_requested: bool = False  # True for explicit/implicit pharmacist transfer
    rx_id: Optional[str] = None  # e.g. "RX-4092"
    target_drugs: List[str] = field(default_factory=list)  # Verbatim/canonical target strings
    negated_drugs: List[str] = field(default_factory=list)  # Drugs explicitly excluded
    co_drugs_asked: List[str] = field(default_factory=list)  # Second drug in interaction queries
    requested_strength: Optional[StrengthSpec] = None  # e.g. StrengthSpec(2.5, "mg")
    layman_symptom_or_class: Optional[str] = None  # e.g. "blood thinner"
    confidence: float = 1.0  # 0.0 to 1.0
    source: str = "deterministic"  # "nvidia_nim" | "gemini" | "deterministic"
    latency_ms: float = 0.0
    clinical_escalation: str = "none"
    raw_drug_mentions: List[str] = field(default_factory=list)
    all_rx_ids: List[str] = field(default_factory=list)
    drug_mentions: List[DrugMention] = field(default_factory=list)
    quantity_exprs: List[QuantityExpr] = field(default_factory=list)
    has_invalid_quantity: bool = False
    preemption_flags: List[str] = field(default_factory=list)
    reported_allergy_or_reaction: bool = False
    form_role: str = "none"
    uncertain: bool = False
    original: str = ""
    inquiry_only: bool = False
    request_words: Optional[str] = None
    product_count: int = 0
    schedule_hint: str = ""
    indication_hint: str = ""
    speaker_mismatch: bool = False


# ---------------------------------------------------------------------------
# Hardened Deterministic NLU Primitives
# ---------------------------------------------------------------------------

_POLITE_IDIOM_RE = re.compile(
    r"[,\.\s]*\b(?:sorry\s+to\s+bother(?:\s+you)?|sorry\s+about\s+that|excuse\s+me)\b[\.\?!]*",
    flags=re.IGNORECASE,
)
_NON_CONTENT_TAIL_RE = re.compile(
    r"^(?:to\s+bother(?:\s+you)?|about\s+that|please|thanks|thank\s+you|"
    r"that'?s\s+(?:all|it)|nothing\s+else|i'?m\s+(?:good|fine|all\s+set))[\.\?!\s]*$",
    flags=re.IGNORECASE,
)

# Bug #8 + live ASR self-repair hardening:
# - Restrict "make it" to explicit repair frames ("no/wait/sorry, make it").
# - Restrict ", actually" so it does NOT wipe when followed by a copula/auxiliary verb.
# - Handle ASR homophone "weight" for "wait" ("weight. No,", "weight, no") and
#   sentence-boundary negation pivots ("[.?!] no, <replacement>").
_EDIT_MARKER_RE = re.compile(
    r"(?:\?\s*\bno\b(?![,\s]+(?:wait|weight|make\s+(?:it|that)|scratch\s+that|i\s+meant?)\b)"
    r"|[\.\!]\s*\bno(?=,\s*\S)(?![,\s]+(?:wait|weight|make\s+(?:it|that)|scratch\s+that|i\s+meant?)\b)"
    r"|\b(?:wait[,\.\?!\s]+no|"
    r"weight(?:[,\.\?!]+\s*no|\s+no(?=[,\.\?!;—–-]))|"
    r"no[,\.\?!\s]+wait|scratch\s+that|make\s+that|"
    r"(?:no|wait|weight|sorry),?\s+make\s+it|"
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

# C13: Non-Rx prefixes (never treated as Rx IDs)
_NON_RX_ID_PREFIXES: FrozenSet[str] = frozenset({
    "omega", "covid", "sars", "vitamin", "coq", "type", "stage", "grade",
    "class", "phase", "step", "tier", "group", "table", "level", "zip",
    "ssn", "apt", "suite", "box", "po", "room", "ext", "fax", "tel", "age", "year",
})

_DOSE_UNIT_LOOKAHEAD = (
    r"(?:\s*(?:mg|mcg|ug|µg|μg|g|ml|l|iu|meq|%|milligrams?|micrograms?|grams?|milliliters?|liters?|percent)\b)"
)

# C9: Quantity / Concentration CFG Lexicon & Patterns
_NUMBER_WORD_ONES: Dict[str, int] = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_NUMBER_WORD_TEENS: Dict[str, int] = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_NUMBER_WORD_TENS: Dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_FRACTION_WORDS: Dict[str, Fraction] = {
    "half": Fraction(1, 2),
    "quarter": Fraction(1, 4),
    "fourth": Fraction(1, 4),
    "third": Fraction(1, 3),
}

_UNIT_TOKEN_RE = re.compile(
    r"(?:mg|mcg|ug|µg|μg|milligrams?|micrograms?|milliliters?|ml|cc|liters?|l|grams?|g|iu|meq|units?|%)",
    re.IGNORECASE,
)
_RATE_DENOM_UNIT_MAP: Dict[str, Tuple[str, str]] = {
    "ml": ("ml", "VOLUME"),
    "cc": ("ml", "VOLUME"),
    "milliliter": ("ml", "VOLUME"),
    "milliliters": ("ml", "VOLUME"),
    "l": ("l", "VOLUME"),
    "liter": ("l", "VOLUME"),
    "liters": ("l", "VOLUME"),
    "hr": ("hr", "TIME"),
    "h": ("hr", "TIME"),
    "hour": ("hr", "TIME"),
    "hours": ("hr", "TIME"),
    "day": ("day", "TIME"),
    "days": ("day", "TIME"),
    "min": ("min", "TIME"),
    "minute": ("min", "TIME"),
    "minutes": ("min", "TIME"),
}

_CERTAINTY_PERCENT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent)\s+(?:sure|certain|positive|confident)\b",
    re.IGNORECASE,
)
_NON_ASCII_DIGIT_NEAR_UNIT_RE = re.compile(
    r"[^\x00-\x7f]+\s*(?:mg|mcg|ug|µg|μg|g|ml|iu|meq|milligrams?|micrograms?|grams?|milliliters?|%)\b",
    re.IGNORECASE,
)
_WEIGHT_BSA_DOSE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?|\B\.\d+)\s*(?:mg|mcg|ug|g|iu|meq)\s*(?:/|per)\s*(?:kg|m2|m\^2|lb|lbs)\b",
    re.IGNORECASE,
)
_BAD_NUMERIC_UNIT_RE = re.compile(
    r"(?:[-~]\s*\d+(?:\.\d+)?|\b(?:nan|inf)\b|\b\d+,\d{1,2}\b|\b0(?:\.0+)?)\s*"
    r"(?:mg|mcg|ug|µg|μg|ml|iu|meq|milligrams?|micrograms?|milliliters?)\b",
    re.IGNORECASE,
)
_NON_UNIT_G_GUARD_RE = re.compile(r"\b\d+(?:\.\d+)?\s+g\s+(?:reasons?|things?|ideas?)\b", re.IGNORECASE)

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

# Everyday English words that must not be fused into phantom drug names or extracted as OOV drugs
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

# Clinically interacting dietary, herbal, beverage, and supplement substances
# that must remain extractable as OOV co-substances for C12 interaction checks.
_CLINICAL_INTERACTION_SUBSTANCES: FrozenSet[str] = frozenset({
    "alcohol", "ethanol", "beer", "wine", "liquor", "whiskey", "vodka", "rum", "gin",
    "juice", "garlic", "ginger", "ginseng", "turmeric", "echinacea", "valerian", "kava",
    "dairy", "milk", "yogurt", "cheese", "chocolate", "cocoa", "banana", "bananas",
    "orange", "oranges", "grapefruit", "pomelo", "cranberry", "pomegranate", "licorice",
    "fruit", "salt", "tea", "coffee", "caffeine", "nicotine", "honey",
    "iron", "zinc", "magnesium", "calcium", "potassium", "kale", "spinach",
    "broccoli", "cabbage", "chard", "soy", "tofu", "kelp",
    "cbd", "thc", "tums", "advil", "aleve", "pepto", "melatonin",
    "antacid", "antacids", "nsaid", "nsaids", "multivitamin", "prenatal",
    "probiotic", "probiotics", "charcoal", "fiber",
})

_INTERACTION_BEVERAGE_HEADS: FrozenSet[str] = frozenset({
    "juice", "tea", "coffee", "milk", "wine", "beer", "cider", "soda",
})

_INTERACTION_MODIFIER_STOPWORDS: FrozenSet[str] = frozenset({
    "a", "an", "the", "my", "your", "our", "his", "her", "its", "their",
    "this", "that", "these", "those", "some", "any", "more", "much", "many",
    "no", "not", "all", "one", "two", "with", "from", "into", "onto", "for",
    "of", "in", "on", "at", "by", "to", "and", "or", "but", "have", "had",
    "has", "drink", "drank", "drinking", "eat", "ate", "eating", "take",
    "took", "taking", "want", "need", "like", "love", "make", "made",
    "good", "bad", "glass", "cup", "bottle", "can", "fresh", "raw", "dark",
    "aged", "dried", "little", "bit", "hot", "cold", "iced", "warm", "plain",
    "strong", "light", "heavy", "organic", "pure", "sweet", "bitter", "whole",
    "skim", "small", "large", "medium", "extra", "couple", "few",
    "avoid", "avoiding", "avoided", "skip", "use", "using",
    "does", "do", "did", "could", "will", "would", "should",
    "is", "are", "am", "was", "were", "may", "might", "must",
    "mix", "combine", "if", "when", "while", "i",
})

# Extended stopset for Pass 4 OOV extraction & NP head-noun guard
_OOV_NON_DRUG_WORDS: FrozenSet[str] = (
    _COMMON_ENGLISH_WORDS
    | frozenset({
    "breakfast", "dinner", "supper", "snack", "empty", "stomach", "chest", "throat",
    "breath", "breathing", "allergy", "allergies", "allergic", "reaction", "rash",
    "hives", "swelling", "dizzy", "sick", "nauseous", "headache", "reason", "reasons",
    "question", "questions", "policy", "price", "cost", "insurance", "copay",
    "delivery", "deliver", "script", "rx", "dosage", "dose", "doses", "strength",
    "bottle", "bottles", "glass", "glasses", "serving", "servings", "slice", "slices", "piece", "pieces", "couple", "scripts", "walgreens", "cvs", "walmart",
    "costco", "rite", "aid", "dr", "mr", "mrs", "ms", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
    "march", "april", "june", "july", "august", "september", "october", "november",
    "december", "road", "trip", "weekend", "anything", "something", "nothing", "everything",
    "someone", "anyone", "everyone", "myself", "yourself", "herself", "himself",
    "heavy", "cold", "warm", "hot", "local", "expired", "green", "black", "white",
    "red", "blue", "big", "small", "little", "early", "late", "first", "second",
    "fresh", "raw", "dark", "aged", "dried", "iced", "plain", "strong", "light",
    "organic", "pure", "sweet", "bitter", "whole", "skim", "medium", "extra",
    "spicy", "salty", "sour", "crushed", "cooked", "fried", "frozen", "bit",
    "third", "once", "twice", "daily", "weekly", "monthly", "actually", "literally",
    "seriously", "honestly", "basically", "generally", "usually", "normally",
    "endocrinologist", "cardiologist", "physician", "nurse", "pharmacist", "provider",
    "prescriber", "husband", "wife", "child", "son", "daughter", "mom", "dad",
    "mg", "mcg", "ug", "ml", "iu", "meq", "percent", "gram", "grams", "milligram",
    "milligrams", "microgram", "micrograms", "milliliter", "milliliters", "liter", "liters",
    "blood", "thinner", "pressure", "sugar", "cholesterol", "thyroid", "heart",
    "infection", "antibiotic", "painkiller",
    # Common vitals, physical nouns, & everyday conversation words
    "weight", "height", "pulse", "temperature", "temp", "fever", "chills", "sleep",
    "sleepy", "tired", "fatigue", "drowsy", "weak", "weakness", "numbness", "tingling",
    "bleeding", "bruising", "cough", "sore", "itch", "itchy", "nausea", "vomiting",
    "diarrhea", "constipation", "heartburn", "cramp", "cramps", "ache", "aches",
    "vision", "blurry", "blurred", "eyes", "ears", "nose", "mouth", "tongue", "lips",
    "face", "head", "neck", "arms", "legs", "hands", "feet", "skin", "knees",
    "shoulder", "ankle", "body", "muscle", "muscles", "joint", "joints",
    "orders", "package", "mail", "office", "store", "counter", "window", "line",
    "card", "credit", "debit", "cash", "address", "street", "zipcode", "date",
    "birth", "birthday", "month", "months", "year", "years", "hour", "hours",
    "minute", "minutes", "weeks", "evening", "afternoon", "noon", "midnight",
    "bedtime", "bath", "shower", "walk", "drive", "travel", "flight", "vacation",
    "holiday", "family", "friend", "friends", "neighbor", "person", "people",
    "stuff", "things", "issue", "issues", "problem", "problems", "trouble",
    "answer", "message", "voicemail", "email", "note", "notes", "list", "form",
    "paper", "paperwork", "receipt", "label", "pack", "case", "supply", "supplies",
    "sample", "samples", "brand", "generic", "version", "type", "kind", "sort",
    "part", "half", "quarter", "whole", "extra", "normal", "regular", "standard",
    "original", "previous", "current", "recent", "future", "change", "changes",
    "update", "switch", "mistake", "error", "accident", "rush", "hurry", "care",
    "careful", "safe", "safety", "risk", "benefit", "effect", "effects", "side",
    "symptom", "symptoms", "condition", "disease", "illness", "injury", "surgery",
    "hospital", "clinic", "emergency", "urgent", "appointment", "visit", "checkup",
    "test", "tests", "labs", "result", "results", "scan", "record", "records",
    "chart", "history", "profile", "account", "member", "patient", "customer",
    "caller", "agent", "representative", "manager", "staff", "team",
    "everybody", "nobody", "somebody", "soda",
    "bread", "toast", "apple", "butter", "pepper", "spice", "candy",
    "cream", "soup", "salad", "chicken", "beef", "pork", "meat",
    "pasta", "cereal", "oatmeal", "eggs", "nuts", "peanut", "peanuts", "shellfish",
    "gluten", "lactose", "pollen", "dust", "mold", "smoke", "sunlight",
    "available", "covered", "approved", "denied", "delayed", "missing", "broken",
    "opened", "closed", "enough", "already", "almost", "maybe", "perhaps",
    "probably", "definitely", "certainly", "obviously", "clearly", "simply",
    "either", "neither", "whether", "though", "although", "because", "unless",
    "until", "instead", "rather", "however", "besides", "anyway", "anyhow",
    "excuse", "pardon", "believe", "guess", "suppose", "remember", "forget",
    "forgot", "understand", "explain", "confirm", "verify", "checked", "needed",
    "wanted", "called", "asked", "tried", "started", "finished", "changed",
    "switched", "moved", "picked", "dropped", "missed", "lost", "found", "heard",
    "listen", "speak", "spoke", "written", "wrote", "shown", "given", "taken",
    "bought", "paid", "spent", "saved", "kept", "held", "sent", "received",
    "delivered", "shipped", "filled", "refilled", "renewed", "prescribed",
    "ordered", "cancelled", "canceled", "transferred", "complained", "capsule",
    "capsules",
    })
) - _CLINICAL_INTERACTION_SUBSTANCES

_NP_HEAD_NOUN_GUARD: FrozenSet[str] = frozenset({
    "meal", "meals", "water", "food",
    "pharmacy", "prescription", "prescriptions", "script", "bottle", "reason",
    "reasons", "week", "day", "time", "night", "morning", "hand", "stomach",
    "trip", "road", "lane", "street", "avenue", "city", "hospital", "clinic",
    "doctor", "visit", "bill", "nurse", "pain", "pressure", "sugar", "allergy",
    "weight", "loss", "gain", "level", "levels", "count", "test", "tests",
    "order", "orders",
})

# Tokens that must not sit on the boundary (first/last) of a multi-word drug split,
# excluding legitimate 1-char/2-char drug syllable fragments ("a", "o", "i", "am", "an", "as", "at", "in", "on", "or", "all", "one", "well", "done").
_NGRAM_BOUNDARY_STOPWORDS: FrozenSet[str] = (
    _OOV_NON_DRUG_WORDS
    - frozenset({"a", "i", "o", "am", "an", "as", "at", "in", "on", "or", "all", "one", "well", "done"})
)

# Tokens that must never appear anywhere inside a multi-word drug split (even internally).
_NGRAM_INTERNAL_STOPWORDS: FrozenSet[str] = frozenset({
    "and", "but", "nor", "yet", "the", "my", "your", "our", "his", "her", "its",
    "their", "this", "that", "these", "those", "you", "we", "they", "with", "from",
    "into", "onto", "about", "wait", "weight", "sorry", "actually", "refill",
    "refills", "renew", "check", "take", "taking", "took", "need", "want", "stop",
    "stopped", "cancel", "transfer", "mg", "mcg", "ug", "ml", "iu", "meq",
    "milligram", "milligrams", "microgram", "micrograms", "milliliter", "milliliters",
    "tablet", "tablets", "pill", "pills", "capsule", "capsules", "dose", "doses",
    "dosage", "prescription", "prescriptions", "script", "scripts",
})

_WHO_INN_STEM_RE = re.compile(
    r"^[a-z]{4,}(?:pril|statin|sartan|olol|prazole|cillin|mycin|dipine|zepam|"
    r"triptan|gliptin|tinib|zumab|xaban|pram|afil|lukast|setron|cycline|"
    r"conazole|floxacin|barbital|caine|thiazide)$",
    re.IGNORECASE,
)

# Spoken allergy / adverse reaction disclosure cue (C11)
_SPOKEN_REACTION_RE = re.compile(
    r"\ballergic\s+to\b|"
    r"\b(?:i\s+am|i'?m|got|had|having|experiencing|broke\s+out(?:\s+in)?|break(?:s|ing)?\s+out(?:\s+in)?|developed|developing)\s+"
    r"(?:(?:a|an|the|some|severe|bad|mild)\s+){0,2}"
    r"(?:allergic\s+(?:to|reaction)|hives|rash|itch(?:y|ing)|swelling|swollen|puffy|anaphylaxis)\b|"
    r"\b(?:have|has|had|having|got|developed|developing|history\s+of|known)\s+"
    r"(?:an?\s+)?(?:(?!no\b|not\b|any\b|without\b)[a-z-]+\s+){0,2}"
    r"(?:allerg(?:y|ies)|allergic\s+reaction)\b|"
    r"\b(?:had|having|got|experienced|experiencing|reported)\s+"
    r"(?:(?:a|an|the|my)\s+)?(?:(?!no\b|not\b|any\b|without\b)[a-z-]+\s+){0,2}"
    r"reaction\b|"
    r"\b(?:my|his|her|their)\s+(?:(?!no\b|not\b|any\b|without\b)[a-z-]+\s+){0,2}"
    r"(?:allerg(?:y|ies)|allergic\s+reaction)\b|"
    r"\b(?:because\s+of|due\s+to|from|caused?|causes?|causing|triggered?|triggers?)\s+"
    r"(?:(?:me|him|her|them|us)\s+)?"
    r"(?:(?:a|an|the|my|severe|bad|mild|some)\s+){0,2}"
    r"(?:hives|rash|itch(?:y|ing)|swelling|swollen|anaphylaxis|allerg(?:y|ies)|allergic\s+reaction)\b|"
    r"\b(?:make|makes|made|making)\s+(?:my|me|his|her|their|him|them)\s+(?:face|lip|lips|throat|tongue|skin|eyes?)?\s*"
    r"(?:puff\s+up|swell(?:\s+up)?|itch(?:y)?|break\s+out(?:\s+in\s+(?:a\s+)?(?:hives|rash))?|dizzy|sick|nauseous|rash|hives|swelling)\b|"
    r"\b(?:give|gives|gave|giving)\s+me\s+(?:(?:a|an|the|some|severe|bad|mild)\s+)?(?:rash|hives|itch(?:y|ing)|swelling|allergic\s+reaction)\b|"
    r"\bi'?m\s+allergic\b|\bi\s+am\s+allergic\b",
    re.IGNORECASE,
)

# Pre-verb negation cue checked immediately before each _SPOKEN_REACTION_RE match
# within the same clause (so "I don't have an allergy to apixaban" or
# "I never had a reaction to apixaban" are not treated as disclosures, while
# "I can't take apixaban because of hives" remains a disclosure).
_PRE_REACTION_NEG_RE = re.compile(
    r"\b(?:don'?t|do\s+not|doesn'?t|does\s+not|didn'?t|did\s+not|"
    r"haven'?t|have\s+not|hasn'?t|has\s+not|hadn'?t|had\s+not|"
    r"won'?t|will\s+not|wouldn'?t|would\s+not|can'?t|cannot|"
    r"never|not|no|without|neither|nor|zero|deny|denied|denies|free\s+of)\s+"
    r"(?:(?:ever|really|actually|even|yet|been|have|has|had|got|any|a|an|the)\s+){0,3}$",
    re.IGNORECASE,
)

# Double-negative construction ("can't/cannot/couldn't ... without <reaction>")
# indicates a positive adverse reaction disclosure rather than a negation.
_DOUBLE_NEG_WITHOUT_RE = re.compile(
    r"\b(?:can'?t|cannot|couldn'?t|could\s+not|unable\s+to)\b[^.!?;,]{0,60}\bwithout\s+"
    r"(?:(?:ever|really|actually|even|having|getting|any|a|an|the)\s+){0,3}$",
    re.IGNORECASE,
)

_DOUBLE_NEG_REACTION_RE = re.compile(
    r"\b(?:can'?t|cannot|couldn'?t|could\s+not|unable\s+to)\b[^.!?;,]{0,60}\bwithout\s+"
    r"(?:(?:ever|really|actually|even|having|getting|any|a|an|the|severe|bad|mild)\s+){0,3}"
    r"(?:hives|rash|itch(?:y|ing)|swelling|swollen|puffy|anaphylaxis|allerg(?:y|ies)|allergic\s+reaction|reaction)\b",
    re.IGNORECASE,
)


def has_spoken_reaction_disclosure(text: str) -> bool:
    """Return True if text contains a non-negated spoken allergy or adverse reaction disclosure."""
    if not text:
        return False
    if _DOUBLE_NEG_REACTION_RE.search(text):
        return True
    for m in _SPOKEN_REACTION_RE.finditer(text):
        prefix = text[: m.start()]
        # Restrict negation scope to the current clause
        clause_start = max(prefix.rfind("."), prefix.rfind("!"), prefix.rfind("?"), prefix.rfind(";"), prefix.rfind(","))
        local_prefix = prefix[clause_start + 1 :] if clause_start != -1 else prefix
        neg_m = _PRE_REACTION_NEG_RE.search(local_prefix)
        if neg_m:
            # Discourse-marker "No I'm allergic..." is a positive disclosure, not negation
            if re.match(r"^(?:i'?m|i\s+am)\s+", m.group(0), re.IGNORECASE) and re.fullmatch(
                r"\s*no\s+", neg_m.group(0), re.IGNORECASE
            ):
                return True
            # Double-negative "can't/cannot/couldn't ... without <reaction>" is a positive disclosure
            if _DOUBLE_NEG_WITHOUT_RE.search(local_prefix):
                return True
            continue
        return True
    return False


def clean_disfluencies(transcript: str) -> str:
    """Strip fillers, partial-word cutoffs, rough-copy repetitions, and resolve Shriberg self-repairs."""
    if not transcript:
        return ""
    text = transcript.strip()
    # 1. Remove polite idioms so "sorry to bother you" never triggers a self-repair wipe
    text = _POLITE_IDIOM_RE.sub(" ", text)
    # 2. Remove filler words (NEVER strip "er" — preserves "Metformin ER" / "oxycodone ER", C8!)
    text = re.sub(r"\b(um+|uh+|ah+)\b", "", text, flags=re.IGNORECASE)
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
        # For an explicit scalar-to-scalar edit, replace only the prior quantity.
        before = text[:matches[-1].start()].rstrip(" ,;")
        replacement = _QTY_SEQ_RE.fullmatch(corrected_tail.rstrip(".!?"))
        if replacement and replacement["u1"] and not replacement["u2"] and len(matches)==1:
            prior = [m for m in _QTY_SEQ_RE.finditer(before) if m["u1"]]
            if len(prior)==1 and prior[0].end()==len(before) and not prior[0]["u2"] and (
                    _canon_unit_and_dim(prior[0]["u1"]) == _canon_unit_and_dim(replacement["u1"])):
                return before[:prior[0].start()] + corrected_tail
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


# Identifier grammar is separate from cardinal doses. Retain every digit,
# including leading zeroes. Never complete an identifier from a chart.
_RX_ANCHOR = re.compile(
    r"\b(?:(?:r|are|our)[\s,.-]*(?:x|ex)|(?:prescription|script)(?:\s+number)?|refill\s+number)"
    r"(?![a-z])(?:\s+(?:number|no\.?|dash|hyphen))?[\s,:#-]*", re.I)
_REPEAT_DIGIT = re.compile(
    r"\b(double|triple)\s+(" + "|".join(_SPOKEN_DIGITS) + r"|[0-9])\b", re.I)


def expand_identifier_repetitions(text):
    """Expand only within an anchored sequence, never 'double my dose'."""
    def expand(m):
        word = m[2].lower()
        return _SPOKEN_DIGITS.get(word, word) * (2 if m[1].lower() == "double" else 3)

    pattern = r"(?:(?:double|triple)\s+)?(?:" + "|".join(_SPOKEN_DIGITS) + r"|[0-9]+)\b"
    run = re.compile(r"(?:" + pattern + r"[\s,-]*)+", re.I)
    parts, pos = [], 0
    for anchor in _RX_ANCHOR.finditer(text):
        seq = run.match(text, anchor.end())
        if seq:
            parts.extend((text[pos:seq.start()], _REPEAT_DIGIT.sub(expand, seq.group())))
            pos = seq.end()
    return "".join(parts) + text[pos:]


def unresolved_identifier(text, profile_ids):
    """A partial/ambiguous number must not disappear behind a valid medication name."""
    normalized = _normalize_spoken_rx_digits(text)
    suffixes = [code.rsplit("-", 1)[-1] for code in profile_ids]
    for anchor in _RX_ANCHOR.finditer(normalized):
        tail = normalized[anchor.end():]
        run = re.match(r"[0-9]+(?:[\s,-]+[0-9]+)*", tail)
        if not run:
            continue
        rest = tail[run.end():]
        decimal_dose = re.match(r"(?:\.\d+|\s+point\s+(?:\d+\s*)+)" + _DOSE_UNIT_LOOKAHEAD, rest, re.I)
        if decimal_dose and re.search(r"[\s,-]", run.group()):
            # A separated decimal followed by a unit is a dose. Never trim a decimal ID.
            rest = rest[decimal_dose.end():]
        if re.match(r"(?:\.\d|\s+(?:point|dot|double|triple)\b)", rest, re.I):
            return True
        digits = re.sub(r"\D", "", run.group())
        if decimal_dose or re.match(_DOSE_UNIT_LOOKAHEAD, rest, re.I):
            # A separated final quantity belongs to the unit, not the identifier.
            parts = re.split(r"[\s,-]+", run.group())
            if len(parts) == 1:
                if anchor.group().strip().lower() in ("script", "prescription"):
                    continue
                return True
            digits = "".join(parts[:-1])
        if suffixes.count(digits) != 1:
            return True
    return False


def _normalize_spoken_rx_digits(text: str) -> str:
    """Convert spoken digit words, teens, compound tens ('forty ninety-two' -> '40 92'), and 'dash'/'hyphen'."""
    text = expand_identifier_repetitions(text)
    out = re.sub(r"\b(?:dash|hyphen)\b", "-", text, flags=re.IGNORECASE)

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


def extract_all_rx_ids(text: str, patient_rx_ids: Optional[List[str]] = None) -> List[str]:
    """Extract all explicit positive-syntax ASCII Rx IDs in order (C13)."""
    if not text:
        return []
    # Reject non-ASCII digits attached to letters/hyphens (e.g. "RX-４０９２")
    # Prevent digit normalization joining a spoken strength to a complete Rx.
    def split_quantity(m):
        if m["u1"] and m.start() and text[:m.start()].rstrip(" ,")[-1:].isdigit():
            return "; " + m.group()
        return m.group()
    normalized = _normalize_spoken_rx_digits(_QTY_SEQ_RE.sub(split_quantity,text))
    found: List[str] = []
    seen_upper: Set[str] = set()

    def _add(code: str) -> None:
        key = code.upper().strip()
        if key and key not in seen_upper:
            seen_upper.add(key)
            found.append(code.strip())

    # 1. Patient-scoped explicit prefix+digits first (preserves patient Rx ID casing)
    if patient_rx_ids:
        compact_digits = re.sub(r"(?<=[0-9])[\s,-]+(?=[0-9])", "", normalized)
        for rx_id in patient_rx_ids:
            m_id = re.match(r"^([a-zA-Z]+)-?([0-9]+)$", rx_id.strip(), re.ASCII)
            if m_id:
                pfx, num = m_id.group(1), m_id.group(2)
                spaced_pfx = r"[\s,.-]*".join(re.escape(ch) for ch in pfx)
                if re.search(
                    rf"\b{spaced_pfx}[\s,.-]*{re.escape(num)}\b(?!{_DOSE_UNIT_LOOKAHEAD})",
                    compact_digits,
                    re.IGNORECASE | re.ASCII,
                ):
                    _add(rx_id)

    # 2. Spoken RX homophones ("R, X dash 4092", "R, X-4, 092", "our ex four oh nine two")
    for m in re.finditer(
        rf"\b(?:r|are|our)[\s,.-]*(?:x|ex)[\s,.-]*([0-9][0-9\s,-]{{1,14}}[0-9])\b(?!{_DOSE_UNIT_LOOKAHEAD})",
        normalized,
        flags=re.IGNORECASE | re.ASCII,
    ):
        digits = re.sub(r"[^0-9]", "", m.group(1))
        if 3 <= len(digits) <= 8:
            _add(f"RX-{digits}")

    # 3. General explicit <2-5 ASCII letter prefix>-<3-8 ASCII digits> (preserving literal prefix e.g. MED-4092)
    for m_gen in re.finditer(
        rf"\b([a-zA-Z]{{2,5}})\s*-\s*([0-9][0-9\s,-]{{1,14}}[0-9])\b(?!{_DOSE_UNIT_LOOKAHEAD})",
        normalized,
        flags=re.ASCII,
    ):
        prefix = m_gen.group(1).upper()
        if prefix.lower() in _NON_RX_ID_PREFIXES:
            continue
        digits = re.sub(r"[^0-9]", "", m_gen.group(2))
        if 3 <= len(digits) <= 8:
            _add(f"{prefix}-{digits}")

    # 4. Positive verbal anchor:
    #    - "rx [number] <digits>" works with or without patient_rx_ids (explicit RX prefix).
    #    - "prescription/script/refill [number] <digits>" resolves against patient_rx_ids
    #      (never inventing a synthetic RX- prefix for un-prefixed numbers without patient context).
    for m_anch in re.finditer(
        rf"\b(?P<anch>prescription|rx|script|refill)(?:\s+(?:number|no\.?|#))?[\s,:#-]+(?P<num>[0-9][0-9\s,-]{{1,14}}[0-9])\b"
        rf"(?!{_DOSE_UNIT_LOOKAHEAD})",
        normalized,
        flags=re.IGNORECASE | re.ASCII,
    ):
        anch = m_anch.group("anch").lower()
        digits = re.sub(r"[^0-9]", "", m_anch.group("num"))
        if not (3 <= len(digits) <= 8):
            continue
        matched_patient_id = None
        if patient_rx_ids:
            for rx_id in patient_rx_ids:
                rx_num = re.sub(r"[^0-9]", "", rx_id)
                if rx_num == digits:
                    matched_patient_id = rx_id
                    break
        if matched_patient_id is not None:
            _add(matched_patient_id)
        elif anch == "rx":
            _add(f"RX-{digits}")

    return found


def _id_token(value: str) -> str:
    return "".join(c for c in value.casefold() if c.isalnum())


def extract_rx_id(text: str, patient_rx_ids: Optional[List[str]] = None) -> Optional[str]:
    """Extract primary positive-syntax Rx ID (or None on unanchored bare numbers)."""
    all_ids = extract_all_rx_ids(text, patient_rx_ids=patient_rx_ids)
    return all_ids[0] if all_ids else None


# ---------------------------------------------------------------------------
# C9: Formal Recursive-Descent Quantity/Concentration CFG + Fraction Analysis
# ---------------------------------------------------------------------------


def _parse_spoken_integer_tokens(tokens: List[str]) -> Optional[int]:
    """Parse spoken English integer (0..999,999) from word tokens."""
    if not tokens:
        return None
    # Never add adjacent dictated digits into a medication strength.
    words = [t.lower() for t in tokens if t.lower() != "and"]
    small = set(_NUMBER_WORD_ONES) | set(_NUMBER_WORD_TEENS) | set(_NUMBER_WORD_TENS)
    for left, right in zip(words, words[1:]):
        if left in small and right in small and not (
            left in _NUMBER_WORD_TENS and _NUMBER_WORD_ONES.get(right, 0) > 0
        ):
            return None
    total = 0
    current = 0
    saw_any = False
    for tok in tokens:
        w = tok.lower()
        if w == "and":
            continue
        if w in _NUMBER_WORD_ONES:
            current += _NUMBER_WORD_ONES[w]
            saw_any = True
        elif w in _NUMBER_WORD_TEENS:
            current += _NUMBER_WORD_TEENS[w]
            saw_any = True
        elif w in _NUMBER_WORD_TENS:
            current += _NUMBER_WORD_TENS[w]
            saw_any = True
        elif w == "hundred":
            current = (current or 1) * 100
            saw_any = True
        elif w == "thousand":
            total += (current or 1) * 1000
            current = 0
            saw_any = True
        else:
            return None
    return (total + current) if saw_any else None


def _parse_number_phrase(phrase: str) -> Optional[Fraction]:
    """Recursive-descent parser for ASCII numeric, decimal, fraction, or spoken number phrases."""
    s = re.sub(r"\s+", " ", (phrase or "").strip().lower())
    if not s:
        return None
    # Reject any non-ASCII chars or negative/approximate prefixes
    if not s.isascii():
        return None
    if s.startswith(("-", "~", "+")):
        return None

    # 1. Mixed numeric fraction "1 1/2"
    m_mix = re.fullmatch(r"([0-9]+)\s+([0-9]+)/([0-9]+)", s)
    if m_mix:
        den = int(m_mix.group(3))
        if den <= 0:
            return None
        return Fraction(int(m_mix.group(1))) + Fraction(int(m_mix.group(2)), den)

    # 2. Simple numeric fraction "1/2"
    m_frac = re.fullmatch(r"([0-9]+)/([0-9]+)", s)
    if m_frac:
        den = int(m_frac.group(2))
        if den <= 0:
            return None
        return Fraction(int(m_frac.group(1)), den)

    # 3. ASCII integer or decimal ("2.5", ".5", "1,000" thousands only)
    if re.fullmatch(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+", s):
        clean_num = s.replace(",", "")
        if clean_num.startswith("."):
            clean_num = "0" + clean_num
        try:
            return Fraction(clean_num)
        except ValueError:
            return None

    # 4. Spoken decimal ("two point five", "zero point one two five")
    if " point " in s:
        whole_part, frac_part = s.split(" point ", 1)
        whole_val = _parse_spoken_integer_tokens(whole_part.split())
        if whole_val is None:
            return None
        frac_digits: List[str] = []
        for w in frac_part.split():
            if w in _NUMBER_WORD_ONES:
                frac_digits.append(str(_NUMBER_WORD_ONES[w]))
            elif w.isdigit() and len(w) == 1:
                frac_digits.append(w)
            else:
                return None
        if not frac_digits:
            return None
        return Fraction(f"{whole_val}.{''.join(frac_digits)}")

    # 5. Spoken mixed/simple fraction ("one and a half", "half a", "two and three quarters")
    tokens = [t for t in re.split(r"[\s-]+", s) if t]
    if any(t in _FRACTION_WORDS or t in ("halves", "quarters", "fourths", "thirds") for t in tokens):
        # Simple "half" / "a half"
        if tokens in (["half"], ["a", "half"], ["one", "half"]):
            return Fraction(1, 2)
        if tokens in (["a", "quarter"], ["one", "quarter"]):
            return Fraction(1, 4)
        # "<whole> and [a|one] <frac>"
        if "and" in tokens:
            idx = tokens.index("and")
            whole_val = _parse_spoken_integer_tokens(tokens[:idx])
            rest = [t for t in tokens[idx + 1 :] if t not in ("a", "an")]
            if whole_val is not None and len(rest) == 1 and rest[0] in _FRACTION_WORDS:
                return Fraction(whole_val) + _FRACTION_WORDS[rest[0]]
            if whole_val is not None and len(rest) == 2:
                num_w = _NUMBER_WORD_ONES.get(rest[0])
                den_map = {"half": 2, "halves": 2, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4, "third": 3, "thirds": 3}
                den_w = den_map.get(rest[1])
                if num_w is not None and den_w is not None:
                    return Fraction(whole_val) + Fraction(num_w, den_w)
        return None

    # 6. Pure spoken integer ("fifty", "five hundred", "two thousand")
    int_val = _parse_spoken_integer_tokens(tokens)
    if int_val is not None:
        return Fraction(int_val)
    return None


_SPOKEN_NUM_WORD_ALT = (
    r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|point|half|quarter|third|fourth|and|a)"
)

_NUM_EXPR_PAT = (
    rf"(?:[0-9]{{1,3}}(?:,[0-9]{{3}})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+|"
    rf"\b{_SPOKEN_NUM_WORD_ALT}(?:[\s-]+{_SPOKEN_NUM_WORD_ALT}){{0,7}}\b)"
)

_SCALAR_UNIT_PAT = r"(?:(?:mg|mcg|ug|µg|μg|milligrams?|micrograms?|milliliters?|ml|cc|liters?|l|grams?|g|iu|meq|units?)\b|%)"
_DENOM_UNIT_PAT = r"(?:(?:mg|mcg|ug|µg|μg|milligrams?|micrograms?|milliliters?|ml|cc|liters?|l|grams?|g|iu|meq|hr|h|hours?|days?|min|minutes?)\b)"

_QTY_SEQ_RE = re.compile(
    rf"(?P<n1>{_NUM_EXPR_PAT})\s*(?P<u1>{_SCALAR_UNIT_PAT})?"
    rf"(?:\s*(?:/|per)\s*(?P<n2>{_NUM_EXPR_PAT})?\s*(?P<u2>{_DENOM_UNIT_PAT}))?",
    re.IGNORECASE,
)


def _canon_unit_and_dim(raw_u: str) -> Optional[Tuple[str, str]]:
    low = (raw_u or "").lower().strip()
    if low in _RATE_DENOM_UNIT_MAP:
        return _RATE_DENOM_UNIT_MAP[low]
    u = _UNIT_ALIASES.get(low)
    if not u:
        return None
    dim = _UNIT_DIM.get(u)
    if not dim:
        return None
    return u, dim


def extract_quantity_exprs(text: str) -> Tuple[List[QuantityExpr], bool]:
    """Formal CFG parser returning (List[QuantityExpr], has_invalid_quantity) (C9)."""
    if not text:
        return [], False

    # Fold Unicode micro symbol before non-ASCII digit check ("5 µg" / "5 μg" -> "5 mcg")
    norm_u = text.replace("\u00b5g", "mcg").replace("\u03bcg", "mcg")
    # Mask certainty percentages ("100% sure") and non-unit "5 good reasons"
    masked = _CERTAINTY_PERCENT_RE.sub(" ", norm_u)
    masked = _NON_UNIT_G_GUARD_RE.sub(" ", masked)
    # Pre-split stuck drug+number tokens ONLY before ASCII digits + unit (preserving CoQ10, B12)
    masked = re.sub(
        r"(?<=[a-zA-Z])(?=[0-9]+(?:\.[0-9]+)?\s*(?:mg|mcg|ug|µg|μg|g|ml|iu|meq|%)\b)",
        " ",
        masked,
        flags=re.IGNORECASE,
    )

    exprs: List[QuantityExpr] = []
    has_invalid = False

    # Fail-closed invalid quantity detectors
    for pat, reason in (
        (_NON_ASCII_DIGIT_NEAR_UNIT_RE, "non_ascii_digit"),
        (_WEIGHT_BSA_DOSE_RE, "weight_or_bsa_dosing"),
        (_BAD_NUMERIC_UNIT_RE, "invalid_or_zero_quantity"),
    ):
        for m_bad in pat.finditer(masked):
            exprs.append(InvalidOrAmbiguousQty(raw=m_bad.group(0).strip(), reason=reason))
            has_invalid = True

    # Strip invalid spans so we don't double-parse positive sub-parts of "-5 mg" or "5 mg/kg"
    clean_scan = _WEIGHT_BSA_DOSE_RE.sub(" ", masked)
    clean_scan = _BAD_NUMERIC_UNIT_RE.sub(" ", clean_scan)
    clean_scan = _NON_ASCII_DIGIT_NEAR_UNIT_RE.sub(" ", clean_scan)

    for m in _QTY_SEQ_RE.finditer(clean_scan):
        raw_n1 = (m.group("n1") or "").strip()
        raw_u1 = (m.group("u1") or "").strip()
        raw_n2 = (m.group("n2") or "").strip()
        raw_u2 = (m.group("u2") or "").strip()

        # Must have at least one clinical unit
        if not raw_u1 and not raw_u2:
            continue

        # Case-sensitive guard on single-letter 'u' (units) vs lowercase 'u'
        if raw_u1.lower() == "u" and raw_u1 != "U":
            continue
        # Guard single-letter 'g' / 'l' preceded by spoken words unless numeric digit
        if raw_u1.lower() in ("g", "l") and not re.search(r"[0-9]", raw_n1):
            continue

        val1 = _parse_number_phrase(raw_n1)
        if val1 is None or val1 <= 0:
            if raw_u1 and raw_u1.lower() in ("mg", "mcg", "ug", "µg", "μg", "ml", "iu", "meq", "milligram", "milligrams", "microgram", "micrograms"):
                exprs.append(InvalidOrAmbiguousQty(raw=m.group(0).strip(), reason="unparseable_number"))
                has_invalid = True
            continue

        if raw_u2:
            # Ratio or Combo!
            u2_info = _canon_unit_and_dim(raw_u2)
            if u2_info is None:
                exprs.append(InvalidOrAmbiguousQty(raw=m.group(0).strip(), reason="invalid_denom_unit"))
                has_invalid = True
                continue
            u2, dim2 = u2_info

            if raw_u1:
                u1_info = _canon_unit_and_dim(raw_u1)
                if u1_info is None:
                    continue
                u1, dim1 = u1_info
            else:
                # Shorthand like "875/125 mg" -> share u2
                u1, dim1 = u2, dim2

            if raw_n2:
                val2 = _parse_number_phrase(raw_n2)
                if val2 is None or val2 <= 0:
                    exprs.append(InvalidOrAmbiguousQty(raw=m.group(0).strip(), reason="invalid_denom_value"))
                    has_invalid = True
                    continue
            else:
                val2 = Fraction(1)

            q1 = ScalarQty(value=val1, unit=u1, dim=dim1)
            q2 = ScalarQty(value=val2, unit=u2, dim=dim2)
            if dim2 in ("VOLUME", "TIME"):
                exprs.append(RatioQty(num=q1, den=q2))
            elif dim1 == dim2:
                exprs.append(ComboQty(parts=(q1, q2)))
            else:
                exprs.append(InvalidOrAmbiguousQty(raw=m.group(0).strip(), reason="incompatible_ratio_dims"))
                has_invalid = True
        else:
            u1_info = _canon_unit_and_dim(raw_u1)
            if u1_info is None:
                continue
            u1, dim1 = u1_info
            exprs.append(ScalarQty(value=val1, unit=u1, dim=dim1))

    return exprs, has_invalid


def _scalars_equal_exact(a: ScalarQty, b: ScalarQty) -> bool:
    """Exact Fraction UCUM dimensional comparison (zero float slop, C9)."""
    if a.dim != b.dim:
        return False
    if a.dim == "MASS":
        return a.value * _MASS_TO_MCG[a.unit] == b.value * _MASS_TO_MCG[b.unit]
    if a.dim == "VOLUME":
        return a.value * _VOL_TO_ML[a.unit] == b.value * _VOL_TO_ML[b.unit]
    return a.unit == b.unit and a.value == b.value


def compare_quantities(
    req_expr: QuantityExpr,
    rx_expr: QuantityExpr,
    *,
    allow_combo_primary_only: bool = False,
) -> Optional[bool]:
    """Compare typed QuantityExprs with strict dimensional & combo parity (C9)."""
    if isinstance(req_expr, InvalidOrAmbiguousQty) or isinstance(rx_expr, InvalidOrAmbiguousQty):
        return None
    if isinstance(req_expr, ScalarQty) and isinstance(rx_expr, ScalarQty):
        return _scalars_equal_exact(req_expr, rx_expr)
    if isinstance(req_expr, RatioQty) and isinstance(rx_expr, RatioQty):
        return _scalars_equal_exact(req_expr.num, rx_expr.num) and _scalars_equal_exact(req_expr.den, rx_expr.den)
    if isinstance(req_expr, ComboQty) and isinstance(rx_expr, ComboQty):
        if len(req_expr.parts) != len(rx_expr.parts):
            return False
        return all(_scalars_equal_exact(p, q) for p, q in zip(req_expr.parts, rx_expr.parts))
    if isinstance(rx_expr, ComboQty) and isinstance(req_expr, ScalarQty):
        if allow_combo_primary_only and rx_expr.parts:
            return _scalars_equal_exact(req_expr, rx_expr.parts[0])
        return False
    return False


def _expr_to_strength_specs(expr: QuantityExpr) -> List[StrengthSpec]:
    if isinstance(expr, ScalarQty):
        return [StrengthSpec(value=float(expr.value), unit=expr.unit)]
    if isinstance(expr, RatioQty):
        return [StrengthSpec(value=float(expr.num.value), unit=expr.num.unit)]
    if isinstance(expr, ComboQty):
        return [StrengthSpec(value=float(p.value), unit=p.unit) for p in expr.parts]
    return []


def extract_all_strengths(text: str) -> List[StrengthSpec]:
    """Extract all normalized StrengthSpec(value, unit) items from written/spoken dose expressions."""
    exprs, _ = extract_quantity_exprs(text)
    specs: List[StrengthSpec] = []
    for expr in exprs:
        specs.extend(_expr_to_strength_specs(expr))
    return specs


def extract_requested_strength(text: str) -> Optional[StrengthSpec]:
    """Extract primary normalized StrengthSpec(value, unit) from written/spoken dose expressions."""
    specs = extract_all_strengths(text)
    return specs[0] if specs else None


# ---------------------------------------------------------------------------
# Clause Splitting, Negation & Intent Detection (C3, M1)
# ---------------------------------------------------------------------------


def _split_clauses(text: str) -> List[str]:
    parts = re.split(
        r"[,\;\?\!]+|(?<!\bdr)(?<!\bmr)(?<!\bms)(?<!\bmrs)\.(?!\s*john\b)|\b(?:but|however|instead|rather|except)\b",
        text.lower(),
    )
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
        # Even for 1 drug, check if that single drug is explicitly negated (C4)!
        if len(all_drugs) == 1:
            clauses = [
                re.sub(r"\b([a-zA-Z]{4,})(\d+(?:\.\d+)?)", r"\1 \2", c)
                for c in _split_clauses(text)
            ]
            d = all_drugs[0]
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
            if in_negated and not in_affirmed:
                return [], [d]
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
    # C4: NEVER restore negated drugs when affirmed is empty!
    return affirmed, negated


def _filter_negated_drugs(
    text: str,
    all_drugs: List[str],
    kg: Optional[PharmacyKG] = None,
) -> List[str]:
    affirmed, _ = _split_negated_drugs(text, all_drugs, kg=kg)
    return affirmed


# Informational/WH & conditional preemption patterns (C3)
_INFO_QUESTION_PREEMPT_RE = re.compile(
    r"\b(?:what(?:'s|\s+is|\s+are)?|when|where|why|how\s+(?:much|many|long|often|does|do)|"
    r"does\s+(?:my|the|this|a|your)|do\s+you(?:\s+(?:deliver|take|accept|offer|charge))?|"
    r"is\s+it|was\s+it|policy|price|cost|coverage|covered|deliver)\b",
    re.IGNORECASE,
)
_CONDITIONAL_DEFERRAL_PREEMPT_RE = re.compile(
    r"\b(?:unless|whether|might|skip|before\s+you|wait\s+before)\b",
    re.IGNORECASE,
)
_IF_CONDITIONAL_RE = re.compile(
    r"\bif\s+(?:i|you|we|they|it)\s+(?:can|could|should|need|want|refill)\b",
    re.IGNORECASE,
)
_IF_EPISTEMIC_PREFIX_RE = re.compile(
    r"\b(?:not\s+sure|know|remember|wonder(?:ing)?|see)\s+if\b",
    re.IGNORECASE,
)
_SUBJECT_FORGET_IT_RE = re.compile(
    r"\b(?:i|we|you|he|she|they)\s+(?:(?:do\s+not|don'?t|might|will|would|won'?t)\s+)?forget\s+it\b",
    re.IGNORECASE,
)


def detect_intent_with_flags(text: str) -> Tuple[str, List[str]]:
    """Clause-scoped NegEx/ConText + positive speech-act intent & preemption detection (C3, M1)."""
    clauses = _split_clauses(text)
    affirmed: Set[str] = set()
    negated: Set[str] = set()
    preemption_flags: List[str] = []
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
        # M1: subject-constrained imperative "forget it"
        has_bare_forget_it = bool(re.search(r"\bforget\s+it\b", masked)) and not bool(
            _SUBJECT_FORGET_IT_RE.search(masked)
        )
        is_cancel_cue = bool(
            re.search(r"\b(?:cancel(?:led|ed|ing)?|never\s*mind)\b", masked) or has_bare_forget_it
        )
        is_interaction_cue = bool(
            re.search(
                r"\b(?:interact(?:s|ing|ion|ions)?|interfere(?:s|ing)?\s+with|"
                r"conflict(?:s|ing)?\s+with|react(?:s|ing)?\s+with|clash(?:es|ing)?\s+with|"
                r"combine|combining|"
                r"taken?\s+together|take\b.*\btogether|mix(?:ing)?\b.*\b(?:with|and))\b",
                masked,
            )
            or re.search(
                r"\b(?:should|do|must)\s+i\s+(?:need\s+to\s+)?avoid\b.*\b(?:with|while\s+(?:taking|on)|when\s+taking|on)\s+"
                r"(?:(?:my|the|some|an?)\s+)?[a-zA-Z]{3,}",
                masked,
            )
            or re.search(
                r"\b(?:can\s+i\s+(?:take|drink|eat|have|use)|"
                r"is\s+it\s+(?:safe|okay|ok)\s+to\s+(?:take|drink|eat|have|use)|"
                r"what\s+if\s+i\s+(?:take|drink|eat|have|use)|"
                r"take)\b.*\b(?:with|while\s+(?:taking|on)|when\s+taking|on)\s+"
                r"(?!(?:(?:my|the|some|an?)\s+)?(?:(?:heavy|light|small|large|full|cold|warm|hot)\s+)?"
                r"(?:food|(?:glass of )?water|meals?|breakfast|lunch|dinner|empty\s+stomach)\b)"
                r"(?:(?:my|the|some|an?)\s+)?(?:it\b|st\.?\s+john|[a-zA-Z]{3,})",
                masked,
            )
        )
        is_dosage_cue = bool(
            re.search(
                r"\b(?:how\s+many(?!\s+refills?)|how\s+should|when\s+should\s+i\s+take|can\s+i\s+take|should\s+i|"
                r"is\s+it\s+(?:safe|okay)|what\s+if|dosage|dose|instructions?|directions?|warning|interaction|interact|"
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
        # M1: morphological lemmatization (refill/refilled/refilling/renew/renewed/renewing)
        is_refill_cue = bool(
            re.search(r"\b(?:refill(?:ed|ing|s)?|renew(?:ed|ing|s)?|out\s+of|run(?:ning)?\s+out|more\s+of)\b", masked)
        )

        # C3: Preempt refill on informational/WH questions & conditionals/deferrals
        info_preempt = bool(_INFO_QUESTION_PREEMPT_RE.search(masked))
        cond_preempt = bool(
            _CONDITIONAL_DEFERRAL_PREEMPT_RE.search(masked)
            or (_IF_CONDITIONAL_RE.search(masked) and not _IF_EPISTEMIC_PREFIX_RE.search(masked))
        )
        if info_preempt and "question" not in preemption_flags:
            preemption_flags.append("question")
        if cond_preempt and "conditional" not in preemption_flags:
            preemption_flags.append("conditional")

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
        count_request = re.search(
            r"\bhow many (?:more )?(?:refills?|renewals?|times\b.{0,36}\b(?:refill|renew))\b", masked)
        if count_request:
            affirmed.add("status")
        elif is_dosage_cue or re.search(
            r"\bhow\s+(?:do|should|can|am)\s+i\s+(?:supposed\s+to\s+)?(?:take|use|apply|inject)\b", masked
        ):
            affirmed.add("dosage_info")
        if is_status_cue and not (has_neg and not is_dosage_cue):
            affirmed.add("status")
        if is_refill_cue:
            if has_neg:
                negated.add("refill")
                if "negation" not in preemption_flags:
                    preemption_flags.append("negation")
            elif not info_preempt and not cond_preempt:
                affirmed.add("refill")
        if is_cancel_cue:
            affirmed.add("cancel")

    if "refill" in negated and not affirmed:
        m_contrast = re.search(r"\b(?:rather|instead)\b[\s,]*(.+)$", text.lower())
        if m_contrast and not _clause_has_negation(m_contrast.group(1)):
            affirmed.add("refill")
            if "negation" in preemption_flags:
                preemption_flags.remove("negation")

    if double_neg and not (affirmed - {"refill"}):
        return "unknown", preemption_flags
    if "discontinue_or_stop" in affirmed:
        return "discontinue_or_stop", preemption_flags
    if "handoff" in affirmed:
        return "handoff", preemption_flags
    if "transfer" in affirmed:
        return "transfer", preemption_flags
    if "complaint" in affirmed:
        return "complaint", preemption_flags
    # C3: explicit cancel strictly ranks ABOVE refill!
    if "cancel" in affirmed:
        return "cancel", preemption_flags
    if "interaction_query" in affirmed:
        return "interaction_query", preemption_flags
    if "dosage_info" in affirmed:
        return "dosage_info", preemption_flags
    if "status" in affirmed:
        return "status", preemption_flags
    if "refill" in affirmed:
        return "refill", preemption_flags
    if "refill" in negated:
        return "cancel", preemption_flags
    # Bug #3: Never implicitly fall back to "refill" on a bare rx_id
    return "unknown", preemption_flags


def detect_intent(text: str) -> str:
    """Clause-scoped NegEx/ConText + action-polarity intent detection."""
    intent, _ = detect_intent_with_flags(text)
    return intent


# ---------------------------------------------------------------------------
# M3 / C8 / C13 / M9: 4-Pass O(T * W) DrugMention Token-Span Scanner
# ---------------------------------------------------------------------------


def _has_intertoken_punctuation(
    tokens: List[Tuple[str, int, int]],
    start_idx: int,
    width: int,
    raw_text: str,
    *,
    allow_comma: bool = False,
) -> bool:
    pat = r"[.!?;—–]" if allow_comma else r"[.!?;—–,]"
    for k in range(start_idx, start_idx + width - 1):
        gap = raw_text[tokens[k][2] : tokens[k + 1][1]]
        if re.search(pat, gap):
            return True
    return False


def _ngram_passes_boundary_guards(
    pieces: Tuple[str, ...],
    kg: Optional[PharmacyKG] = None,
    patient_rx_drugs: Optional[List[str]] = None,
    *,
    fuzzy: bool = False,
) -> bool:
    """Reject multi-word drug concatenation across numeric tokens, boundary stopwords, or internal conjunctions."""
    if any(p.isdigit() for p in pieces):
        return False
    if pieces[0] in _NGRAM_BOUNDARY_STOPWORDS or pieces[-1] in _NGRAM_BOUNDARY_STOPWORDS:
        return False
    if any(p in _NGRAM_INTERNAL_STOPWORDS for p in pieces):
        return False
    if fuzzy and len(pieces) == 2:
        if "i" in pieces:
            return False
        for idx_p, p in enumerate(pieces):
            other = pieces[1 - idx_p]
            if p in _COMMON_ENGLISH_WORDS and len(other) >= 5:
                if other in _OOV_NON_DRUG_WORDS:
                    return False
                if kg is not None and kg.resolve_term(other, patient_rx_drugs=patient_rx_drugs)[0] != "unresolved":
                    return False
    return True


def _should_concat_ngram(pieces: Tuple[str, ...]) -> bool:
    """Bug #11a: Only fuse 3-gram/4-gram words when >= half are short/non-common ASR syllable fragments."""
    if not any(w not in _COMMON_ENGLISH_WORDS for w in pieces):
        return False
    qualifying = sum(1 for w in pieces if len(w) <= 3 or w not in _COMMON_ENGLISH_WORDS)
    return qualifying * 2 >= len(pieces)


def _split_stuck_dose_units(text: str) -> str:
    """Split stuck dosage units ONLY before digits followed by a clinical unit (preserves CoQ10, B12, D3)."""
    return re.sub(
        r"(?<=[a-zA-Z])(?=[0-9]+(?:\.[0-9]+)?\s*(?:mg|mcg|ug|µg|μg|g|ml|iu|meq|%)\b)",
        " ",
        text,
        flags=re.IGNORECASE,
    )


def _is_honorific_or_location_token(tokens: List[Tuple[str, int, int]], idx: int, raw_text: str) -> bool:
    if idx > 0 and tokens[idx - 1][0] in ("dr", "mr", "mrs", "ms", "doctor", "nurse"):
        return True
    if idx > 0 and tokens[idx - 1][0] in ("to", "in", "at", "from", "near", "visiting"):
        s, e = tokens[idx][1], tokens[idx][2]
        orig_slice = raw_text[s:e] if 0 <= s < e <= len(raw_text) else ""
        if orig_slice and orig_slice[0].isupper():
            return True
    return False


_OOV_PHARM_CUE_BEFORE_RE = re.compile(
    r"\b(?:refill(?:ed|ing|s)?|renew(?:ed|ing|s)?|prescription(?:\s+for)?|rx(?:\s+for)?|"
    r"allergic\s+to|allergy\s+to|take|taking|took|with|status\s+of|combine(?:d|s|ing)?|"
    r"mix(?:ed|es|ing)?|pair(?:ed|ing)?)\s+"
    r"(?:(?:a|an|the|my|your|some|any|little|bit|glass|cup|bottle|can|shot|sip|"
    r"serving|slice|piece|couple|few|fresh|raw|dark|aged|dried|organic|plain|"
    r"strong|light|heavy|cold|hot|warm|iced|green|black|white|red|of)\s+)*$",
    re.IGNORECASE,
)

# Consumption/avoidance verbs only count as OOV slots inside an interaction-question
# context so casual statements ("Refill my apixaban, I drink wine") never leak
# dietary nouns into refill target_drugs.
_OOV_INTERACTION_QUESTION_CONTEXT_RE = re.compile(
    r"\b(?:should|do|must)\s+i\s+(?:need\s+to\s+)?avoid\b|"
    r"\b(?:can\s+i|is\s+it\s+(?:safe|okay|ok)\s+to|what\s+if\s+i)\s+(?:take|drink|eat|have|use)\b",
    re.IGNORECASE,
)
_OOV_CONSUMPTION_CUE_BEFORE_RE = re.compile(
    r"\b(?:avoid(?:ing)?|drink(?:ing)?|eat(?:ing)?|have|having|use|using|on)\s+"
    r"(?:(?:a|an|the|my|your|some|any|little|bit|glass|cup|bottle|can|shot|sip|"
    r"serving|slice|piece|couple|few|fresh|raw|dark|aged|dried|organic|plain|"
    r"strong|light|heavy|cold|hot|warm|iced|green|black|white|red|of)\s+)*$",
    re.IGNORECASE,
)

_OOV_INTERACTION_VERB_AFTER_RE = re.compile(
    r"^\s+(?:interact(?:s|ing)?|interfere(?:s|ing)?|mix(?:es|ing)?|combine(?:s|d|ing)?|"
    r"conflict(?:s|ing)?|react(?:s|ing)?|clash(?:es|ing)?)\b",
    re.IGNORECASE,
)


def scan_drug_mentions(
    text: str,
    kg: PharmacyKG,
    patient_rx_drugs: Optional[List[str]] = None,
) -> List[DrugMention]:
    """4-Pass O(T * W) DrugMention token-span scanner (O(1) in formulary size, M3/C8/C13/M9)."""
    if not text or not text.strip():
        return []

    prepped = _split_stuck_dose_units(text)
    low = prepped.lower()
    raw_tokens: List[Tuple[str, int, int]] = [
        (m.group(0), m.start(), m.end())
        for m in re.finditer(r"[a-z0-9]+(?:['-][a-z0-9]+)*", low)
    ]
    if not raw_tokens:
        return []

    n_tok = len(raw_tokens)
    consumed = [False] * n_tok
    mentions: List[DrugMention] = []

    surface_map = kg._surface_to_canon
    warning_set = kg.warning_only_lasa_terms
    collapsed_map = kg._collapsed_index
    warn_collapsed_map = kg._warning_collapsed_index
    max_w = max(1, min(n_tok, kg._max_surface_tokens))

    # Exclude explicit Rx-ID tokens (e.g. "rx-4092", "med-7319") from drug matching
    _rx_tok_re = re.compile(r"^[a-z]{2,5}-[0-9]{2,8}$", re.IGNORECASE)
    for idx_t, (tok_val, _, _) in enumerate(raw_tokens):
        if _rx_tok_re.match(tok_val):
            consumed[idx_t] = True

    # Pass 1: Greedy longest-match O(1) lookup (formulary & warning_only_lasa_terms)
    for w in range(max_w, 0, -1):
        for i in range(n_tok - w + 1):
            if any(consumed[i : i + w]):
                continue
            joined = " ".join(raw_tokens[k][0] for k in range(i, i + w))
            canon = surface_map.get(joined)
            if canon:
                for k in range(i, i + w):
                    consumed[k] = True
                mentions.append(
                    DrugMention(
                        surface=joined,
                        canonical=canon,
                        kind="exact_formulary",
                        start=raw_tokens[i][1],
                        end=raw_tokens[i + w - 1][2],
                    )
                )
                continue
            if joined in warning_set:
                for k in range(i, i + w):
                    consumed[k] = True
                mentions.append(
                    DrugMention(
                        surface=joined,
                        canonical=joined,
                        kind="warning_only_lasa",
                        start=raw_tokens[i][1],
                        end=raw_tokens[i + w - 1][2],
                    )
                )

    # Pass 2: O(1) guarded 2..4 word ASR syllable split re-segmentation
    for w in (4, 3, 2):
        for i in range(n_tok - w + 1):
            if any(consumed[i : i + w]):
                continue
            if _has_intertoken_punctuation(raw_tokens, i, w, prepped, allow_comma=True):
                continue
            pieces = tuple(raw_tokens[k][0] for k in range(i, i + w))
            if not _ngram_passes_boundary_guards(pieces, fuzzy=False):
                continue
            if w == 2:
                if not any(p not in _COMMON_ENGLISH_WORDS for p in pieces):
                    continue
            elif not _should_concat_ngram(pieces):
                continue
            collapsed = re.sub(r"[\s-]+", "", "".join(pieces))
            if len(collapsed) < 5:
                continue
            canon = collapsed_map.get(collapsed)
            if canon:
                for k in range(i, i + w):
                    consumed[k] = True
                mentions.append(
                    DrugMention(
                        surface=" ".join(pieces),
                        canonical=canon,
                        kind="exact_formulary",
                        start=raw_tokens[i][1],
                        end=raw_tokens[i + w - 1][2],
                    )
                )
                continue
            warn_term = warn_collapsed_map.get(collapsed)
            if warn_term:
                for k in range(i, i + w):
                    consumed[k] = True
                mentions.append(
                    DrugMention(
                        surface=" ".join(pieces),
                        canonical=warn_term,
                        kind="warning_only_lasa",
                        start=raw_tokens[i][1],
                        end=raw_tokens[i + w - 1][2],
                    )
                )

    # Pass 3: Bounded O(1)-blocked fuzzy typo & split+typo recovery via kg.resolve_term()
    for w in (4, 3, 2, 1):
        for i in range(n_tok - w + 1):
            if any(consumed[i : i + w]):
                continue
            pieces = tuple(raw_tokens[k][0] for k in range(i, i + w))
            if w == 1:
                tok = pieces[0]
                if len(tok) < 5 or tok in _OOV_NON_DRUG_WORDS or tok.isdigit():
                    continue
                if _is_honorific_or_location_token(raw_tokens, i, prepped):
                    continue
                cand = tok
            else:
                if _has_intertoken_punctuation(raw_tokens, i, w, prepped, allow_comma=False):
                    continue
                if not _ngram_passes_boundary_guards(
                    pieces, kg=kg, patient_rx_drugs=patient_rx_drugs, fuzzy=True
                ):
                    continue
                if w == 2 and not any(p not in _COMMON_ENGLISH_WORDS for p in pieces):
                    continue
                if w >= 3 and not _should_concat_ngram(pieces):
                    continue
                cand = "".join(pieces)
                if len(cand) < 5 or cand in _OOV_NON_DRUG_WORDS:
                    continue

            status, cands = kg.resolve_term(cand, patient_rx_drugs=patient_rx_drugs)
            if status == "resolved" and cands:
                for k in range(i, i + w):
                    consumed[k] = True
                mentions.append(
                    DrugMention(
                        surface=" ".join(pieces),
                        canonical=cands[0],
                        kind="fuzzy_formulary",
                        start=raw_tokens[i][1],
                        end=raw_tokens[i + w - 1][2],
                        candidates=tuple(cands),
                    )
                )
            elif status == "ambiguous_lasa" and cands:
                for k in range(i, i + w):
                    consumed[k] = True
                mentions.append(
                    DrugMention(
                        surface=" ".join(pieces),
                        canonical=cands[0],
                        kind="ambiguous_lasa",
                        start=raw_tokens[i][1],
                        end=raw_tokens[i + w - 1][2],
                        candidates=tuple(cands),
                    )
                )

    # Pass 4: Two-Signal Offline OOV Extractor (dose proximity / WHO INN stem / pharmacy slot)
    layman_phrases = set(kg.layman_index.keys())
    for i in range(n_tok):
        if consumed[i]:
            continue
        tok, s_idx, e_idx = raw_tokens[i]

        # Check multi-word OOV supplements / herbs / interaction beverages before single-word stopword skips
        cand_span = tok
        cand_end_idx = i
        cand_end_char = e_idx
        for extra_w in (3, 2):
            if i + extra_w <= n_tok and not any(consumed[i : i + extra_w]):
                sub_words = [raw_tokens[k][0] for k in range(i, i + extra_w)]
                joined_sub = " ".join(sub_words)
                is_named_supp = bool(
                    re.fullmatch(
                        r"(?:st\.?\s+john'?s\s+wort|fish\s+oil|red\s+yeast\s+rice|vitamin\s+[a-z0-9]+|"
                        r"ginkgo\s+biloba|milk\s+thistle|black\s+cohosh|saw\s+palmetto)",
                        joined_sub,
                        re.IGNORECASE,
                    )
                )
                is_beverage_phrase = (
                    extra_w == 2
                    and sub_words[1] in _INTERACTION_BEVERAGE_HEADS
                    and sub_words[0].isalpha()
                    and len(sub_words[0]) >= 3
                    and sub_words[0] not in _INTERACTION_MODIFIER_STOPWORDS
                    and not _is_honorific_or_location_token(raw_tokens, i, prepped)
                )
                if is_named_supp or is_beverage_phrase:
                    cand_span = prepped[s_idx : raw_tokens[i + extra_w - 1][2]].lower()
                    cand_end_idx = i + extra_w - 1
                    cand_end_char = raw_tokens[cand_end_idx][2]
                    break
        if cand_end_idx == i:
            if tok.isdigit() or tok in _OOV_NON_DRUG_WORDS:
                continue
            if tok in layman_phrases:
                continue
            if tok.endswith(("ing", "ly")):
                continue
            if _is_honorific_or_location_token(raw_tokens, i, prepped):
                continue
            if len(cand_span) < 3:
                continue

        # English NP Head-Noun Guard: skip attributive modifiers before non-drug head nouns
        if cand_end_idx + 1 < n_tok and raw_tokens[cand_end_idx + 1][0] in _NP_HEAD_NOUN_GUARD:
            continue
        if cand_span in _NP_HEAD_NOUN_GUARD:
            continue

        after_slice = low[cand_end_char : cand_end_char + 36]
        before_slice = low[max(0, s_idx - 48) : s_idx]

        sig_dose = bool(
            re.match(
                r"^\s*[0-9]+(?:\.[0-9]+)?\s*(?:mg|mcg|ug|µg|μg|g|ml|iu|meq|%)\b",
                after_slice,
                re.IGNORECASE,
            )
        )
        sig_stem = bool(_WHO_INN_STEM_RE.match(cand_span))
        sig_after_interaction = bool(
            _OOV_INTERACTION_VERB_AFTER_RE.match(after_slice)
            and (cand_span in _CLINICAL_INTERACTION_SUBSTANCES or cand_end_idx > i or re.search(r"[a-z]+\d+", cand_span))
        )
        is_interaction_q_ctx = bool(_OOV_INTERACTION_QUESTION_CONTEXT_RE.search(low))
        sig_slot = bool(
            _OOV_PHARM_CUE_BEFORE_RE.search(before_slice)
            or (is_interaction_q_ctx and _OOV_CONSUMPTION_CUE_BEFORE_RE.search(before_slice))
            or sig_after_interaction
            or (
                i >= 2
                and raw_tokens[i - 1][0] in ("and", "or")
                and not consumed[i - 1]
                and consumed[i - 2]
                and not re.search(r"[.!?;—–]", prepped[raw_tokens[i - 1][2] : s_idx])
                and any(m.end == raw_tokens[i - 2][2] for m in mentions)
            )
        )

        is_known_interaction_sub = cand_span in _CLINICAL_INTERACTION_SUBSTANCES
        # Require >= 5 chars for single-word slot OOV (unless known interaction substance, alphanumeric like CoQ10/B12, or multi-word)
        if (
            cand_end_idx == i
            and len(cand_span) < 5
            and not is_known_interaction_sub
            and not re.search(r"[a-z]+\d+", cand_span)
        ):
            continue

        # Multi-word named supplements/beverages & interaction substances qualify in pharmacy/interaction/dose context
        is_multi_supp = cand_end_idx > i
        if sig_dose or sig_stem or (
            sig_slot and (len(cand_span) >= 5 or is_multi_supp or is_known_interaction_sub or re.search(r"\d", cand_span))
        ):
            for k in range(i, cand_end_idx + 1):
                consumed[k] = True
            mentions.append(
                DrugMention(
                    surface=cand_span,
                    canonical=cand_span,
                    kind="oov_candidate",
                    start=s_idx,
                    end=cand_end_char,
                )
            )

    mentions.sort(key=lambda m: m.start)
    return mentions


def resolve_drugs(
    text: str,
    known_drugs: List[str],
    brand_to_generic: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], List[str]]:
    """Backward-compatible drug resolution helper on an explicit known_drugs list."""
    low = _split_stuck_dose_units(text.lower())
    exact_matches: List[Tuple[int, str]] = []
    seen_exact: Set[str] = set()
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
        for i in range(len(words) - 1):
            pair = (words[i], words[i + 1])
            if _ngram_passes_boundary_guards(pair, fuzzy=False) and any(
                w not in _COMMON_ENGLISH_WORDS for w in pair
            ):
                candidates.append(f"{pair[0]}{pair[1]}")
        for n in (3, 4):
            for i in range(len(words) - n + 1):
                pieces = tuple(words[i : i + n])
                if _ngram_passes_boundary_guards(pieces, fuzzy=False) and _should_concat_ngram(pieces):
                    candidates.append("".join(pieces))

        valid_candidates = []
        seen_cand: Set[str] = set()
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
                    if min(t_len, d_len) * 2 < max(t_len, d_len):
                        continue
                    raw_bg_overlap = len(t_bigrams & d_bigrams)
                    raw_bg_dice = (2.0 * raw_bg_overlap) / (len(t_bigrams) + len(d_bigrams)) if (len(t_bigrams) + len(d_bigrams)) else 0.0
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


_SCHEDULE_HINT_RULES: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "night",
        re.compile(
            r"\b(?:at\s+night|night[\s-]?time|before\s+bed|bedtime|every\s+night|"
            r"nightly|in\s+the\s+evening|at\s+evening|night\s+(?:pill|med(?:ication|icine)?|one|tablet|capsule))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "morning",
        re.compile(
            r"\b(?:in\s+the\s+morning|every\s+morning|each\s+morning|"
            r"morning\s+(?:pill|med(?:ication|icine)?|one|tablet|capsule))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "twice_daily",
        re.compile(
            r"\b(?:twice\s+(?:a\s+)?day|two\s+times\s+(?:a\s+)?day|morning\s+and\s+night)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "before_meals",
        re.compile(
            r"\b(?:before\s+(?:breakfast|meals?|eating)|on\s+an\s+empty\s+stomach|empty\s+stomach)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "with_food",
        re.compile(
            r"\b(?:with\s+(?:food|meals?|dinner|breakfast))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "as_needed",
        re.compile(
            r"\b(?:as\s+needed|when\s+i\s+need\s+it|only\s+when\s+needed)\b",
            re.IGNORECASE,
        ),
    ),
)

_INDICATION_FALLBACK_PHRASES: Tuple[str, ...] = (
    "blood thinner",
    "blood pressure",
    "blood sugar",
    "cholesterol",
    "water pill",
    "thyroid",
    "diabetes",
    "antidepressant",
    "anxiety",
    "steroid",
    "antibiotic",
    "infection",
    "heart rhythm",
    "pain",
)

_SPEAKER_MISMATCH_RE = re.compile(
    r"(?:\b(?:that'?s|this\s+is|it'?s)\s+(?:actually\s+)?(?:not\s+mine[,.\s]+(?:that'?s|it'?s)\s+)?"
    r"(?:my\s+)?(?:husband'?s|wife'?s|spouse'?s|partner'?s|mom'?s|mother'?s|dad'?s|father'?s|"
    r"son'?s|daughter'?s|child'?s|brother'?s|sister'?s|someone\s+else'?s)\b"
    r"|\b(?:belongs?\s+to|prescribed\s+(?:to|for))\s+(?:my\s+)?(?:husband|wife|spouse|partner|"
    r"mom|mother|dad|father|son|daughter|someone\s+else)\b"
    r"|\b(?:not\s+my\s+(?:med(?:ication|icine)?|prescription|pill)|wrong\s+person'?s)\b)",
    re.IGNORECASE,
)

_EARLY_INQUIRY_QUESTION_RE = re.compile(
    r"\b(?:can\s+i|could\s+i|am\s+i\s+(?:able|eligible)\s+to|is\s+it\s+possible\s+to|"
    r"would\s+i\s+be\s+able\s+to|may\s+i)\b.+\b(?:get|pick\s+up|collect|fill|refill)\b.+"
    r"\b(?:early|earlier|sooner|ahead\s+of\s+time|a\s+(?:few|couple(?:\s+of)?)\s+days?\s+(?:early|earlier|sooner))\b",
    re.IGNORECASE,
)


def extract_schedule_hint(text: str) -> str:
    """Extract a zero-PHI dosing schedule clue from caller speech."""
    if not text:
        return ""
    for label, pattern in _SCHEDULE_HINT_RULES:
        if pattern.search(text):
            return label
    return ""


def extract_indication_hint(text: str, kg: Optional[PharmacyKG] = None) -> str:
    """Extract a zero-PHI condition/class clue from caller speech."""
    if not text:
        return ""
    low = text.lower()
    if kg is not None:
        for phrase in sorted(kg.layman_index.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(phrase)}\b", low):
                return phrase
    for phrase in _INDICATION_FALLBACK_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            return phrase
    return ""


def detect_speaker_mismatch(text: str) -> bool:
    """Detect caller statements indicating a medication belongs to someone else."""
    if not text:
        return False
    return bool(_SPEAKER_MISMATCH_RE.search(text))


class DeterministicNLUExtractor:
    """Zero-network, < 1 ms hardened deterministic NLU extractor (offline/CI fallback)."""

    data_boundary: str = "local"

    def __init__(self, kg: Optional[PharmacyKG] = None):
        self.kg = kg

    def extract(
        self,
        raw_transcript: str,
        prior_intent: Optional[str] = None,
        patient_rx_ids: Optional[List[str]] = None,
        patient_rx_drugs: Optional[List[str]] = None,
    ) -> NLUFrame:
        t0 = time.perf_counter()
        cleaned = clean_disfluencies(raw_transcript or "")
        all_rx_ids = extract_all_rx_ids(cleaned, patient_rx_ids=patient_rx_ids)
        rx_id = all_rx_ids[0] if all_rx_ids else None
        intent, preemption_flags = detect_intent_with_flags(cleaned)
        # Question-framed early-pickup timing queries must route to read-only eligibility_info,
        # while declarative requests ("wanted to pick up ... early") remain refill -> Pro-DUR.
        raw_text_str = raw_transcript or ""
        if (
            intent in ("unknown", "refill")
            and not preemption_flags
            and (
                _EARLY_INQUIRY_QUESTION_RE.search(cleaned)
                or _EARLY_INQUIRY_QUESTION_RE.search(raw_text_str)
            )
        ):
            intent = "early_inquiry"
        elif intent == "unknown" and re.search(r"\b(?:pick up|collect)\b.+\bearly\b", cleaned, re.I):
            intent = "early_inquiry"
        if intent == "unknown" and prior_intent in VALID_INTENTS:
            intent = prior_intent

        qty_exprs, has_invalid_qty = extract_quantity_exprs(cleaned)
        requested_strength: Optional[StrengthSpec] = None
        for expr in qty_exprs:
            specs = _expr_to_strength_specs(expr)
            if specs:
                requested_strength = specs[0]
                break

        target_drugs: List[str] = []
        negated_drugs: List[str] = []
        co_drugs_asked: List[str] = []
        raw_mentions: List[str] = []
        drug_mentions: List[DrugMention] = []
        layman_phrase: Optional[str] = None

        if self.kg is not None:
            drug_mentions = scan_drug_mentions(cleaned, self.kg, patient_rx_drugs=patient_rx_drugs)
            # An explicit ID is already accounted for. Do not count its token as an OOV drug.
            id_tokens = {_id_token(code) for code in all_rx_ids}
            drug_mentions = [m for m in drug_mentions if not (
                m.kind == "oov_candidate" and _id_token(m.surface) in id_tokens)]
            all_drugs: List[str] = []
            seen_d: Set[str] = set()
            for dm in drug_mentions:
                if dm.surface not in raw_mentions:
                    raw_mentions.append(dm.surface)
                # Keep surface for warning_only_lasa/oov_candidate and canonical for formulary
                val = dm.canonical if dm.kind in ("exact_formulary", "fuzzy_formulary", "ambiguous_lasa") else dm.surface
                if val not in seen_d:
                    seen_d.add(val)
                    all_drugs.append(val)

            if intent == "interaction_query" and len(all_drugs) >= 2:
                # Prefer the first patient-Rx or formulary drug as primary target so subject-first
                # queries ("Does alcohol interact with apixaban?") match the patient's prescription.
                rx_canon_set = {
                    (self.kg.canonicalize(d) or d.lower()) for d in (patient_rx_drugs or [])
                }
                primary_val: Optional[str] = None
                for dm in drug_mentions:
                    val = dm.canonical if dm.kind in ("exact_formulary", "fuzzy_formulary", "ambiguous_lasa") else dm.surface
                    if val in rx_canon_set or (dm.canonical and dm.canonical.lower() in rx_canon_set):
                        primary_val = val
                        break
                if primary_val is None:
                    for dm in drug_mentions:
                        if dm.kind in ("exact_formulary", "fuzzy_formulary", "ambiguous_lasa"):
                            primary_val = dm.canonical
                            break
                if primary_val is None:
                    primary_val = all_drugs[0]
                target_drugs = [primary_val]
                co_drugs_asked = [d for d in all_drugs if d != primary_val]
            elif len(all_drugs) >= 1 and intent != "dosage_info":
                target_drugs, negated_drugs = _split_negated_drugs(cleaned, all_drugs, kg=self.kg)
            else:
                target_drugs = all_drugs

            if not target_drugs and not negated_drugs:
                low = cleaned.lower()
                for phrase in self.kg.layman_index:
                    if re.search(rf"\b{re.escape(phrase)}\b", low):
                        layman_phrase = phrase
                        break

        reported_reaction = has_spoken_reaction_disclosure(raw_transcript or "") or has_spoken_reaction_disclosure(cleaned)
        schedule_hint = extract_schedule_hint(cleaned) or extract_schedule_hint(raw_text_str)
        indication_hint = layman_phrase or extract_indication_hint(cleaned, kg=self.kg)
        speaker_mismatch = detect_speaker_mismatch(raw_text_str) or detect_speaker_mismatch(cleaned)
        escalation = "none"
        if intent == "emergency":
            escalation = "emergency_911"
        elif intent == "handoff":
            escalation = "pharmacist_handoff"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return NLUFrame(
            cleaned_text=cleaned,
            original=raw_transcript,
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
            clinical_escalation=escalation,
            raw_drug_mentions=raw_mentions,
            all_rx_ids=all_rx_ids,
            drug_mentions=drug_mentions,
            quantity_exprs=qty_exprs,
            has_invalid_quantity=has_invalid_qty,
            preemption_flags=preemption_flags,
            reported_allergy_or_reaction=reported_reaction,
            inquiry_only=(intent == "early_inquiry"),
            schedule_hint=schedule_hint,
            indication_hint=indication_hint,
            speaker_mismatch=speaker_mismatch,
        )


# ---------------------------------------------------------------------------
# Thread-Safe Generational 3-State Circuit Breaker (M2)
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
    """Thread-safe generational 3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN).

    Lock is held only for in-memory state transitions (< 0.005 ms) and NEVER across HTTP I/O.
    """

    def __init__(
        self,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        default_cooldown_sec: float = DEFAULT_CIRCUIT_COOLDOWN_SEC,
        probe_lease_sec: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = failure_threshold
        self.default_cooldown_sec = default_cooldown_sec
        self.probe_lease_sec = max(5.0, float(probe_lease_sec))
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._consecutive_failures = 0
        self._opened_until = 0.0
        self._half_open_probe_in_flight = False
        self._probe_deadline = 0.0
        self._generation = 0

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def acquire(self) -> Tuple[bool, str, int]:
        """Acquire request permission alongside the current generational epoch."""
        now = self._clock()
        with self._lock:
            if self._state == "CLOSED":
                return True, "CLOSED", self._generation
            if self._state == "OPEN":
                if now >= self._opened_until:
                    self._generation += 1
                    self._state = "HALF_OPEN"
                    self._half_open_probe_in_flight = True
                    self._probe_deadline = now + self.probe_lease_sec
                    return True, "HALF_OPEN", self._generation
                return False, "OPEN", self._generation
            # HALF_OPEN: enforce probe lease timeout so hung probes cannot wedge the breaker
            if self._half_open_probe_in_flight:
                if now >= self._probe_deadline:
                    expired_open_until = self._probe_deadline + self.default_cooldown_sec
                    self._generation += 1
                    if now < expired_open_until:
                        self._state = "OPEN"
                        self._opened_until = expired_open_until
                        self._half_open_probe_in_flight = False
                        return False, "OPEN", self._generation
                    self._probe_deadline = now + self.probe_lease_sec
                    return True, "HALF_OPEN", self._generation
                return False, "HALF_OPEN", self._generation
            self._half_open_probe_in_flight = True
            self._probe_deadline = now + self.probe_lease_sec
            return True, "HALF_OPEN", self._generation

    def allow_request(self) -> Tuple[bool, str]:
        """Backward-compatible wrapper returning (allowed, state)."""
        allowed, state, _ = self.acquire()
        return allowed, state

    def record_success(self, generation: Optional[int] = None) -> str:
        now = self._clock()
        with self._lock:
            if generation is not None:
                if generation != self._generation:
                    return self._state
                if self._state == "HALF_OPEN" and now >= self._probe_deadline:
                    return self._state
            if self._state != "CLOSED":
                self._generation += 1
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_until = 0.0
            self._half_open_probe_in_flight = False
            self._probe_deadline = 0.0
            return self._state

    def record_failure(
        self,
        http_status: Optional[int] = None,
        retry_after_sec: Optional[float] = None,
        generation: Optional[int] = None,
    ) -> str:
        now = self._clock()
        with self._lock:
            if generation is not None and generation != self._generation:
                # Monotonic 429 Retry-After extension when already OPEN
                if http_status == 429 and self._state == "OPEN":
                    cooldown = (
                        retry_after_sec
                        if (retry_after_sec is not None and retry_after_sec > 0)
                        else self.default_cooldown_sec
                    )
                    self._opened_until = max(self._opened_until, now + cooldown)
                return self._state

            self._half_open_probe_in_flight = False
            self._probe_deadline = 0.0
            self._consecutive_failures += 1

            # Immediate OPEN trip on HTTP 429
            if http_status == 429:
                cooldown = (
                    retry_after_sec
                    if (retry_after_sec is not None and retry_after_sec > 0)
                    else self.default_cooldown_sec
                )
                if self._state != "OPEN":
                    self._generation += 1
                self._state = "OPEN"
                self._opened_until = max(self._opened_until, now + cooldown)
                return self._state

            # Failed HALF_OPEN probe re-trips OPEN for another cooldown
            if self._state == "HALF_OPEN":
                self._generation += 1
                self._state = "OPEN"
                self._opened_until = now + self.default_cooldown_sec
                return self._state

            # CLOSED: trip OPEN after N consecutive failures
            if self._consecutive_failures >= self.failure_threshold:
                self._generation += 1
                self._state = "OPEN"
                self._opened_until = now + self.default_cooldown_sec
            return self._state


# ---------------------------------------------------------------------------
# Neural NLU Extractor (Google Gemini -> NVIDIA NIM, M2, L1, C5)
# ---------------------------------------------------------------------------


def _read_int_ms_from_env(var_name: str, default_ms: int) -> int:
    raw = os.getenv(var_name, "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return default_ms


class NeuralNLUExtractor:
    """Cascading OpenAI-compatible JSON NLU extractor (Google Gemini -> NVIDIA NIM).

    Uses per-thread requests.Session() keep-alive pooling, split (0.4s, 1.8s) timeout,
    a single monotonic turn budget across failover, generational 3-state circuit
    breakers, and zero-PHI structured logging via rxvoice.nlu.
    Note: True mid-body slow-drip socket preemption requires an async HTTP client
    such as httpx/aiohttp; synchronous requests.Session enforces connect/read bounds.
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
        total_budget_ms: Optional[int] = None,
        connect_timeout_sec: float = DEFAULT_CONNECT_TIMEOUT_SEC,
        clock: Callable[[], float] = time.monotonic,
        data_boundary: Optional[str] = None,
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

        if data_boundary is not None:
            if data_boundary not in VALID_DATA_BOUNDARIES:
                raise ValueError(f"Invalid data_boundary: {data_boundary!r}")
            self.data_boundary = data_boundary
        elif not self.nvidia_api_key and not self.gemini_api_key:
            self.data_boundary = "local"
        else:
            self.data_boundary = "public_cloud"

        resolved_timeout_ms = (
            timeout_ms if timeout_ms is not None else _read_int_ms_from_env("NLU_TIMEOUT_MS", DEFAULT_READ_TIMEOUT_MS)
        )
        read_sec = resolved_timeout_ms / 1000.0
        self.timeout: Tuple[float, float] = (connect_timeout_sec, read_sec)

        budget_ms = (
            total_budget_ms
            if total_budget_ms is not None
            else _read_int_ms_from_env("NLU_TOTAL_BUDGET_MS", DEFAULT_TOTAL_BUDGET_MS)
        )
        self.total_budget_sec: float = max(connect_timeout_sec + read_sec + 0.4, budget_ms / 1000.0)
        self.max_tokens: int = DEFAULT_MAX_TOKENS
        self.max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
        self.max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
        self._clock = clock
        self._thread_local = threading.local()

        probe_lease = max(5.0, connect_timeout_sec + read_sec + 1.0)
        self._breakers: Dict[str, _ProviderCircuitBreaker] = {
            "gemini": _ProviderCircuitBreaker(probe_lease_sec=probe_lease, clock=clock),
            "nvidia_nim": _ProviderCircuitBreaker(probe_lease_sec=probe_lease, clock=clock),
        }

    def is_enabled(self) -> bool:
        return bool(self.nvidia_api_key or self.gemini_api_key)

    def describe_config(self) -> Dict[str, Any]:
        """Return secret-free runtime cascade configuration (L1)."""
        enabled_order = [
            p
            for p in PROVIDER_CASCADE_ORDER
            if (p == "gemini" and self.gemini_api_key) or (p == "nvidia_nim" and self.nvidia_api_key)
        ]
        return {
            "provider_cascade_order": list(PROVIDER_CASCADE_ORDER),
            "enabled_providers": enabled_order,
            "data_boundary": self.data_boundary,
            "gemini_enabled": bool(self.gemini_api_key),
            "gemini_model": self.gemini_model,
            "nvidia_enabled": bool(self.nvidia_api_key),
            "nvidia_model": self.nvidia_model,
            "connect_timeout_sec": self.timeout[0],
            "read_timeout_sec": self.timeout[1],
            "total_budget_sec": self.total_budget_sec,
            "max_tokens": self.max_tokens,
        }

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._thread_local.session = sess
        return sess

    def _build_user_content(self, raw_transcript: str, prior_intent: Optional[str]) -> str:
        # Zero PHI: send ONLY bounded raw_transcript and optional prior_intent enum string
        bounded = (raw_transcript or "")[: self.max_input_chars]
        content = f"Transcript: {bounded}"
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
        allowed_models = (self.gemini_model, self.nvidia_model)
        safe_model = model if model in allowed_models else "unknown"
        safe_latency = float(latency_ms) if (isinstance(latency_ms, (int, float)) and math.isfinite(latency_ms)) else 0.0
        _NLU_LOGGER.warning(
            "NLU provider fallback provider=%s model=%s error_type=%s http_status=%s "
            "latency_ms=%.1f circuit_state=%s fallback_to=%s",
            provider,
            safe_model,
            error_type,
            http_status,
            safe_latency,
            circuit_state,
            fallback_to,
            extra={
                "provider": provider,
                "model": safe_model,
                "error_type": error_type,
                "http_status": http_status,
                "latency_ms": round(safe_latency, 2),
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

        if "items" in parsed:
            if not isinstance(parsed.get("request_words", ""), str):
                return None
            from .semantic import unpack
            parsed = unpack(parsed)

        if "names" in parsed:
            strength = parsed["strength"].strip().lower()
            match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z%]+)",strength)
            esc = parsed["escalation"]
            return NLUFrame("", parsed["intent"], source=provider, latency_ms=latency_ms,
                rx_id=next(iter(parsed["rx"]),None), all_rx_ids=parsed["rx"],
                target_drugs=parsed["names"], negated_drugs=parsed["negated"],
                co_drugs_asked=parsed["other"], form_role=parsed["form"],
                clinical_escalation=esc, emergency_signal=esc.startswith("emergency"),
                handoff_requested=esc=="pharmacist_handoff" or parsed["intent"]=="handoff",
                request_words=parsed.get("request_words", ""),
                product_count=len(parsed["names"]),
                uncertain=parsed["uncertain"] or bool(strength and not match),
                requested_strength=StrengthSpec(float(match[1]),match[2]) if match else None,
                schedule_hint=parsed.get("schedule_hint", ""),
                indication_hint=parsed.get("indication_hint", ""),
                speaker_mismatch=bool(parsed.get("speaker_mismatch", False)))

        # Strict type & finiteness checks (C4)
        raw_em = parsed.get("emergency_signal", False)
        em_sig = raw_em if isinstance(raw_em, bool) else False

        raw_ho = parsed.get("handoff_requested", False)
        ho_req = raw_ho if isinstance(raw_ho, bool) else False

        raw_conf = parsed.get("confidence", 1.0)
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) and math.isfinite(raw_conf):
            conf = float(raw_conf)
        else:
            conf = 0.0

        raw_esc = parsed.get("clinical_escalation", "none")
        esc = str(raw_esc).strip().lower() if isinstance(raw_esc, str) else "none"
        if esc not in VALID_ESCALATION_ROUTES:
            esc = "none"

        req_strength: Optional[StrengthSpec] = None
        raw_strength = parsed.get("requested_strength")
        if isinstance(raw_strength, dict):
            try:
                raw_val = raw_strength["value"]
                if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and math.isfinite(raw_val):
                    val = float(raw_val)
                    unit = str(raw_strength["unit"]).lower().strip()
                    unit = _UNIT_ALIASES.get(unit, unit)
                    if val > 0 and unit in VALID_STRENGTH_UNITS:
                        req_strength = StrengthSpec(value=val, unit=unit)
            except (KeyError, TypeError, ValueError):
                req_strength = None

        return NLUFrame(
            cleaned_text=str(parsed.get("cleaned_text") or ""),
            intent=str(parsed.get("intent") or "unknown"),
            emergency_signal=em_sig,
            handoff_requested=ho_req,
            rx_id=str(parsed["rx_id"]) if isinstance(parsed.get("rx_id"), str) and parsed.get("rx_id") else None,
            target_drugs=[str(x) for x in parsed["target_drugs"] if isinstance(x, str)]
            if isinstance(parsed.get("target_drugs"), list)
            else [],
            negated_drugs=[str(x) for x in parsed["negated_drugs"] if isinstance(x, str)]
            if isinstance(parsed.get("negated_drugs"), list)
            else [],
            co_drugs_asked=[str(x) for x in parsed["co_drugs_asked"] if isinstance(x, str)]
            if isinstance(parsed.get("co_drugs_asked"), list)
            else [],
            requested_strength=req_strength,
            layman_symptom_or_class=(
                str(parsed["layman_symptom_or_class"])
                if isinstance(parsed.get("layman_symptom_or_class"), str) and parsed.get("layman_symptom_or_class")
                else None
            ),
            confidence=conf,
            source=provider,
            latency_ms=round(latency_ms, 3),
            clinical_escalation=esc,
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
        allowed, circuit_state, gen = breaker.acquire()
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
        settled = False
        try:
            try:
                resp = session.post(url, headers=headers, json=payload, timeout=self.timeout)
            except requests.Timeout:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                new_state = breaker.record_failure(generation=gen)
                settled = True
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
                new_state = breaker.record_failure(generation=gen)
                settled = True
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
                new_state = breaker.record_failure(
                    http_status=status_code, retry_after_sec=retry_after, generation=gen
                )
                settled = True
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

            raw_content_bytes = getattr(resp, "content", None)
            if isinstance(raw_content_bytes, (bytes, bytearray)) and len(raw_content_bytes) > self.max_response_bytes:
                new_state = breaker.record_failure(generation=gen)
                settled = True
                self._log_fallback(
                    provider=provider,
                    model=model,
                    error_type="response_too_large",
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
                new_state = breaker.record_failure(generation=gen)
                settled = True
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
                new_state = breaker.record_failure(generation=gen)
                settled = True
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

            breaker.record_success(generation=gen)
            settled = True
            return frame
        finally:
            if not settled:
                breaker.record_failure(generation=gen)

    def extract(
        self,
        raw_transcript: str,
        prior_intent: Optional[str] = None,
    ) -> Optional[NLUFrame]:
        """Attempt Google Gemini primary, then cascade to NVIDIA NIM within total turn budget."""
        self._thread_local.last_fallback_reason = None
        user_content = self._build_user_content(raw_transcript, prior_intent)
        deadline = self._clock() + self.total_budget_sec

        if self.gemini_api_key:
            gemini_url = f"{self.gemini_base_url.rstrip('/')}/chat/completions"
            gemini_headers = {
                "Authorization": f"Bearer {self.gemini_api_key}",
                "Content-Type": "application/json",
            }
            from .semantic import PROMPT, schema
            gemini_payload = {
                "model": self.gemini_model,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "reasoning_effort": "minimal",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "request",
                        "strict": True,
                        "schema": schema(VALID_INTENTS,VALID_ESCALATION_ROUTES),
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
            if (deadline - self._clock()) < 0.6:
                self._log_fallback(
                    provider="nvidia_nim",
                    model=self.nvidia_model,
                    error_type="budget_exhausted",
                    http_status=None,
                    latency_ms=0.0,
                    circuit_state=self._breakers["nvidia_nim"].state,
                    fallback_to="deterministic",
                )
                return None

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
                "max_tokens": self.max_tokens,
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
# Deterministic Post-Validator & Monotonic Reconciler (C4)
# ---------------------------------------------------------------------------


def _build_transcript_tokens(text: str) -> List[str]:
    low = _split_stuck_dose_units(text.lower())
    words = re.findall(r"[a-zA-Z0-9-]+", low)
    tokens = list(words)
    for n in (2, 3, 4):
        for i in range(len(words) - n + 1):
            span = words[i : i + n]
            tokens.append(" ".join(span))
            tokens.append("".join(span))
    return tokens


def _is_layman_drug_match(drug: str, text_low: str, kg: Optional[PharmacyKG]) -> bool:
    if kg is None:
        return False
    canon = kg.canonicalize(drug)
    if not canon:
        return False
    return kg.resolve_layman_drugs(text_low, [canon]) is not None


def _ground_drug_list(
    drugs: List[str],
    cleaned_transcript: str,
    transcript_tokens: List[str],
    kg: Optional[PharmacyKG],
) -> List[str]:
    """Quote-verified substring span grounding against clean_disfluencies(raw_transcript) (C4)."""
    clean_low = cleaned_transcript.lower()
    grounded: List[str] = []
    seen: Set[str] = set()

    for raw_item in drugs:
        if not isinstance(raw_item, str):
            continue
        item = raw_item.strip().lower()
        if not item:
            continue

        # 1. LASA auto-correction guard: if the LLM rewrote a verbatim LASA drug into its twin,
        # restore the verbatim drug actually spoken in the cleaned transcript.
        if kg is not None and not re.search(rf"\b{re.escape(item)}\b", clean_low):
            for edge in kg.get_lasa_neighbors(item):
                if re.search(rf"\b{re.escape(edge.other)}\b", clean_low):
                    item = edge.other
                    break

        # 2. Verbatim quote check in cleaned_text (drops retracted Shriberg self-repairs)
        # or high-similarity split/ASR grounding or guarded layman resolution.
        is_verbatim = bool(re.search(rf"\b{re.escape(item)}\b", clean_low))
        best_sim = 1.0 if is_verbatim else max(
            (difflib.SequenceMatcher(None, item, tok).ratio() for tok in transcript_tokens),
            default=0.0,
        )
        if is_verbatim or best_sim >= 0.78 or _is_layman_drug_match(item, clean_low, kg):
            if item not in seen:
                seen.add(item)
                grounded.append(item)

    return grounded


def _digits_present_in_transcript(digits: str, raw_transcript: str) -> bool:
    if not digits:
        return False
    normalized = _normalize_spoken_rx_digits(raw_transcript)
    prepped = _split_stuck_dose_units(normalized)
    no_doses = re.sub(
        r"(?:\b\d+(?:\.\d+)?|\B\.\d+)\s*(?:mg|mcg|ug|µg|μg|g|ml|iu|meq|%|milligrams?|micrograms?|grams?|milliliters?)\b",
        " ",
        prepped,
        flags=re.IGNORECASE,
    )
    collapsed_spaces = re.sub(r"(?<=[0-9])\s+(?=[0-9])", "", no_doses)
    collapsed_hyphens = re.sub(r"(?<=[0-9])[\s-]+(?=[0-9])", "", no_doses)
    pat = rf"(?<![0-9]){re.escape(digits)}(?![0-9])"
    return bool(re.search(pat, collapsed_spaces) or re.search(pat, collapsed_hyphens))


def _number_present_in_transcript(val: float, raw_transcript: str) -> bool:
    normalized = _normalize_spoken_rx_digits(raw_transcript)
    num_strs = {f"{val:g}"}
    if val == int(val):
        num_strs.add(str(int(val)))
    elif 0 < val < 1:
        num_strs.add(f"{val:g}".lstrip("0"))
    return any(ns in normalized for ns in num_strs)


_CONFLICTING_DETERMINISTIC_INTENTS: FrozenSet[str] = frozenset({
    "cancel",
    "discontinue_or_stop",
    "transfer",
    "status",
    "dosage_info",
    "interaction_query",
    "handoff",
    "complaint",
    "emergency",
})


def post_validate_nlu_frame(
    frame: NLUFrame,
    raw_transcript: str,
    kg: Optional[PharmacyKG] = None,
    patient_rx_ids: Optional[List[str]] = None,
    patient_rx_drugs: Optional[List[str]] = None,
    prior_intent: Optional[str] = None,
) -> NLUFrame:
    """Deterministically validate, ground, and monotonically reconcile every neural NLUFrame (C4)."""
    # 1. Always derive cleaned_text deterministically (never trusting LLM-rewritten cleaned_text)
    cleaned_text = clean_disfluencies(raw_transcript or "")
    det = DeterministicNLUExtractor(kg=kg).extract(
        raw_transcript,
        prior_intent=None,  # keep raw det_intent for abstention vs conflict check
        patient_rx_ids=patient_rx_ids,
        patient_rx_drugs=patient_rx_drugs,
    )

    # 2. Strict enum, bool & finiteness guards
    neural_intent = frame.intent.strip().lower() if isinstance(frame.intent, str) else "unknown"
    if neural_intent not in VALID_INTENTS | {"early_inquiry","past"}:
        neural_intent = "unknown"

    raw_conf = frame.confidence
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) and math.isfinite(raw_conf):
        confidence = max(0.0, min(1.0, float(raw_conf)))
    else:
        confidence = 0.0

    emergency_signal = (isinstance(frame.emergency_signal, bool) and frame.emergency_signal) or (
        neural_intent == "emergency"
    ) or det.emergency_signal
    handoff_requested = (isinstance(frame.handoff_requested, bool) and frame.handoff_requested) or (
        neural_intent == "handoff"
    ) or det.handoff_requested

    raw_esc = getattr(frame, "clinical_escalation", "none")
    escalation = raw_esc.strip().lower() if isinstance(raw_esc, str) else "none"
    if escalation not in VALID_ESCALATION_ROUTES:
        escalation = "none"
    if escalation == "none":
        if emergency_signal:
            escalation = "emergency_911"
        elif handoff_requested:
            escalation = "pharmacist_handoff"
        elif det.clinical_escalation != "none":
            escalation = det.clinical_escalation

    # Ground layman phrase strictly against PharmacyKG + cleaned_text
    layman: Optional[str] = None
    if isinstance(frame.layman_symptom_or_class, str) and frame.layman_symptom_or_class.strip():
        cand_layman = frame.layman_symptom_or_class.strip().lower()
        if kg is not None and cand_layman in kg.layman_index:
            if re.search(rf"\b{re.escape(cand_layman)}\b", cleaned_text.lower()):
                layman = cand_layman
    if layman is None:
        layman = det.layman_symptom_or_class

    # 3. Rx-ID grounding check against positive-syntax det.all_rx_ids (C4, C13)
    det_rx_id = det.rx_id
    det_rx_map = {rid.upper().strip(): rid for rid in (det.all_rx_ids or []) if rid and rid.strip()}
    raw_rx_id: Optional[str] = (
        frame.rx_id.strip() if isinstance(frame.rx_id, str) and frame.rx_id.strip() else None
    )
    if raw_rx_id is not None:
        matched_det = det_rx_map.get(raw_rx_id.upper())
        rx_id = matched_det if matched_det is not None else det_rx_id
    else:
        rx_id = det_rx_id

    # 4. Dose-strength grounding check
    det_strength = det.requested_strength
    validated_strength: Optional[StrengthSpec] = None
    if isinstance(frame.requested_strength, StrengthSpec):
        canon_unit = _UNIT_ALIASES.get(frame.requested_strength.unit.lower().strip())
        val = frame.requested_strength.value
        if canon_unit and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0:
            validated_strength = StrengthSpec(value=float(val), unit=canon_unit)

    if det_strength is not None:
        if (
            validated_strength is None
            or abs(validated_strength.value - det_strength.value) > 1e-6
            or validated_strength.unit != det_strength.unit
        ):
            validated_strength = det_strength
    elif validated_strength is not None:
        if not _number_present_in_transcript(validated_strength.value, cleaned_text):
            validated_strength = None

    # 5. Quote-verified substring grounding + monotonic union with deterministic extraction (C4)
    transcript_tokens = _build_transcript_tokens(cleaned_text)
    neural_targets = _ground_drug_list(frame.target_drugs, cleaned_text, transcript_tokens, kg)
    neural_negated = _ground_drug_list(frame.negated_drugs, cleaned_text, transcript_tokens, kg)
    neural_co = _ground_drug_list(frame.co_drugs_asked, cleaned_text, transcript_tokens, kg)

    def _canon_for_dedup(term: str) -> str:
        return (kg.canonicalize(term) or term.lower().strip()) if kg is not None else term.lower().strip()

    final_negated = list(dict.fromkeys(neural_negated + det.negated_drugs))
    neg_canons = {_canon_for_dedup(d) for d in final_negated}

    merged_targets = list(dict.fromkeys(neural_targets + det.target_drugs))
    final_targets = []
    id_tokens = {_id_token(code) for code in det.all_rx_ids}
    seen = set(neg_canons)
    for term in merged_targets:
        if _id_token(term) in id_tokens:
            continue
        canonical = _canon_for_dedup(term)
        if canonical not in seen:
            final_targets.append(term)
            seen.add(canonical)
    from .knowledge_graph import _DOSAGE_FORM_TOKENS
    form_terms = set(_DOSAGE_FORM_TOKENS) | {"liquid"}
    role = frame.form_role
    # Preserve an unnamed product as a question; never delete a possible second request.
    words = set(_build_transcript_tokens(cleaned_text))
    if any(t in form_terms for t in neural_targets) or any(
            m.kind == "oov_candidate" and m.surface.lower() in form_terms
            for m in det.drug_mentions):
        role = "unresolved"
    if role=="change" and not words.intersection(form_terms) and det.requested_strength and (
            frame.requested_strength and frame.requested_strength.value==det.requested_strength.value
            and _UNIT_ALIASES.get(frame.requested_strength.unit)==det.requested_strength.unit
            and _EDIT_MARKER_RE.search(raw_transcript)):
        role="none"
    if role=="modifier" and not neural_targets:
        role="unresolved"


    merged_co = list(dict.fromkeys(neural_co + det.co_drugs_asked))
    final_co = [d for d in merged_co if _canon_for_dedup(d) not in neg_canons]

    # 6. Monotonic Intent Reconciler (C4)
    intent = neural_intent
    if intent=="refill" and frame.uncertain and det.intent=="dosage_info":
        intent="unknown"
    elif intent == "refill":
        if det.intent == "cancel" and neural_targets and neural_negated and (
                {_canon_for_dedup(t) for t in neural_targets}.isdisjoint(
                    {_canon_for_dedup(t) for t in neural_negated})):
            # No inferred authorization when clause scope is disputed.
            intent = "unknown"
            role = "conflict"
        elif det.intent in _CONFLICTING_DETERMINISTIC_INTENTS:
            intent = det.intent
        elif det.preemption_flags or confidence < 0.70:
            intent = "unknown"
        elif det.intent == "unknown" and not (final_targets or rx_id or layman or det.raw_drug_mentions):
            # Rogue neural "refill" on zero pharmacy entities ("what is the weather") -> veto!
            intent = "unknown"
    elif intent == "unknown":
        if det.intent != "unknown":
            intent = det.intent
        elif prior_intent in VALID_INTENTS:
            intent = prior_intent

    # Ground zero-PHI contextual reference hints against raw/cleaned transcript
    from .semantic import VALID_SCHEDULE_HINTS
    raw_sched = frame.schedule_hint.strip().lower() if isinstance(frame.schedule_hint, str) else ""
    final_schedule_hint = det.schedule_hint or (raw_sched if raw_sched in VALID_SCHEDULE_HINTS else "")
    raw_ind = frame.indication_hint.strip().lower() if isinstance(frame.indication_hint, str) else ""
    grounded_ind = ""
    if raw_ind and (
        re.search(rf"\b{re.escape(raw_ind)}\b", cleaned_text.lower())
        or re.search(rf"\b{re.escape(raw_ind)}\b", (raw_transcript or "").lower())
    ):
        grounded_ind = raw_ind
    final_indication_hint = grounded_ind or det.indication_hint or (layman or "")
    final_speaker_mismatch = (
        (isinstance(frame.speaker_mismatch, bool) and frame.speaker_mismatch)
        or det.speaker_mismatch
    )

    return NLUFrame(
        cleaned_text=cleaned_text,
        intent=intent,
        emergency_signal=emergency_signal,
        handoff_requested=handoff_requested,
        rx_id=rx_id,
        target_drugs=final_targets,
        negated_drugs=final_negated,
        co_drugs_asked=final_co,
        requested_strength=validated_strength,
        layman_symptom_or_class=layman,
        confidence=confidence,
        source=frame.source,
        latency_ms=frame.latency_ms,
        clinical_escalation=escalation,
        raw_drug_mentions=det.raw_drug_mentions,
        all_rx_ids=det.all_rx_ids,
        drug_mentions=det.drug_mentions,
        quantity_exprs=det.quantity_exprs,
        has_invalid_quantity=det.has_invalid_quantity,
        preemption_flags=det.preemption_flags,
        reported_allergy_or_reaction=det.reported_allergy_or_reaction,
        request_words=frame.request_words,
        original=raw_transcript, form_role=role, product_count=frame.product_count,
        inquiry_only=det.intent=="early_inquiry" or neural_intent=="early_inquiry",
        uncertain=(frame.uncertain or len(frame.all_rx_ids) > 1 or
                   (intent == "unknown" and validated_strength is not None and
                    bool(neural_targets) and kg is not None and
                    not any(kg.canonicalize(t) for t in neural_targets))),
        schedule_hint=final_schedule_hint,
        indication_hint=final_indication_hint,
        speaker_mismatch=final_speaker_mismatch,
    )


# ---------------------------------------------------------------------------
# Hybrid Orchestrator (Google Gemini -> NVIDIA NIM -> Deterministic + Post-Validator)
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

    @property
    def data_boundary(self) -> str:
        if self.neural is None or not self.neural.is_enabled():
            return self.deterministic.data_boundary
        return getattr(self.neural, "data_boundary", "public_cloud")

    def extract(
        self,
        raw_transcript: str,
        prior_intent: Optional[str] = None,
        patient_rx_ids: Optional[List[str]] = None,
        patient_rx_drugs: Optional[List[str]] = None,
    ) -> NLUFrame:
        if self.neural is not None and self.neural.is_enabled():
            neural_frame = self.neural.extract(raw_transcript, prior_intent=prior_intent)
            if neural_frame is not None:
                return post_validate_nlu_frame(
                    neural_frame,
                    raw_transcript,
                    kg=self.kg,
                    patient_rx_ids=patient_rx_ids,
                    patient_rx_drugs=patient_rx_drugs,
                    prior_intent=prior_intent,
                )

        fallback = self.deterministic.extract(
            raw_transcript,
            prior_intent=prior_intent,
            patient_rx_ids=patient_rx_ids,
            patient_rx_drugs=patient_rx_drugs,
        )
        if self.neural is not None and getattr(self.neural, "gemini_api_key", None):
            fallback.request_words = ""
        return fallback


__all__ = [
    "ComboQty",
    "DEFAULT_CIRCUIT_COOLDOWN_SEC",
    "DEFAULT_CIRCUIT_FAILURE_THRESHOLD",
    "DEFAULT_CONNECT_TIMEOUT_SEC",
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MAX_INPUT_CHARS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_NVIDIA_BASE_URL",
    "DEFAULT_NVIDIA_MODEL",
    "DEFAULT_READ_TIMEOUT_MS",
    "DEFAULT_TOTAL_BUDGET_MS",
    "DeterministicNLUExtractor",
    "DrugMention",
    "HybridNLUExtractor",
    "InvalidOrAmbiguousQty",
    "NLUFrame",
    "NLU_JSON_SCHEMA",
    "NeuralNLUExtractor",
    "PROVIDER_CASCADE_ORDER",
    "QuantityExpr",
    "RatioQty",
    "SYSTEM_PROMPT",
    "ScalarQty",
    "StrengthSpec",
    "VALID_DATA_BOUNDARIES",
    "VALID_ESCALATION_ROUTES",
    "VALID_INTENTS",
    "VALID_STRENGTH_UNITS",
    "_ProviderCircuitBreaker",
    "clean_disfluencies",
    "compare_quantities",
    "detect_intent",
    "detect_intent_with_flags",
    "extract_all_rx_ids",
    "extract_all_strengths",
    "extract_quantity_exprs",
    "extract_requested_strength",
    "extract_rx_id",
    "post_validate_nlu_frame",
    "resolve_drugs",
    "scan_drug_mentions",
]
