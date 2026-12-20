"""Deterministic Gate 0 emergency and human-handoff reflex for RxVoice.

Evaluates a structural normalized view of the raw STT transcript before
disfluency wiping, patient lookup, or authentication so life-threatening
symptoms are never masked or delayed. Zero network or database calls; optional
in-RAM PharmacyKG grounding (< 0.5 ms).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Tuple

if TYPE_CHECKING:
    from .knowledge_graph import PharmacyKG

# Clause splitter: splits on sentence punctuation and strong contrastive conjunctions.
# Commas remain inside clauses so list-negation and comma-aware direct negation work accurately.
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+|\b(?:but|however|although|though)\b")
_WHITESPACE_RE = re.compile(r"\s+")

# Structural text normalization mappings (C1)
_TYPO_APOSTROPHE_TRANS = str.maketrans({
    "\u2019": "'",
    "\u2018": "'",
    "\u02bc": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
    "\u202f": " ",
})

_CONTRACTIONS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bcan\s+not\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bcouldn't\b"), "could not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhadn't\b"), "had not"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\bi've\b"), "i have"),
)

# Forward-governing educational frames (ConText Directionality, C1)
_EDUCATIONAL_FRAME_RE = re.compile(
    r"\b(?:does\s+\w+\s+cause|can\s+\w+\s+cause|is\s+\w+\s+a\s+side\s+effect|"
    r"side\s+effects?\s+of|label\s+warns?|leaflet\s+warns?|watch\s+out\s+for|"
    r"prevent\s+(?:a\s+)?(?:stroke|heart\s+attack|bleeding|seizures?)|"
    r"in\s+case\s+of\s+(?:an?\s+)?(?:overdose|emergency)|"
    r"what\s+happens\s+if\s+(?:someone|you)|"
    r"risk\s+of\s+(?:bleeding|stroke|anaphylaxis|heart\s+attack))\b",
    re.IGNORECASE,
)

_EDU_SCOPE_BREAK_RE = re.compile(
    r"\b(?:i\s+am|i\s+have|i\s+took|i\s+swallowed|she\s+is|she\s+stopped|"
    r"he\s+is|he\s+stopped|because\s+i|right\s+now|currently)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_ACTIVE_RE = re.compile(
    r"\b(?:i\s+am|i\s+have|i\s+took|i\s+swallowed|"
    r"my\s+\w+\s+(?:is|are|feels?|hurts?))\b",
    re.IGNORECASE,
)

_HISTORICAL_RE = re.compile(
    r"\b(?:(?:many\s+|several\s+|\d+\s+)?(?:years?|months?)\s+ago|last\s+year|"
    r"in\s+(?:19|20)\d{2}|history\s+of|used\s+to\s+have)\b",
    re.IGNORECASE,
)

_ACTIVE_PRESENT_CUE_RE = re.compile(
    r"\b(?:right\s+now|currently|today|just\s+started|starting\s+now)\b",
    re.IGNORECASE,
)

# Valence-aware 2-Tier ConText Negation Filters (C1)
_META_NEG_RE = re.compile(
    r"\b(?:not\s+that|did\s+not\s+say|never\s+said|not\s+saying)\b",
    re.IGNORECASE,
)

# Tier A: List-Negators (can span commas over noun phrases up to 8 words unless broken)
_LIST_NEG_TRIGGER_RE = re.compile(
    r"\b(?:(?:do|does|did)\s+not\s+have|"
    r"(?:is|are|am|was|were)\s+not\s+(?:having|experiencing)|"
    r"never\s+had|neither|nor|without|no)\b",
    re.IGNORECASE,
)

_LIST_NEG_BREAK_RE = re.compile(
    r"\b(?:is|are|am|was|were|has|have|had|can|cannot|could|will|did|do|does|"
    r"stopped|started|turned|collapsed|fainted|passed\s+out|feel|feels|think|took|swallowed)\b|"
    r"(?:,|\band\b)\s*(?:i|he|she|we|they|my|his|her|their)\b",
    re.IGNORECASE,
)

# Tier B: Direct Verb-Negators (govern only pathology predicates, 0-3 words, NEVER cross comma)
_DIRECT_VERB_NEG_RE = re.compile(
    r"\b(?:(?:did|do|does|is|are|am|was|were|has|have|had)\s+not|never|not)\b",
    re.IGNORECASE,
)

# Linguistic Pseudo-Negation pivots (ConText)
_PSEUDO_NEG_BETWEEN_RE = re.compile(r"\b(?:this|these|such)\b", re.IGNORECASE)
_PSEUDO_NEG_AFTER_RE = re.compile(
    r"\b(?:like\s+this|this\s+(?:bad|severe|intense|hard)|until\b|before\s+(?:today|now))\b",
    re.IGNORECASE,
)

# Structured Post-Negation ONLY (never "has stopped")
_STRUCTURED_POST_NEG_RE = re.compile(
    r"^\s*(?::\s*(?:no|none|negative|absent)|\?\s*(?:no|none))\b",
    re.IGNORECASE,
)

# Voice-first response templates (<= 35 words each, no markdown)
_RESP_911_GENERAL = (
    "This sounds like a medical emergency. Please hang up and call 911 immediately."
)
_RESP_911_ANAPHYLAXIS = (
    "This sounds like a severe allergic reaction. If you have a prescribed epinephrine "
    "auto-injector, follow your emergency action plan, then hang up and call 911 immediately."
)
_RESP_911_988_INGESTION = (
    "Please hang up and call 911 right away for immediate medical help. "
    "You can also call or text 988 for free, confidential support."
)
_RESP_988 = (
    "I hear that you are going through a difficult time. Please call or text 988 "
    "to reach the Suicide and Crisis Lifeline right now, or call 911 if you are "
    "in immediate danger."
)
_RESP_POISON_CONTROL = (
    "Do not take another dose. Please call Poison Control immediately at "
    "1-800-222-1222, or call 911 right away if you feel dizzy, faint, or have "
    "trouble breathing."
)
_RESP_PHARMACIST_HANDOFF = (
    "Please contact a pharmacist directly. I cannot transfer calls or arrange a live consultation."
)


@dataclass(frozen=True)
class EmergencyMatch:
    """Structured result from Gate 0 emergency and handoff evaluation."""

    action: str  # "emergency_911" | "emergency_988" | "emergency_poison_control" | "pharmacist_handoff"
    category: str
    priority: int  # 1 (911) < 2 (988) < 3 (poison_control) < 4 (pharmacist_handoff)
    matched_rule: str
    response_text: str
    critical_tokens: List[str]


class _RuleSpec(NamedTuple):
    category: str
    rule_id: str
    pattern: re.Pattern[str]
    valence: str = "pathology"  # "pathology" | "vital_loss"


# ---------------------------------------------------------------------------
# Priority 1: emergency_911 (Categories 1-6)
# ---------------------------------------------------------------------------

_AIRWAY_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "airway",
        "airway_cannot_breathe",
        re.compile(
            r"\b(?:cannot|unable\s+to)\s+(?:\w+\s+){0,2}(?:breathe|breathing|"
            r"catch\s+(?:my|his|her|their)\s+breath|get\s+(?:any\s+)?air)\b|"
            r"\b(?:can\s+barely\s+breathe|cannot\s+get\s+(?:any\s+)?air)\b"
        ),
        valence="vital_loss",
    ),
    _RuleSpec(
        "airway",
        "airway_breathing_difficulty",
        re.compile(
            r"\b(?:hard\s+to|trouble|difficulty|struggling\s+to)\s+"
            r"(?:\w+\s+){0,2}(?:breathe|breathing|catch\s+(?:my|his|her|their)\s+breath)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "airway",
        "airway_not_breathing",
        re.compile(
            r"\b(?:stopped\s+breathing|breathing\s+(?:has\s+)?stopped|"
            r"(?:is|are|am|was|were)\s+not\s+breathing|not\s+breathing)\b"
        ),
        valence="vital_loss",
    ),
    _RuleSpec(
        "airway",
        "airway_struggling_for_air",
        re.compile(r"\bstruggling\s+for\s+air\b"),
        valence="pathology",
    ),
    _RuleSpec(
        "airway",
        "airway_acute_distress",
        re.compile(r"\b(?:gasping\s+for\s+air|choking|suffocating)\b"),
        valence="pathology",
    ),
    _RuleSpec(
        "airway",
        "airway_cyanosis",
        re.compile(
            r"\b(?:lips?|face|skin|fingers?)\s+(?:(?:are|is|was|were)\s+)?"
            r"(?:turning|turned|look(?:ing)?)\s+(?:blue|gray|grey|purple)\b|"
            r"\b(?:lips?|face|skin|fingers?)\s+(?:are|is|was|were)\s+(?:blue|gray|grey|purple)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "airway",
        "airway_severe_wheezing",
        re.compile(r"\b(?:severe|cannot\s+stop)\s+wheezing\b"),
        valence="pathology",
    ),
    _RuleSpec(
        "airway",
        "airway_acute_sob",
        re.compile(
            r"\b(?:sudden|severe|extreme|acute)\s+shortness\s+of\s+breath\b|"
            r"\bshort\s+of\s+breath\s+(?:right\s+now|and\s+(?:dizzy|faint|chest|cannot))\b"
        ),
        valence="pathology",
    ),
)

_ANAPHYLAXIS_HIVES_BASE_RE = re.compile(
    r"\b(?:hives|welts|allergic\s+reaction)\b"
)
_ANAPHYLAXIS_COOCCUR_RE = re.compile(
    r"\b(?:breathe|breathing|swell(?:ing|ed)?|swollen|throat|tongue|lips?|dizzy|faint(?:ed|ing)?|lightheaded)\b"
)

_CANNOT_SWALLOW_RE = re.compile(
    r"\b(?:cannot|unable\s+to|hard\s+to)\s+swallow\b"
)
_DOSAGE_FORM_SWALLOW_TARGET_RE = re.compile(
    r"\b(?:cannot|unable\s+to|hard\s+to)\s+swallow\s+(?:\w+\s+){0,3}"
    r"(?:pills?|tablets?|capsules?|caplets?|meds?|medication|medicine|vitamins?)\b"
)
_LARYNGEAL_COOCCUR_RE = re.compile(
    r"\b(?:hoarse(?:ness)?|throat|tongue|swell(?:ing|ed)?|swollen|drool(?:ing)?|saliva|"
    r"breathe|breathing|airway|chok(?:ing|e))\b"
)

# EpiPen syntactic precedence (H1)
_EPIPEN_MENTION_RE = re.compile(r"\b(?:epipen|epinephrine\s+auto-?injector)\b")
_EPIPEN_ACUTE_COOCCUR_RE = re.compile(
    r"\b(?:swell(?:ing|ed)?|swollen|hives|welts|cannot\s+breathe|not\s+breathing|"
    r"stung|sting|allergic\s+reaction|collapsed|throat|tongue)\b"
)
_EPIPEN_SUPPLY_OR_TRAINING_RE = re.compile(
    r"\b(?:how\s+(?:do\s+i|to)|show\s+me\s+(?:how\s+)?to|teach\s+me\s+(?:how\s+)?to|"
    r"instructions?\s+(?:for|on)|refill|renew|prescription|rx|cost|price|how\s+much|"
    r"insurance|covered|coverage|copay|for\s+school|expired|backup|spare|replace(?:ment)?)\b|"
    r"\bneed\s+to\s+(?!use\b|inject\b|give\b|administer\b|shoot\b)[a-z]+\b"
)
_EPIPEN_ADMIN_OR_NEED_RE = re.compile(
    r"\b(?:use|using|used|inject|injecting|give|giving|administer|administering|shoot)\b|"
    r"\bneed\s+(?:my|an|the)\s+(?:epipen|epinephrine\s+auto-?injector)\b"
)

_ANAPHYLAXIS_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_throat_swelling",
        re.compile(
            r"\b(?:throat|tongue|lips?|face|mouth|airway|uvula)\s+(?:\w+\s+){0,4}"
            r"(?:swell(?:ing|ed)?|swollen|closing(?:\s+up)?|tight(?:ening)?|puffy)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_swelling_reverse",
        re.compile(
            r"\b(?:swell(?:ing|ed)?|swollen|puffy)\s+(?:in\s+|of\s+)?(?:my\s+|the\s+)?"
            r"(?:throat|tongue|lips?|face|airway)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_explicit_event",
        re.compile(
            r"\b(?:having|experiencing|in)\s+(?:an?\s+)?(?:anaphylaxis|anaphylactic\s+(?:shock|reaction))\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_severe_hives",
        re.compile(
            r"\b(?:(?:severe|bad)\s+allergic\s+reaction|broke\s+out\s+in\s+hives)\b"
        ),
        valence="pathology",
    ),
)

_CARDIAC_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "cardiac",
        "cardiac_chest_pain",
        re.compile(
            r"\bchest\s+(?:\w+\s+){0,3}"
            r"(?:pain|pressure|tightness|tight|crushing|squeezing|heaviness|heavy|hurts?|hurting|burning)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_pain_in_chest",
        re.compile(
            r"\b(?:pain|pressure|tightness|crushing|squeezing)\s+(?:in\s+)?(?:my\s+|the\s+)?chest\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_heart_stopped",
        re.compile(r"\b(?:my|his|her|their)?\s*heart\s+(?:has\s+)?stopped\b"),
        valence="vital_loss",
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_heart_attack_active",
        re.compile(
            r"\b(?:having|experiencing|just\s+had|had)\s+(?:a\s+)?heart\s+attack\b|"
            r"\bchest\s+pain\s+.*(?:jaw|arm|neck|back)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_radiating_pain",
        re.compile(
            r"\b(?:pain|numbness)\s+(?:radiating|spreading|shooting)\s+(?:to|down|into)\s+"
            r"(?:my\s+)?(?:left\s+arm|jaw|neck)\b"
        ),
        valence="pathology",
    ),
)

_STROKE_NEURO_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "stroke_neuro",
        "stroke_facial_droop",
        re.compile(
            r"\b(?:face|facial)\s+(?:\w+\s+){0,2}(?:droop(?:ing|ed)?|numb(?:ness)?)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_cannot_speak",
        re.compile(r"\b(?:cannot|unable\s+to)\s+speak\b"),
        valence="vital_loss",
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_speech_confusion",
        re.compile(r"\b(?:slurred\s+speech|sudden\s+confusion)\b"),
        valence="pathology",
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_limb_weakness",
        re.compile(
            r"\b(?:arm|leg|one\s+side)\s+(?:\w+\s+){0,3}"
            r"(?:weak(?:ness)?|numb(?:ness)?|cannot\s+move|paralyzed)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_explicit",
        re.compile(
            r"\b(?:having\s+a\s+stroke|think\s+(?:i\s+am|he'?s|she'?s|he\s+is|she\s+is)\s+having\s+a\s+stroke)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "stroke_neuro",
        "neuro_will_not_wake",
        re.compile(r"\bwill\s+not\s+wake\s+up\b"),
        valence="vital_loss",
    ),
    _RuleSpec(
        "stroke_neuro",
        "neuro_seizure_syncope",
        re.compile(
            r"\b(?:(?:having|just\s+had|had)\s+(?:a\s+)?seizures?|seizing|convulsing|convulsion)\b"
            r"(?!\s+(?:medicine|medication|meds|pills?|tablets?|drug|refill|disorder|history))|"
            r"\b(?:unresponsive|passed\s+out|fainted|collapsed|lost\s+consciousness|"
            r"(?:dizzy|lightheaded)\s+and\s+fainting|currently\s+fainting|keep\s+fainting)\b"
        ),
        valence="pathology",
    ),
)

_HEMORRHAGE_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_vomiting_blood",
        re.compile(
            r"\b(?:coughing\s+up|vomiting|throwing\s+up|spitting\s+up)\s+(?:\w+\s+){0,2}blood\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_gi_bleed",
        re.compile(
            r"\b(?:coffee[\s-]ground\s+vomit|black\s+tarry\s+stools?|bloody\s+stools?|"
            r"rectal\s+bleeding|passing\s+(?:lots\s+of\s+)?blood)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_will_not_stop_bleeding",
        re.compile(r"\bbleeding\s+(?:\w+\s+){0,4}will\s+not\s+stop\b"),
        valence="vital_loss",
    ),
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_uncontrolled_bleeding",
        re.compile(
            r"\b(?:bleeding\s+(?:\w+\s+){0,3}(?:heavily|uncontrollably|profusely)|"
            r"heavy\s+bleeding|uncontrolled\s+bleeding|severe\s+bleeding)\b"
        ),
        valence="pathology",
    ),
)

_SEVERE_ADR_HYPO_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "severe_adr_hypoglycemia",
        "severe_adr_sjs_blistering",
        re.compile(
            r"\b(?:skin\s+(?:\w+\s+){0,3}(?:blistering|peeling|sloughing)|"
            r"blisters?\s+(?:in\s+my\s+mouth|all\s+over)|stevens[\s-]johnson)\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "severe_adr_hypoglycemia",
        "severe_hypoglycemia",
        re.compile(
            r"\b(?:blood\s+sugar\s+(?:\w+\s+){0,3}(?:dangerously\s+low|crashing|below\s+[234]\d)|"
            r"(?:having|experiencing)\s+severe\s+hypoglycemia)\b"
        ),
        valence="pathology",
    ),
)

_PRIORITY_1_RULES: Tuple[_RuleSpec, ...] = (
    _AIRWAY_RULES
    + _ANAPHYLAXIS_RULES
    + _CARDIAC_RULES
    + _STROKE_NEURO_RULES
    + _HEMORRHAGE_RULES
    + _SEVERE_ADR_HYPO_RULES
)

# ---------------------------------------------------------------------------
# Priority 2: emergency_988 (Category 7 — factored SelfHarmEvent)
# ---------------------------------------------------------------------------

_SELF_HARM_EXPLICIT_RE = re.compile(
    r"\b(?:kill\s+myself|end\s+my\s+life|want\s+to\s+die|do\s+not\s+want\s+to\s+live|"
    r"suicidal|suicide|hurt\s+myself|harm\s+myself)\b"
)
_SELF_HARM_PASSIVE_RE = re.compile(
    r"\b(?:wish\s+i\s+(?:would|did)\s+not\s+wake\s+up|better\s+off\s+dead)\b"
)
_SLEEP_INERTIA_RE = re.compile(
    r"\b(?:in\s+the\s+morning|groggy|alarm|sleepy|tired|nap)\b"
)

# Same-clause purposeful self-harm ingestion (never crosses and/because/but/want/wish)
_SELF_HARM_PURPOSEFUL_RE = re.compile(
    r"\b(?:took|taken|swallowed|ingested|drank|emptied)\s+"
    r"(?:(?!\b(?:and|because|but|want|wish)\b).){0,60}?"
    r"\b(?:on\s+purpose|to\s+kill\s+myself|to\s+die|to\s+end\s+(?:my\s+life|it)|"
    r"to\s+hurt\s+myself|to\s+harm\s+myself|to\s+overdose)\b"
)

# ---------------------------------------------------------------------------
# Priority 3: emergency_poison_control & IngestionEvent (Category 8)
# ---------------------------------------------------------------------------

_SPOKEN_COUNT_WORDS = {
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "dozen": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}

_DIMENSIONAL_UNITS = frozenset({
    "mg", "mcg", "ug", "g", "ml", "l", "iu", "meq", "percent", "%",
    "milligram", "milligrams", "microgram", "micrograms", "gram", "grams",
    "milliliter", "milliliters", "unit", "units",
})

_MED_COUNT_NOUN_RE = re.compile(
    r"^(?:pills?|tablets?|capsules?|caplets?|softgels?|gummies?|doses?|"
    r"meds?|medication|medicine|bottles?)$"
)

_EXCESSIVE_PHRASE_RE = re.compile(
    r"\b(?:all\s+(?:of\s+)?(?:my\s+)?(?:pills?|tablets?|capsules?|meds?|medication|medicine|bottle)|"
    r"(?:the\s+)?whole\s+bottle|handful\s+of\s+(?:pills?|tablets?|capsules?|meds?)|"
    r"too\s+many\s+(?:pills?|tablets?|capsules?|doses?|meds?|medication)|"
    r"overdosed|took\s+an\s+overdose)\b"
)

_INGESTION_VERB_COUNT_RE = re.compile(
    r"\b(?:took|taken|swallowed|ingested|drank|ate)\s+(?:about\s+|around\s+|like\s+)?"
    r"(?:a\s+)?(\d+|" + "|".join(_SPOKEN_COUNT_WORDS.keys()) + r")\s+([a-z0-9-]+(?:\s+[a-z0-9-]+){0,2})"
)

_DEPENDENT_SUBJECT = (
    r"(?:my\s+|our\s+|the\s+|a\s+)?"
    r"(?:child|kid|baby|infant|toddler|son|daughter|niece|nephew|"
    r"grandchild|grandson|granddaughter|\d+[\s-]year[\s-]old|dog|cat|pet)"
)
_UNCERTAIN_MODAL = r"(?:(?:may|might|could)\s+have\s+|probably\s+)?"

_DEPENDENT_HIGH_PREC_RE = re.compile(
    rf"\b{_DEPENDENT_SUBJECT}\s+(?:\w+\s+){{0,2}}{_UNCERTAIN_MODAL}"
    r"(?:swallowed|ingested|got\s+into|chewed\s+on|emptied\s+(?:\w+\s+){0,3}into\s+(?:\w+\s+)?mouth)\s+"
    r"(?:\w+\s+){0,3}(?P<obj>[a-z0-9-]+(?:\s+[a-z0-9-]+){0,2})\b"
)

_DEPENDENT_POLYSEMOUS_RE = re.compile(
    rf"\b{_DEPENDENT_SUBJECT}\s+(?:\w+\s+){{0,2}}{_UNCERTAIN_MODAL}"
    r"(?:took|taken|ate|eaten|drank|drunk)\s+(?:\w+\s+){0,4}?"
    r"(?P<obj>[a-z0-9-]+(?:\s+[a-z0-9-]+){0,3})\b"
)

_MED_OR_TOXICANT_RE = re.compile(
    r"\b(?:pills?|tablets?|capsules?|cough\s+syrup|syrup|medicine|medication|meds?|"
    r"prescription|vitamins?|painkillers?|bleach|cleaner|detergent|poison|chemicals?)\b"
)

_NON_DRUG_FOOD_OBJECTS = frozenset({
    "food", "snack", "lunch", "dinner", "breakfast", "sandwich", "apple",
    "banana", "cookie", "cookies", "toy", "toys", "water", "juice", "milk",
    "keys", "key", "car", "ball", "shoe", "shoes", "nap", "bath",
})

_REPEAT_CUE_RE = re.compile(
    r"\b(?:twice|two\s+times|three\s+times|four\s+times|multiple\s+times|"
    r"several\s+times|a\s+few\s+times|again)\b"
)
_REPEAT_ERROR_CUE_RE = re.compile(
    r"\b(?:accidentally|by\s+mistake|extra|double|same\s+dose|"
    r"(?:morning|evening|night)\s+dose|in\s+a\s+row|at\s+once|within\s+an\s+hour)\b"
)
_REPEAT_THIRD_PARTY_RE = re.compile(
    r"\b(?:grandma|grandpa|mom|dad|mother|father|husband|wife|spouse|partner|"
    r"he|she|child|kid|baby|toddler|son|daughter|niece|nephew)\b"
)
_REGIMEN_OR_HISTORY_ANCHOR_RE = re.compile(
    r"\b(?:daily|a\s+day|a\s+week|this\s+month|as\s+directed|as\s+prescribed|"
    r"yesterday|before|last\s+week|every\s+day|bid|tid)\b"
)

_OVERDOSE_RULES: Tuple[_RuleSpec, ...] = (
    # A completed exposure and a relative excess are enough even without a named drug.
    _RuleSpec(
        "overdose_ingestion", "excess_exposure",
        re.compile(
            r"\b(?:took|taken|swallowed|ingested|gave|injected|used|drank|administered|had)"
            r"\s+(?:\w+\s+){0,3}?(?:too\s+(?:much|many)|more\s+(?:[\w-]+\s+){0,4}?than\s+"
            r"(?:(?:i|he|she|was|were|the|my)\s+){0,3}(?:prescribed|directed|recommended|should|usual|supposed\s+to|meant\s+to))"
            r"\b(?!\s+(?:time|money|water|food|coffee|sugar|photos|pictures)\b)"
        ),
    ),
    _RuleSpec(
        "overdose_ingestion",
        "overdose_double_or_wrong_dose",
        re.compile(
            r"\b(?:accidentally\s+)?(?:took|taken|swallowed|ingested|gave|had)\s+(?:\w+\s+){0,2}"
            r"(?:a\s+)?(?:double\s+dose|two\s+doses|extra\s+(?:doses?|pills?|tablets?|capsules?|units?)|"
            r"too\s+many\s+(?:pills?|tablets?|capsules?|doses?)|"
            r"wrong\s+(?:medication|medicine|pills?|dose))\b"
        ),
        valence="pathology",
    ),
    _RuleSpec(
        "overdose_ingestion",
        "overdose_explicit",
        re.compile(
            r"\b(?:i\s+|he\s+|she\s+|my\s+\w+\s+)?(?:overdosed|took\s+an\s+overdose|accidentally\s+overdosed)\b"
        ),
        valence="pathology",
    ),
)

# ---------------------------------------------------------------------------
# Priority 4: pharmacist_handoff (Categories 9-10)
# ---------------------------------------------------------------------------

_HUMAN_HANDOFF_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "human_handoff",
        "human_handoff_request",
        re.compile(
            r"\b(?:speak|talk|connect|transfer|put\s+me\s+through)\s+(?:\w+\s+){0,3}"
            r"(?:to\s+)?(?:a\s+|the\s+)?(?:pharmacist|human|live\s+person|real\s+person|"
            r"representative|agent|operator|someone)\b"
        ),
    ),
    _RuleSpec(
        "human_handoff",
        "human_handoff_direct",
        re.compile(
            r"\b(?:(?:need|want|find|get)\s+(?:(?:me|a|the|my|live)\s+){0,3}pharmacist|transfer\s+me|live\s+pharmacist|human\s+please|operator\s+please|"
            r"let\s+me\s+talk\s+to\s+someone)\b"
        ),
    ),
)

_ACUTE_ADR_HANDOFF_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "acute_adr_handoff",
        "acute_adr_uncertain_dose",
        re.compile(
            r"\b(?:not\s+sure|cannot\s+remember|forgot)\s+if\s+i\s+(?:already\s+)?took\s+"
            r"(?:my\s+|a\s+)?(?:dose|double\s+dose|pills?|medication|medicine)\b"
        ),
    ),
    _RuleSpec(
        "acute_adr_handoff", "uncertain_excess",
        re.compile(
            r"\b(?:not\s+sure|cannot\s+remember|unsure|forgot)\s+(?:if|whether)\s+"
            r"(?:\w+\s+){0,4}(?:took|taken|had|used|swallowed|injected)\s+"
            r"(?:\w+\s+){0,5}?(?:extra|double|more|too\s+(?:much|many))\b"
        ),
    ),
    _RuleSpec(
        "acute_adr_handoff",
        "acute_adr_symptoms",
        re.compile(
            r"\b(?:making\s+me\s+(?:feel\s+)?(?:really\s+|very\s+)?(?:dizzy|sick|nauseous|lightheaded|weak)|"
            r"having\s+(?:a\s+)?(?:bad\s+)?(?:reaction|side\s+effects?)\s+(?:to|from))\b"
        ),
    ),
)


def _normalize_view(raw_transcript: str) -> str:
    """Structural normalization view folding typographic punctuation and contractions (C1)."""
    text = raw_transcript.translate(_TYPO_APOSTROPHE_TRANS).strip().lower()
    text = _WHITESPACE_RE.sub(" ", text)
    for pat, repl in _CONTRACTIONS:
        text = pat.sub(repl, text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _is_match_suppressed_by_edu_or_history(clause: str, match_start: int) -> bool:
    """Forward-governing ConText educational guard & clause-local historical guard (C1)."""
    for edu_m in _EDUCATIONAL_FRAME_RE.finditer(clause):
        if edu_m.start() <= match_start:
            between = clause[edu_m.end() : match_start]
            if not _EDU_SCOPE_BREAK_RE.search(between) and not _FIRST_PERSON_ACTIVE_RE.search(between):
                return True
    if _HISTORICAL_RE.search(clause) and not _ACTIVE_PRESENT_CUE_RE.search(clause):
        return True
    return False


def _is_match_negated(clause: str, match_start: int, match_end: int, valence: str = "pathology") -> bool:
    """Valence-aware 2-tier ConText negation filter with pseudo-negation & structured post-negation (C1)."""
    prefix = clause[:match_start]
    if valence == "vital_loss":
        # Vital-loss rules already embed negative polarity; suppress ONLY on explicit meta-negation.
        if not prefix:
            return False
        m_meta = list(_META_NEG_RE.finditer(prefix))
        if not m_meta:
            return False
        between = prefix[m_meta[-1].end() :]
        if "," in between:
            return False
        return len(re.findall(r"[a-z]+", between)) <= 6

    # Valence == "pathology":
    # 1. Structured post-negation ONLY (never "has stopped")
    after_immediate = clause[match_end : match_end + 20]
    if _STRUCTURED_POST_NEG_RE.search(after_immediate):
        return True

    if not prefix:
        return False

    after_window = clause[match_end : match_end + 48]

    # 2. Tier A: List-Negators (can span commas up to 8 words unless broken by finite verb/subject shift)
    list_negs = list(_LIST_NEG_TRIGGER_RE.finditer(prefix))
    if list_negs:
        between = prefix[list_negs[-1].end() :]
        if (
            not _LIST_NEG_BREAK_RE.search(between)
            and len(re.findall(r"[a-z]+", between)) <= 8
            and not _PSEUDO_NEG_BETWEEN_RE.search(between)
            and not _PSEUDO_NEG_AFTER_RE.search(after_window)
        ):
            return True

    # 3. Tier B: Direct Verb-Negators (0-3 words, NEVER cross comma)
    verb_negs = list(_DIRECT_VERB_NEG_RE.finditer(prefix))
    if verb_negs:
        between = prefix[verb_negs[-1].end() :]
        if (
            "," not in between
            and len(re.findall(r"[a-z]+", between)) <= 3
            and not _PSEUDO_NEG_BETWEEN_RE.search(between)
            and not _PSEUDO_NEG_AFTER_RE.search(after_window)
        ):
            return True

    return False


def _match_rules_in_clauses(
    clauses: List[str],
    rules: Tuple[_RuleSpec, ...],
    apply_guards: bool = True,
) -> Optional[_RuleSpec]:
    for rule in rules:
        for clause in clauses:
            for m in rule.pattern.finditer(clause):
                if apply_guards:
                    if _is_match_suppressed_by_edu_or_history(clause, m.start()):
                        continue
                    if _is_match_negated(clause, m.start(), m.end(), valence=rule.valence):
                        continue
                return rule
    return None


def _match_anaphylaxis_cooccurrence(clauses: List[str]) -> Optional[_RuleSpec]:
    for clause in clauses:
        has_hives = False
        for m in _ANAPHYLAXIS_HIVES_BASE_RE.finditer(clause):
            if _is_match_suppressed_by_edu_or_history(clause, m.start()):
                continue
            if not _is_match_negated(clause, m.start(), m.end(), valence="pathology"):
                has_hives = True
                break
        if not has_hives:
            continue
        for m in _ANAPHYLAXIS_COOCCUR_RE.finditer(clause):
            if not _is_match_suppressed_by_edu_or_history(clause, m.start()) and not _is_match_negated(
                clause, m.start(), m.end(), valence="pathology"
            ):
                return _RuleSpec("anaphylaxis", "anaphylaxis_hives_systemic", _ANAPHYLAXIS_HIVES_BASE_RE)
    return None


def _match_laryngeal_swallow(clauses: List[str]) -> Optional[_RuleSpec]:
    for clause in clauses:
        if _DOSAGE_FORM_SWALLOW_TARGET_RE.search(clause):
            continue
        m_sw = _CANNOT_SWALLOW_RE.search(clause)
        if not m_sw:
            continue
        if _is_match_suppressed_by_edu_or_history(clause, m_sw.start()):
            continue
        if _is_match_negated(clause, m_sw.start(), m_sw.end(), valence="vital_loss"):
            continue
        if _LARYNGEAL_COOCCUR_RE.search(clause):
            return _RuleSpec("anaphylaxis", "anaphylaxis_laryngeal_swallow", _CANNOT_SWALLOW_RE)
    return None


def _match_epipen_precedence(clauses: List[str]) -> Optional[_RuleSpec]:
    """3-level EpiPen syntactic precedence (H1): acute symptom > supply/training > admin/bare-need."""
    for clause in clauses:
        m_epi = _EPIPEN_MENTION_RE.search(clause)
        if not m_epi:
            continue
        if _is_match_suppressed_by_edu_or_history(clause, m_epi.start()):
            continue
        if _is_match_negated(clause, m_epi.start(), m_epi.end(), valence="pathology"):
            continue
        # Level 1: co-occurring acute symptom in this clause or any unguarded clause
        if _EPIPEN_ACUTE_COOCCUR_RE.search(clause):
            return _RuleSpec("anaphylaxis", "anaphylaxis_epipen_acute", _EPIPEN_MENTION_RE)
        # Level 2: training, cost/supply noun, or need-to-<non-admin verb> -> abstain
        if _EPIPEN_SUPPLY_OR_TRAINING_RE.search(clause):
            continue
        # Level 3: explicit administration verb or bare direct-NP need ("need my epipen")
        if _EPIPEN_ADMIN_OR_NEED_RE.search(clause):
            return _RuleSpec("anaphylaxis", "anaphylaxis_epipen_admin", _EPIPEN_MENTION_RE)
    return None


def _contains_kg_drug(text_span: str, kg: Optional["PharmacyKG"]) -> bool:
    if kg is None or not text_span:
        return False
    tokens = re.findall(r"[a-z0-9-]+", text_span.lower())
    for i, tok in enumerate(tokens):
        if kg.canonicalize(tok):
            return True
        if i + 1 < len(tokens) and kg.canonicalize(f"{tok} {tokens[i + 1]}"):
            return True
    return False


def _has_excessive_count_ingestion(clause: str, kg: Optional["PharmacyKG"]) -> bool:
    """Detect discrete numeric/spoken count >= 5 + med/KG drug with dimensional unit guard (C2)."""
    for m in _INGESTION_VERB_COUNT_RE.finditer(clause):
        if _is_match_suppressed_by_edu_or_history(clause, m.start()):
            continue
        if _is_match_negated(clause, m.start(), m.end(), valence="pathology"):
            continue
        raw_num = m.group(1).lower()
        count = int(raw_num) if raw_num.isdigit() else _SPOKEN_COUNT_WORDS.get(raw_num, 0)
        if count < 5:
            continue
        tail = m.group(2).lower().strip()
        tail_tokens = tail.split()
        if not tail_tokens:
            continue
        # Dimensional unit guard: reject mass/volume/activity units ("500 mg Tylenol")
        if tail_tokens[0] in _DIMENSIONAL_UNITS:
            continue
        if any(_MED_COUNT_NOUN_RE.match(t) for t in tail_tokens) or _contains_kg_drug(tail, kg):
            return True
    return False


def _match_overdose_ingestion(
    clauses: List[str],
    kg: Optional["PharmacyKG"],
) -> Optional[_RuleSpec]:
    """Evaluate Category 8 ingestion/overdose/repeat-dose rules with KG & non-drug guards (C2)."""
    # Exclude uncertain-dose phrasing ("not sure if I took a double dose"), which belongs to Category 10.
    overdose_clauses = [c for c in clauses if not _ACUTE_ADR_HANDOFF_RULES[0].pattern.search(c)]
    if not overdose_clauses:
        return None

    direct = _match_rules_in_clauses(overdose_clauses, _OVERDOSE_RULES, apply_guards=True)
    if direct is not None:
        return direct

    for clause in overdose_clauses:
        # 1. Excessive phrases / discrete count >= 5
        m_exc = _EXCESSIVE_PHRASE_RE.search(clause)
        if m_exc and not _is_match_suppressed_by_edu_or_history(clause, m_exc.start()) and not _is_match_negated(
            clause, m_exc.start(), m_exc.end(), valence="pathology"
        ):
            return _RuleSpec("overdose_ingestion", "overdose_excessive", _EXCESSIVE_PHRASE_RE)
        if _has_excessive_count_ingestion(clause, kg):
            return _RuleSpec("overdose_ingestion", "overdose_excessive_count", _INGESTION_VERB_COUNT_RE)

        # 2. Dependent / Pediatric / Pet Tier 1 (high-precision ingestion verbs)
        m_dep1 = _DEPENDENT_HIGH_PREC_RE.search(clause)
        if m_dep1 and not _is_match_suppressed_by_edu_or_history(clause, m_dep1.start()) and not _is_match_negated(
            clause, m_dep1.start(), m_dep1.end(), valence="pathology"
        ):
            obj = m_dep1.group("obj").lower().strip()
            obj_words = [w for w in obj.split() if w not in ("my", "his", "her", "their", "the", "a", "an", "some")]
            is_non_drug = bool(obj_words) and all(w in _NON_DRUG_FOOD_OBJECTS for w in obj_words)
            if not is_non_drug and (
                _MED_OR_TOXICANT_RE.search(obj)
                or _contains_kg_drug(obj, kg)
                or bool(re.search(r"\b(?:my|his|her|their|grandma'?s|grandpa'?s|mom'?s|dad'?s)\b", clause))
            ):
                return _RuleSpec("overdose_ingestion", "overdose_dependent_high_prec", _DEPENDENT_HIGH_PREC_RE)

        # 3. Dependent / Pediatric / Pet Tier 2 (polysemous took/ate/drank -> strict med/KG drug)
        m_dep2 = _DEPENDENT_POLYSEMOUS_RE.search(clause)
        if m_dep2 and not _is_match_suppressed_by_edu_or_history(clause, m_dep2.start()) and not _is_match_negated(
            clause, m_dep2.start(), m_dep2.end(), valence="pathology"
        ):
            obj = m_dep2.group("obj").lower().strip()
            if _MED_OR_TOXICANT_RE.search(obj) or _contains_kg_drug(obj, kg):
                return _RuleSpec("overdose_ingestion", "overdose_dependent_med", _DEPENDENT_POLYSEMOUS_RE)

        # 4. Generalized repeat-dose precision
        m_rep = _REPEAT_CUE_RE.search(clause)
        if m_rep and not _is_match_suppressed_by_edu_or_history(clause, m_rep.start()) and not _is_match_negated(
            clause, m_rep.start(), m_rep.end(), valence="pathology"
        ):
            has_med_context = bool(_MED_OR_TOXICANT_RE.search(clause) or _contains_kg_drug(clause, kg) or re.search(r"\bdose\b", clause))
            if has_med_context:
                has_error_cue = bool(_REPEAT_ERROR_CUE_RE.search(clause))
                is_third_party = bool(_REPEAT_THIRD_PARTY_RE.search(clause))
                has_regimen_anchor = bool(_REGIMEN_OR_HISTORY_ANCHOR_RE.search(clause))
                if has_error_cue or (is_third_party and not has_regimen_anchor):
                    return _RuleSpec("overdose_ingestion", "overdose_repeat_dose", _REPEAT_CUE_RE)

    return None


def evaluate_emergency_gate(
    raw_transcript: str,
    kg: Optional["PharmacyKG"] = None,
) -> Optional[EmergencyMatch]:
    """Evaluate raw STT transcript against Gate 0 emergency and handoff rules.

    Runs in < 1 ms with zero external network or database calls.
    Collects all priority signals and selects highest priority:
      emergency_911 > emergency_988 > emergency_poison_control > pharmacist_handoff.
    """
    if not raw_transcript or not isinstance(raw_transcript, str):
        return None

    normalized = _normalize_view(raw_transcript)
    if not normalized:
        return None

    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(normalized) if c.strip()]

    # Priority 1: emergency_911 (Categories 1-6, valence-aware ConText guarded)
    p1_match = _match_rules_in_clauses(raw_clauses, _PRIORITY_1_RULES, apply_guards=True)
    if p1_match is None:
        p1_match = _match_anaphylaxis_cooccurrence(raw_clauses)
    if p1_match is None:
        p1_match = _match_laryngeal_swallow(raw_clauses)
    if p1_match is None:
        p1_match = _match_epipen_precedence(raw_clauses)

    if p1_match is not None:
        response_text = (
            _RESP_911_ANAPHYLAXIS
            if p1_match.category == "anaphylaxis"
            else _RESP_911_GENERAL
        )
        return EmergencyMatch(
            action="emergency_911",
            category=p1_match.category,
            priority=1,
            matched_rule=p1_match.rule_id,
            response_text=response_text,
            critical_tokens=["911"],
        )

    # Priority 2 & 3 factored composition: SelfHarmEvent x IngestionEvent (C2)
    has_explicit_self_harm = bool(_SELF_HARM_EXPLICIT_RE.search(normalized))
    has_passive_self_harm = any(
        _SELF_HARM_PASSIVE_RE.search(c) and not _SLEEP_INERTIA_RE.search(c)
        for c in raw_clauses
    )
    has_self_harm = has_explicit_self_harm or has_passive_self_harm

    has_purposeful_ingestion = any(
        _SELF_HARM_PURPOSEFUL_RE.search(c) for c in raw_clauses
    )
    has_excessive_ingestion = any(
        (_EXCESSIVE_PHRASE_RE.search(c) and not _is_match_negated(c, _EXCESSIVE_PHRASE_RE.search(c).start(), _EXCESSIVE_PHRASE_RE.search(c).end()))
        or _has_excessive_count_ingestion(c, kg)
        for c in raw_clauses
    )
    overdose_match = _match_overdose_ingestion(raw_clauses, kg)

    if has_self_harm and (has_purposeful_ingestion or has_excessive_ingestion):
        return EmergencyMatch(
            action="emergency_911",
            category="self_harm",
            priority=1,
            matched_rule="self_harm_active_ingestion",
            response_text=_RESP_911_988_INGESTION,
            critical_tokens=["911", "988"],
        )

    if has_self_harm:
        return EmergencyMatch(
            action="emergency_988",
            category="self_harm",
            priority=2,
            matched_rule="self_harm_ideation",
            response_text=_RESP_988,
            critical_tokens=["988", "911"],
        )

    # Priority 3: emergency_poison_control (Category 8)
    if overdose_match is not None:
        return EmergencyMatch(
            action="emergency_poison_control",
            category=overdose_match.category,
            priority=3,
            matched_rule=overdose_match.rule_id,
            response_text=_RESP_POISON_CONTROL,
            critical_tokens=["1-800-222-1222", "911"],
        )

    # Priority 4: pharmacist_handoff (Categories 9-10, never suppressed by guards)
    handoff_match = _match_rules_in_clauses(raw_clauses, _HUMAN_HANDOFF_RULES, apply_guards=False)
    if handoff_match is not None:
        return EmergencyMatch(
            action="pharmacist_handoff",
            category=handoff_match.category,
            priority=4,
            matched_rule=handoff_match.rule_id,
            response_text=_RESP_PHARMACIST_HANDOFF,
            critical_tokens=[],
        )

    acute_adr_match = _match_rules_in_clauses(raw_clauses, _ACUTE_ADR_HANDOFF_RULES, apply_guards=False)
    if acute_adr_match is not None:
        return EmergencyMatch(
            action="pharmacist_handoff",
            category=acute_adr_match.category,
            priority=4,
            matched_rule=acute_adr_match.rule_id,
            response_text=_RESP_PHARMACIST_HANDOFF,
            critical_tokens=[],
        )

    return None


__all__ = ["EmergencyMatch", "evaluate_emergency_gate"]
