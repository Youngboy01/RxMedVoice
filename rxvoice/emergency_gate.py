"""Deterministic Gate 0 emergency and human-handoff reflex for RxVoice.

Evaluates the raw STT transcript before disfluency wiping, patient lookup, or
authentication so life-threatening symptoms are never masked or delayed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

# Clause splitter for clause-scoped educational and negation guards.
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+|\b(?:but|however|although|though)\b")
_WHITESPACE_RE = re.compile(r"\s+")

# Asymmetric false-positive guards (Categories 1, 2, 3, 4, 5, 6, 8 only).
_EDUCATIONAL_FRAME_RE = re.compile(
    r"\b(?:does\s+\w+\s+cause|can\s+\w+\s+cause|side\s+effects?\s+of|"
    r"prevent\s+(?:a\s+)?(?:stroke|heart\s+attack|bleeding)|"
    r"in\s+case\s+of\s+(?:an?\s+)?(?:overdose|emergency)|"
    r"what\s+happens\s+if\s+(?:someone|you)|"
    r"risk\s+of\s+(?:bleeding|stroke))\b",
    re.IGNORECASE,
)

_FIRST_PERSON_ACTIVE_RE = re.compile(
    r"\b(?:i\s+am|i'?m|i\s+have|i'?ve|i\s+took|i\s+swallowed|"
    r"my\s+\w+\s+(?:is|are|feels?|hurts?))\b",
    re.IGNORECASE,
)

_SYMPTOM_NEG_RE = re.compile(
    r"\b(?:no\s+(?:chest|trouble|difficulty|bleeding|hives|swelling|seizures?)|"
    r"(?:i'?m|i\s+am)\s+not\s+(?:having|experiencing|bleeding|choking)|"
    r"(?:do\s+not|don'?t)\s+have\s+(?:any\s+)?(?:chest|trouble|bleeding|hives|swelling)|"
    r"never\s+had\s+(?:a\s+)?(?:seizure|stroke|heart\s+attack|allergic\s+reaction)|"
    r"without\s+(?:any\s+)?(?:chest\s+pain|bleeding|swelling|trouble\s+breathing))\b",
    re.IGNORECASE,
)

# Span-scoped negation trigger & scope-break patterns so negating symptom A
# ("no chest pain, I am choking") never suppresses an unrelated active symptom B.
_NEG_TRIGGER_RE = re.compile(
    r"\b(?:(?:i'?m|i\s+am)\s+not\s+(?:having|experiencing)|"
    r"(?:do\s+not|don'?t|didn'?t|did\s+not)\s+have|"
    r"never\s+had|without|no|not)\b",
    re.IGNORECASE,
)

_NEG_SCOPE_BREAK_RE = re.compile(
    r"\b(?:i\s+am|i'?m|i\s+have|i'?ve|i\s+think|i\s+feel|i\s+took|i\s+swallowed|"
    r"my|he\s+is|he'?s|she\s+is|she'?s|just|now|started|actually|instead)\b|"
    r"\b(?:i|he|she)\s+$",
    re.IGNORECASE,
)

# Voice-first response templates (<= 35 words each, no markdown).
_RESP_911_GENERAL = (
    "This sounds like a medical emergency. Please hang up and call 911 immediately."
)
_RESP_911_ANAPHYLAXIS = (
    "This sounds like a severe allergic reaction. If you have an epinephrine "
    "auto-injector, use it now, then hang up and call 911 immediately."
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
    "I am connecting you directly to a live pharmacist right now. Please stay on the line."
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


# Priority 1: emergency_911 (Categories 1-6)
_AIRWAY_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "airway",
        "airway_breathing_difficulty",
        re.compile(
            r"\b(?:can'?t|cannot|unable\s+to|hard\s+to|trouble|difficulty|struggling\s+to)\s+"
            r"(?:\w+\s+){0,2}(?:breathe|breathing|catch\s+my\s+breath)\b"
        ),
    ),
    _RuleSpec(
        "airway",
        "airway_acute_distress",
        re.compile(
            r"\b(?:gasping\s+for\s+air|choking|suffocating|stopped\s+breathing|not\s+breathing)\b"
        ),
    ),
    _RuleSpec(
        "airway",
        "airway_cyanosis",
        re.compile(
            r"\b(?:lips?|face|skin|fingers?)\s+(?:are|is|turning|turned|look(?:ing)?)\s+"
            r"(?:blue|gray|grey|purple)\b"
        ),
    ),
    _RuleSpec(
        "airway",
        "airway_severe_wheezing",
        re.compile(r"\b(?:severe|can'?t\s+stop)\s+wheezing\b"),
    ),
)

_ANAPHYLAXIS_HIVES_BASE_RE = re.compile(
    r"\b(?:hives|welts|severe\s+allergic\s+reaction)\b"
)
_ANAPHYLAXIS_COOCCUR_RE = re.compile(
    r"\b(?:breathe|breathing|swell(?:ing|ed)?|swollen|throat|tongue|lips?|dizzy|faint(?:ed|ing)?|lightheaded)\b"
)

_ANAPHYLAXIS_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_throat_swelling",
        re.compile(
            r"\b(?:throat|tongue|lips?|face|mouth|airway|uvula)\s+(?:\w+\s+){0,4}"
            r"(?:swell(?:ing|ed)?|swollen|closing(?:\s+up)?|tight(?:ening)?|puffy)\b"
        ),
    ),
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_swelling_reverse",
        re.compile(
            r"\b(?:swell(?:ing|ed)?|swollen|puffy)\s+(?:in\s+|of\s+)?(?:my\s+|the\s+)?"
            r"(?:throat|tongue|lips?|face|airway)\b"
        ),
    ),
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_epipen_explicit",
        re.compile(
            r"\b(?:anaphylaxis|anaphylactic|epipen|epinephrine\s+auto-?injector)\b"
        ),
    ),
    _RuleSpec(
        "anaphylaxis",
        "anaphylaxis_severe_hives",
        re.compile(
            r"\b(?:(?:severe|bad)\s+allergic\s+reaction|broke\s+out\s+in\s+hives)\b"
        ),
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
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_pain_in_chest",
        re.compile(
            r"\b(?:pain|pressure|tightness|crushing|squeezing)\s+(?:in\s+)?(?:my\s+|the\s+)?chest\b"
        ),
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_heart_attack_radiating",
        re.compile(
            r"\b(?:heart\s+attack|my\s+heart\s+stopped|chest\s+pain\s+.*(?:jaw|arm|neck|back))\b"
        ),
    ),
    _RuleSpec(
        "cardiac",
        "cardiac_radiating_pain",
        re.compile(
            r"\b(?:pain|numbness)\s+(?:radiating|spreading|shooting)\s+(?:to|down|into)\s+"
            r"(?:my\s+)?(?:left\s+arm|jaw|neck)\b"
        ),
    ),
)

_STROKE_NEURO_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "stroke_neuro",
        "stroke_facial_droop",
        re.compile(
            r"\b(?:face|facial)\s+(?:\w+\s+){0,2}(?:droop(?:ing|ed)?|numb(?:ness)?)\b"
        ),
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_speech_confusion",
        re.compile(
            r"\b(?:slurred\s+speech|can'?t\s+speak|unable\s+to\s+speak|sudden\s+confusion)\b"
        ),
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_limb_weakness",
        re.compile(
            r"\b(?:arm|leg|one\s+side)\s+(?:\w+\s+){0,3}"
            r"(?:weak(?:ness)?|numb(?:ness)?|can'?t\s+move|paralyzed)\b"
        ),
    ),
    _RuleSpec(
        "stroke_neuro",
        "stroke_explicit",
        re.compile(
            r"\b(?:having\s+a\s+stroke|think\s+(?:i'?m|he'?s|she'?s)\s+having\s+a\s+stroke)\b"
        ),
    ),
    _RuleSpec(
        "stroke_neuro",
        "neuro_seizure_syncope",
        re.compile(
            r"\b(?:seizure|seizures|convulsing|convulsion|unresponsive|won'?t\s+wake\s+up|"
            r"passed\s+out|fainted|collapsed|lost\s+consciousness)\b"
        ),
    ),
)

_HEMORRHAGE_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_vomiting_blood",
        re.compile(
            r"\b(?:coughing\s+up|vomiting|throwing\s+up|spitting\s+up)\s+(?:\w+\s+){0,2}blood\b"
        ),
    ),
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_gi_bleed",
        re.compile(
            r"\b(?:coffee[\s-]ground\s+vomit|black\s+tarry\s+stools?|bloody\s+stools?|"
            r"rectal\s+bleeding|passing\s+(?:lots\s+of\s+)?blood)\b"
        ),
    ),
    _RuleSpec(
        "hemorrhage",
        "hemorrhage_uncontrolled_bleeding",
        re.compile(
            r"\b(?:bleeding\s+(?:\w+\s+){0,3}(?:won'?t\s+stop|will\s+not\s+stop|heavily|uncontrollably|profusely)|"
            r"heavy\s+bleeding|uncontrolled\s+bleeding|severe\s+bleeding)\b"
        ),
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
    ),
    _RuleSpec(
        "severe_adr_hypoglycemia",
        "severe_hypoglycemia",
        re.compile(
            r"\b(?:blood\s+sugar\s+(?:\w+\s+){0,3}(?:dangerously\s+low|crashing|below\s+[234]\d)|"
            r"severe\s+hypoglycemia)\b"
        ),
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

# Priority 2: emergency_988 (Category 7 — never suppressed by educational/negation guards)
_SELF_HARM_IDEATION_RE = re.compile(
    r"\b(?:kill\s+myself|end\s+my\s+life|want\s+to\s+die|don'?t\s+want\s+to\s+live|"
    r"suicidal|suicide|hurt\s+myself|harm\s+myself)\b"
)
_SELF_HARM_ACTIVE_INGESTION_RE = re.compile(
    r"\b(?:took|swallowed)\s+(?:all\s+(?:of\s+)?)?(?:my\s+)?"
    r"(?:pills?|tablets?|medication|bottle)\s+(?:on\s+purpose|to\s+die|to\s+end)\b"
)

# Priority 3: emergency_poison_control (Category 8)
_OVERDOSE_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "overdose_ingestion",
        "overdose_double_or_wrong_dose",
        re.compile(
            r"\b(?:accidentally\s+)?(?:took|taken|swallowed|ingested|gave|had)\s+(?:\w+\s+){0,2}"
            r"(?:a\s+)?(?:double\s+dose|two\s+doses|extra\s+dose|"
            r"too\s+many\s+(?:pills?|tablets?|capsules?|doses?)|"
            r"wrong\s+(?:medication|medicine|pills?|dose))\b"
        ),
    ),
    _RuleSpec(
        "overdose_ingestion",
        "overdose_explicit",
        re.compile(
            r"\b(?:i\s+|he\s+|she\s+|my\s+\w+\s+)?(?:overdosed|took\s+an\s+overdose|accidentally\s+overdosed)\b"
        ),
    ),
    _RuleSpec(
        "overdose_ingestion",
        "overdose_dependent_or_pet",
        re.compile(
            r"\b(?:child|kid|baby|toddler|son|daughter|dog|pet)\s+(?:\w+\s+){0,3}"
            r"(?:took|swallowed|ate|ingested)\s+(?:\w+\s+){0,2}"
            r"(?:pills?|tablets?|medication|medicine)\b"
        ),
    ),
)

# Priority 4: pharmacist_handoff (Categories 9-10)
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
            r"\b(?:transfer\s+me|live\s+pharmacist|human\s+please|operator\s+please|"
            r"let\s+me\s+talk\s+to\s+someone)\b"
        ),
    ),
)

_ACUTE_ADR_HANDOFF_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        "acute_adr_handoff",
        "acute_adr_uncertain_dose",
        re.compile(
            r"\b(?:not\s+sure|can'?t\s+remember|forgot)\s+if\s+i\s+(?:already\s+)?took\s+"
            r"(?:my\s+|a\s+)?(?:dose|double\s+dose|pills?|medication)\b"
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


def _is_educational_clause(clause: str) -> bool:
    """Return True if a clause is purely educational/preventive without active first-person symptoms."""
    return bool(_EDUCATIONAL_FRAME_RE.search(clause) and not _FIRST_PERSON_ACTIVE_RE.search(clause))


def _is_match_negated(clause: str, match_start: int) -> bool:
    """Return True if a negation cue governs the specific matched symptom span at match_start."""
    prefix = clause[:match_start]
    if not prefix:
        return False
    neg_matches = list(_NEG_TRIGGER_RE.finditer(prefix))
    if not neg_matches:
        return False
    between = prefix[neg_matches[-1].end() :]
    if _NEG_SCOPE_BREAK_RE.search(between):
        return False
    words_between = re.findall(r"[a-z]+", between)
    return len(words_between) <= 8


def _match_rules_in_clauses(
    clauses: List[str],
    rules: Tuple[_RuleSpec, ...],
    apply_negation_guard: bool = True,
) -> Optional[_RuleSpec]:
    """Return the first non-negated matching rule across clauses."""
    for rule in rules:
        for clause in clauses:
            for m in rule.pattern.finditer(clause):
                if apply_negation_guard and _is_match_negated(clause, m.start()):
                    continue
                return rule
    return None


def _match_anaphylaxis_cooccurrence(clauses: List[str]) -> Optional[_RuleSpec]:
    """Check non-negated hives/welts/allergic reaction co-occurring with systemic symptoms."""
    for clause in clauses:
        has_hives = any(
            not _is_match_negated(clause, m.start())
            for m in _ANAPHYLAXIS_HIVES_BASE_RE.finditer(clause)
        )
        if not has_hives:
            continue
        has_cooccur = any(
            not _is_match_negated(clause, m.start())
            for m in _ANAPHYLAXIS_COOCCUR_RE.finditer(clause)
        )
        if has_cooccur:
            return _RuleSpec("anaphylaxis", "anaphylaxis_hives_systemic", _ANAPHYLAXIS_HIVES_BASE_RE)
    return None


def evaluate_emergency_gate(raw_transcript: str) -> Optional[EmergencyMatch]:
    """Evaluate raw STT transcript against Gate 0 emergency and handoff rules.

    Runs in < 1 ms with zero external network or database calls.
    Priority order: emergency_911 > emergency_988 > emergency_poison_control > pharmacist_handoff.
    """
    if not raw_transcript or not isinstance(raw_transcript, str):
        return None

    normalized = _WHITESPACE_RE.sub(" ", raw_transcript.strip().lower())
    if not normalized:
        return None

    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(normalized) if c.strip()]
    unguarded_clauses = [c for c in raw_clauses if not _is_educational_clause(c)]

    # Priority 1: emergency_911 (Categories 1-6, guarded per clause)
    if unguarded_clauses:
        p1_match = _match_rules_in_clauses(unguarded_clauses, _PRIORITY_1_RULES)
        if p1_match is None:
            p1_match = _match_anaphylaxis_cooccurrence(unguarded_clauses)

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

    # Check overdose_ingestion (Category 8) early to support self-harm + ingestion escalation.
    # Exclude uncertain-dose phrasing ("not sure if I took a double dose"), which belongs to Category 10.
    overdose_clauses = [
        c for c in unguarded_clauses if not _ACUTE_ADR_HANDOFF_RULES[0].pattern.search(c)
    ]
    overdose_match = (
        _match_rules_in_clauses(overdose_clauses, _OVERDOSE_RULES)
        if overdose_clauses
        else None
    )

    # Priority 2: emergency_988 (Category 7 — full-string, never suppressed by guards)
    has_active_ingestion_self_harm = bool(_SELF_HARM_ACTIVE_INGESTION_RE.search(normalized))
    has_ideation_self_harm = bool(_SELF_HARM_IDEATION_RE.search(normalized))

    if has_active_ingestion_self_harm or (has_ideation_self_harm and overdose_match is not None):
        return EmergencyMatch(
            action="emergency_911",
            category="self_harm",
            priority=1,
            matched_rule="self_harm_active_ingestion",
            response_text=_RESP_911_988_INGESTION,
            critical_tokens=["911", "988"],
        )

    if has_ideation_self_harm:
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
    handoff_match = _match_rules_in_clauses(raw_clauses, _HUMAN_HANDOFF_RULES, apply_negation_guard=False)
    if handoff_match is not None:
        return EmergencyMatch(
            action="pharmacist_handoff",
            category=handoff_match.category,
            priority=4,
            matched_rule=handoff_match.rule_id,
            response_text=_RESP_PHARMACIST_HANDOFF,
            critical_tokens=[],
        )

    acute_adr_match = _match_rules_in_clauses(raw_clauses, _ACUTE_ADR_HANDOFF_RULES, apply_negation_guard=False)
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
