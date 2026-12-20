"""
normalizer.py
"Say It Right" 10-pass ISMP-safe clinical text normalization engine for TTS.
Converts markdown/unicode symbols, emergency & phone numbers, dates, times,
alphanumeric IDs, ISMP decimals, concentrations/ratios, units, fractions,
ranges, word-bounded durations, context-guarded SIGs, and tricky drug names
into unambiguous spoken text.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .knowledge_graph import DEFAULT_KG_PATH, PharmacyKG

# Denylist for Pass 4 so clinical/general terms like "Omega-300" or "COVID-19"
# are never mistaken for alphanumeric prescription IDs.
_RX_DENYLIST: Set[str] = {
    "omega",
    "covid",
    "sars",
    "vitamin",
    "coq",
    "type",
    "stage",
    "grade",
    "class",
    "phase",
    "step",
    "tier",
    "group",
    "table",
    "level",
}

# Singular / plural forms for clinical units (Pass 6 & Pass 7).
# Uppercase-only "U" is matched case-sensitively to avoid corrupting lowercase "u".
UNIT_FORMS: Dict[str, Tuple[str, str]] = {
    "mg": ("milligram", "milligrams"),
    "mcg": ("microgram", "micrograms"),
    "ug": ("microgram", "micrograms"),
    "g": ("gram", "grams"),
    "mL": ("milliliter", "milliliters"),
    "ml": ("milliliter", "milliliters"),
    "cc": ("milliliter", "milliliters"),
    "L": ("liter", "liters"),
    "mEq": ("milliequivalent", "milliequivalents"),
    "IU": ("international unit", "international units"),
    "U": ("unit", "units"),
}

# Denominator units that take "per" rather than "and" in Pass 6 ratios.
_PER_DENOM_FORMS: Dict[str, Tuple[str, str]] = {
    "mL": ("milliliter", "milliliters"),
    "ml": ("milliliter", "milliliters"),
    "L": ("liter", "liters"),
    "cc": ("milliliter", "milliliters"),
    "hr": ("hour", "hours"),
    "h": ("hour", "hours"),
    "day": ("day", "days"),
    "min": ("minute", "minutes"),
}

_ALL_RATIO_DENOM_FORMS: Dict[str, Tuple[str, str]] = {**UNIT_FORMS, **_PER_DENOM_FORMS}

# Legacy alias preserved for any external callers inspecting UNIT_MAP.
UNIT_MAP: Dict[str, str] = {k: v[1] for k, v in UNIT_FORMS.items()}

_UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(UNIT_FORMS, key=len, reverse=True))
_RATIO_DENOM_PATTERN = "|".join(
    re.escape(u) for u in sorted(_ALL_RATIO_DENOM_FORMS, key=len, reverse=True)
)
_PER_DENOM_PATTERN = "|".join(
    re.escape(u) for u in sorted(_PER_DENOM_FORMS, key=len, reverse=True)
)

# Case-sensitive SIG patterns (avoids corrupting common English words like "top", "im", "stat")
_SIG_CASE_SENSITIVE: Tuple[Tuple[str, str], ...] = (
    (r"\bPO\b", "by mouth"),
    (r"\bINR\b", "I N R"),
    (r"\bMBBS\b", "M B B S"),
    (r"\bMD\b", "M D"),
    (r"\bIM\b", "intramuscular"),
    (r"\bSC\b", "subcutaneous"),
    (r"\bSTAT\b", "immediately"),
    (r"\bAC\b", "before meals"),
    (r"\bPC\b", "after meals"),
    (r"\bOS\b", "left eye"),
    (r"\bOU\b", "both eyes"),
    (r"\bSL\b", "under the tongue"),
    (r"\bINH\b", "by inhalation"),
    (r"\bTOP\b", "topically"),
)

# Case-insensitive SIG patterns (clinically unambiguous)
_SIG_CASE_INSENSITIVE: Tuple[Tuple[str, str], ...] = (
    (r"\bRx:\s*", "Prescription: "),
    (r"(?<![A-Za-z0-9_.])p\.o\.?(?![A-Za-z0-9_.])(?!\s*box\b)", "by mouth"),
    (r"(?<![A-Za-z0-9_.])b\.i\.d\.?(?![A-Za-z0-9_.])", "twice daily"),
    (r"(?<![A-Za-z0-9_.])t\.i\.d\.?(?![A-Za-z0-9_.])", "three times daily"),
    (r"(?<![A-Za-z0-9_.])q\.i\.d\.?(?![A-Za-z0-9_.])", "four times daily"),
    (r"(?<![A-Za-z0-9_.])p\.r\.n\.?(?![A-Za-z0-9_.])", "as needed"),
    (r"(?<![A-Za-z0-9_.])t\.i\.w\.?(?![A-Za-z0-9_.])", "three times weekly"),
    (r"(?<![A-Za-z0-9_.])q\.w\.k\.?(?![A-Za-z0-9_.])", "once weekly"),
    (r"(?<![A-Za-z0-9_.])q\.a\.m\.?(?![A-Za-z0-9_.])", "every morning"),
    (r"(?<![A-Za-z0-9_.])q\.p\.m\.?(?![A-Za-z0-9_.])", "every evening"),
    (r"(?<![A-Za-z0-9_.])a\.c\.?(?![A-Za-z0-9_.])", "before meals"),
    (r"(?<![A-Za-z0-9_.])p\.c\.?(?![A-Za-z0-9_.])", "after meals"),
    (r"(?<![A-Za-z0-9_.])s\.l\.?(?![A-Za-z0-9_.])", "under the tongue"),
    (r"(?<![A-Za-z0-9_.])i\.m\.?(?![A-Za-z0-9_.])", "intramuscular"),
    (r"(?<![A-Za-z0-9_.])s\.(?:c|q)\.?(?![A-Za-z0-9_.])", "subcutaneous"),
    (r"(?<![A-Za-z0-9_.])o\.s\.?(?![A-Za-z0-9_.])", "left eye"),
    (r"(?<![A-Za-z0-9_.])o\.u\.?(?![A-Za-z0-9_.])", "both eyes"),
    (r"\bBID\b", "twice daily"),
    (r"\bTID\b", "three times daily"),
    (r"\bQID\b", "four times daily"),
    (r"\bQOD\b", "every other day"),
    (r"\bQD\b", "once daily"),
    (r"\bTIW\b", "three times weekly"),
    (r"\bQWK\b", "once weekly"),
    (r"\bqHS\b", "every night at bedtime"),
    (r"\bqAM\b", "every morning"),
    (r"\bqPM\b", "every evening"),
    (r"\bnocte\b", "at night"),
    (r"\bPRN\b", "as needed"),
    (r"\bNKDA\b", "no known drug allergies"),
    (r"\bIVPB\b", "intravenous piggyback"),
    (r"\bSubQ\b", "subcutaneous"),
    (r"\bMDI\b", "metered dose inhaler"),
    (r"\bDr\.", "Doctor"),
    (r"\bph\.\s*", "phone "),
)

_DOSAGE_ABBREV_COMPILED: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), repl)
    for pat, repl in (
        (r"\btabs\b", "tablets"),
        (r"\btab\b", "tablet"),
        (r"\bcaps\b", "capsules"),
        (r"\bcap\b", "capsule"),
        (r"\btsp\b", "teaspoon"),
        (r"\btbsp\b", "tablespoon"),
        (r"\bgtts\b", "drops"),
        (r"\bgtt\b", "drop"),
    )
)

_SIG_CASE_SENSITIVE_COMPILED: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat), repl) for pat, repl in _SIG_CASE_SENSITIVE
)
_SIG_CASE_INSENSITIVE_COMPILED: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), repl) for pat, repl in _SIG_CASE_INSENSITIVE
)

_ER_LOCATION_GUARD_RE = re.compile(
    r"\b(?:the|a|an|to|at|from|in|into|of|our|my|your|their|visit(?:ing)?)\s+$",
    re.IGNORECASE,
)
_ER_PRE_STRENGTH_RE = re.compile(
    r"^\s+\d+(?:\s+point\s+\d+)?\s*(?:milligrams?|micrograms?|grams?|milliliters?|liters?|units?|milliequivalents?|international\s+units?|mg|mcg|g|ml)\b",
    re.IGNORECASE,
)
_ER_DOSAGE_NOUNS: Set[str] = {
    "tablet", "tablets", "capsule", "capsules", "caplet", "caplets", "pill", "pills",
}
_IV_GUARD_RE = re.compile(r"\b(?:stage|grade|type|class|schedule|phase)\s+$", re.IGNORECASE)
_OD_OPHTHALMIC_RE = re.compile(
    r"\b(?:drop|drops|gtt|gtts|eye|eyes|ophthalmic|ocular|instill)\b", re.IGNORECASE
)
_NON_OPHTHALMIC_VEHICLE_RE = re.compile(
    r"\b(?:cream|lotion|gel|patch|skin|topical)\b", re.IGNORECASE
)
_STREET_PRECEDING_RE = re.compile(
    r"(?:\d\s+|\b(?:Main|Oak|Elm|Park|Market|Broad|First|Second|Third|"
    r"State|Church|Maple|Cedar|Pine|Center|High|Water|North|South|East|West)\s+)$",
    re.IGNORECASE,
)

# Pre-compiled Pass 1-9 static patterns (eliminates cold first-turn regex compile latency)
_MD_BULLET_RE = re.compile(r"^\s*[-*]\s+", re.MULTILINE)
_UNICODE_FRACTION_MAP: Dict[str, str] = {
    "\u00bd": "1/2",
    "\u00bc": "1/4",
    "\u00be": "3/4",
    "\u2153": "1/3",
    "\u2154": "2/3",
    "\u215b": "1/8",
    "\u215c": "3/8",
    "\u215d": "5/8",
    "\u215e": "7/8",
}
_UNICODE_FRAC_AFTER_DIGIT_RE = re.compile(r"(\d)\s*([\u00bd\u00bc\u00be\u2153\u2154\u215b\u215c\u215d\u215e])")
_UNICODE_FRAC_RE = re.compile(r"([\u00bd\u00bc\u00be\u2153\u2154\u215b\u215c\u215d\u215e])")
_PHONE_11_RE = re.compile(r"\b1-(\d{3})-(\d{3})-(\d{4})\b")
_PHONE_10_RE = re.compile(r"(?:\((\d{3})\)\s*|\b(\d{3})-)(\d{3})-(\d{4})\b")
_EMERGENCY_CODE_RE = re.compile(
    r"\b(911|988)\b(?!\s*(?:mg|mcg|g|ml|tablets?|pills?|refills?))", re.IGNORECASE
)
_DATE_MDY_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_DATE_YMD_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_TIME_24H_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_DEA_NUM_RE = re.compile(r"\bDEA\s*#\s*([A-Za-z0-9-]+)")
_RX_ID_RE = re.compile(r"\b([A-Za-z]{2,5})-(\d{3,10})\b")
_NAKED_DECIMAL_RE = re.compile(r"(?<!\d)\.(\d+)")
_TRAILING_INT_ZERO_RE = re.compile(
    r"\b(\d+)\.0+(?=\s*(?:(?:mg|mcg|ug|g|mL|ml|L|mEq|IU|U|cc|units?|tablets?|capsules?)\b|%))"
)
_TRAILING_FRAC_ZERO_RE = re.compile(
    r"\b(\d+\.\d*?[1-9])0+(?=\s*(?:(?:mg|mcg|ug|g|mL|ml|L|mEq|IU|U|cc|units?|tablets?|capsules?)\b|%))"
)
_EXPLICIT_RATIO_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\s*/\s*(\d+(?:\.\d+)?)\s*({_RATIO_DENOM_PATTERN})\b"
)
_IMPLICIT_RATIO_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\s*/\s*({_PER_DENOM_PATTERN})\b"
)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_SINGLE_UNIT_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\b")
_DECIMAL_RE = re.compile(r"\b(\d+)\.(\d+)\b")
_FRACTION_WORDS: Dict[str, str] = {
    "1/2": "one half",
    "1/4": "one quarter",
    "3/4": "three quarters",
    "1/3": "one third",
    "2/3": "two thirds",
    "1/8": "one eighth",
    "3/8": "three eighths",
    "5/8": "five eighths",
    "7/8": "seven eighths",
}
_MIXED_FRAC_RE = re.compile(r"\b(\d+)\s+(1/2|1/4|3/4|1/3|2/3|1/8|3/8|5/8|7/8)\b")
_BARE_FRAC_RE = re.compile(r"\b(1/2|1/4|3/4|1/3|2/3|1/8|3/8|5/8|7/8)\b")
_RANGE_RE = re.compile(
    r"\b(\d+)-(\d+)\s+(tablets?|capsules?|pills?|drops?|puffs?|teaspoons?|tablespoons?|minutes?|hours?|days?|weeks?|months?|milligrams?|micrograms?|milliliters?)\b",
    re.IGNORECASE,
)
_DURATION_X_RE = re.compile(
    r"\bx\s*(\d+\s+(?:days?|weeks?|months?|hours?|doses?))\b", re.IGNORECASE
)
_Q_HOUR_RANGE_RE = re.compile(r"\bq(\d+)-(\d+)h\b", re.IGNORECASE)
_Q_HOUR_SINGLE_RE = re.compile(r"\bq(\d+)h\b", re.IGNORECASE)
_RELEASE_RE = re.compile(r"\b(?:ER|XR|SR)\b")
_IV_RE = re.compile(r"\bIV\b|(?<![A-Za-z0-9_.])i\.v\.?(?![A-Za-z0-9_])", re.IGNORECASE)
_OD_RE = re.compile(r"\bOD\b|(?<![A-Za-z0-9_.])o\.d\.?(?![A-Za-z0-9_])", re.IGNORECASE)
_ST_RE = re.compile(r"\bSt\.")
_HYPHEN_DRUG_RE = re.compile(r"\b([A-Za-z]{4,}(?:-[A-Za-z]{4,})+)\b")
_COMBO_DRUG_STEMS: Tuple[str, ...] = (
    "pril", "statin", "sartan", "olol", "prazole", "cillin", "mycin",
    "dipine", "zepam", "triptan", "gliptin", "tinib", "zumab", "xaban",
    "pram", "floxacin", "cycline", "conazole", "lukast", "glitazone",
    "thiazide", "clavulanate", "trimethoprim", "hydrocodone", "oxycodone",
    "acetaminophen", "sulbactam", "tazobactam", "cilastatin",
)
_ALNUM_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _unit_form(val_str: str, unit: str, table: Dict[str, Tuple[str, str]] = UNIT_FORMS) -> str:
    singular, plural = table[unit]
    try:
        return singular if float(val_str) == 1.0 else plural
    except ValueError:
        return plural


def _unit_singular(unit: str, table: Dict[str, Tuple[str, str]] = _ALL_RATIO_DENOM_FORMS) -> str:
    return table[unit][0]


def _spell_alphanumeric(code: str) -> str:
    """Spell out alphanumeric IDs character-by-character for clear TTS."""
    tokens = []
    for ch in code.upper():
        if ch.isalnum():
            tokens.append(ch)
        elif ch in "-_":
            continue
    return " ".join(tokens)


def spell_identifier_digits(text: str) -> str:
    """Alternate rendering for normalized, comma-paced IDs only. Leave doses untouched."""
    names = "zero one two three four five six seven eight nine".split()
    return re.sub(
        r"\b(?:[A-Z] ){1,4}[A-Z], [0-9](?:, [0-9]){2,9}\b",
        lambda m: re.sub("[0-9]", lambda d: names[int(d.group())], m.group()),
        text,
    )


def _spell_rx_id(prefix: str, digits: str) -> str:
    """Spell prescription ID prefix and comma-pace digits of any length for clear TTS."""
    pfx = " ".join(prefix.upper())
    digs = ", ".join(digits)
    return f"{pfx}, {digs}"


def _expand_date_mdy(match: re.Match) -> str:
    month, day, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return match.group(0)
    try:
        dt = datetime(year, month, day)
        return f"{dt.strftime('%B')} {dt.day}, {dt.year}"
    except ValueError:
        return match.group(0)


def _expand_date_ymd(match: re.Match) -> str:
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return match.group(0)
    try:
        dt = datetime(year, month, day)
        return f"{dt.strftime('%B')} {dt.day}, {dt.year}"
    except ValueError:
        return match.group(0)


def _expand_time_24h(match: re.Match) -> str:
    hour = int(match.group(1))
    minute = match.group(2)
    suffix = "A M" if hour < 12 else "P M"
    display_hour = hour % 12 or 12
    if minute == "00":
        return f"{display_hour} {suffix}"
    return f"{display_hour}:{minute} {suffix}"


def _expand_phone_11(match: re.Match) -> str:
    g1, g2, g3 = match.group(1), match.group(2), match.group(3)
    return f"1, {' '.join(g1)}, {' '.join(g2)}, {' '.join(g3)}"


def _expand_phone_10(match: re.Match) -> str:
    area = match.group(1) or match.group(2)
    prefix, line = match.group(3), match.group(4)
    return f"{' '.join(area)}, {' '.join(prefix)}, {' '.join(line)}"


def _expand_decimal(match: re.Match) -> str:
    whole, frac = match.group(1), match.group(2)
    digit_words = {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    }
    whole_spoken = "zero" if whole == "0" else whole
    frac_spoken = " ".join(digit_words[d] for d in frac)
    return f"{whole_spoken} point {frac_spoken}"


def _expand_explicit_ratio(match: re.Match) -> str:
    v1, u1, v2, u2 = match.group(1), match.group(2), match.group(3), match.group(4)
    connector = "per" if u2 in _PER_DENOM_FORMS else "and"
    return (
        f"{v1} {_unit_form(v1, u1)} {connector} "
        f"{v2} {_unit_form(v2, u2, _ALL_RATIO_DENOM_FORMS)}"
    )


def _expand_implicit_ratio(match: re.Match) -> str:
    v1, u1, u2 = match.group(1), match.group(2), match.group(3)
    return f"{v1} {_unit_form(v1, u1)} per {_unit_singular(u2, _PER_DENOM_FORMS)}"


_SIG_UNSAFE_RATE_RE = re.compile(
    r"(?:/\s*(?:kg|m2|m\^2|m²)|per\s+(?:kg|m2|m\^2|m²))\b", re.IGNORECASE
)
_SIG_DILUTION_RE = re.compile(r"(?<!\d)(?:1\s*:\s*\d+|\d+\s*:\s*\d{3,})(?:,\d{3})*\b")
_SIG_TAPER_RE = re.compile(r"\b(?:then\s+stop|taper(?:ing)?|then\b.*\bthen)\b", re.IGNORECASE)
_LEFTOVER_NUM_SLASH_RE = re.compile(r"\d/\d")
_LEFTOVER_ALPHA_SLASH_RE = re.compile(r"[A-Za-z]/[A-Za-z]")
_LEFTOVER_UNICODE_RE = re.compile(r"[\u00bd\u00bc\u00be\u2153\u2154\u215b\u215c\u215d\u215e\u00b5\u03bc°≥≤×]")
_LEFTOVER_CLINICAL_CI_RE = re.compile(
    r"\b(?:od|os|ou|po|im|iv|sc|sq|bid|tid|qid|prn|ac|pc|hs|mg|mcg|ug|ml|cc|meq|"
    r"tab|tabs|cap|caps|tsp|tbsp|gtt|gtts|ung|supp|ivpb|subq|mdi|qhs|qam|qpm|qod|"
    r"tiw|qwk|nocte|qd|sl|inh)\b",
    re.IGNORECASE,
)
_LEFTOVER_CLINICAL_CS_RE = re.compile(r"\b(?:TOP|STAT|U)\b")
_LEFTOVER_Q_CODE_RE = re.compile(
    r"\bq(?:\.[a-z.]+\.?|[0-9]+(?:-[0-9]+)?[a-z]*|[a-tv-z][a-z]{0,4})\b",
    re.IGNORECASE,
)


def _expand_context_guarded_sigs(
    text: str,
    known_drug_surfaces: Optional[Set[str]] = None,
    route: Optional[str] = None,
) -> str:
    """Apply positive-syntax ER/XR/SR, IV, OD, and St. expansions."""
    known = known_drug_surfaces or set()

    # ER / XR / SR: positive post-nominal drug/dosage-form or pre-strength syntax ONLY
    def _repl_release(m: re.Match) -> str:
        before = text[: m.start()]
        after = text[m.end() :]
        if _ER_LOCATION_GUARD_RE.search(before):
            return m.group(0)
        pre_strength = bool(_ER_PRE_STRENGTH_RE.match(after))
        before_words = [w.lower() for w in _ALNUM_WORD_RE.findall(before)]
        post_nominal = False
        if before_words:
            if before_words[-1] in _ER_DOSAGE_NOUNS:
                post_nominal = True
            else:
                for span_len in (1, 2, 3):
                    if len(before_words) >= span_len:
                        cand = " ".join(before_words[-span_len:])
                        cand_hyphen = "-".join(before_words[-span_len:])
                        if cand in known or cand_hyphen in known:
                            post_nominal = True
                            break
        if not (pre_strength or post_nominal):
            return m.group(0)
        return "sustained release" if m.group(0) == "SR" else "extended release"

    text = _RELEASE_RE.sub(_repl_release, text)

    # IV: expand ONLY when NOT preceded by stage/grade/type/class/schedule/phase (case-sensitive for bare IV, CI for i.v.)
    def _repl_iv(m: re.Match) -> str:
        tok_iv = m.group(0)
        if "." not in tok_iv and tok_iv != "IV":
            return tok_iv
        before = text[: m.start()]
        if _IV_GUARD_RE.search(before):
            return tok_iv
        return "intravenous"

    text = _IV_RE.sub(_repl_iv, text)

    # OD: expand to "right eye" ONLY on explicit ophthalmic cue (never cream/lotion/gel/patch)
    route_low = (route or "").strip().lower()

    def _repl_od(m: re.Match) -> str:
        tok_od = m.group(0)
        if "." not in tok_od and tok_od != "OD":
            return tok_od
        if _NON_OPHTHALMIC_VEHICLE_RE.search(text):
            return tok_od
        before_words = _ALNUM_WORD_RE.findall(text[: m.start()])
        window = " ".join(before_words[-6:])
        if route_low == "ophthalmic" or _OD_OPHTHALMIC_RE.search(window):
            return "right eye"
        return tok_od

    text = _OD_RE.sub(_repl_od, text)

    # St.: expand to "Street" ONLY when preceded by a digit or street name (never "St. John's Wort")
    def _repl_st(m: re.Match) -> str:
        before = text[: m.start()]
        if _STREET_PRECEDING_RE.search(before):
            return "Street"
        return m.group(0)

    text = _ST_RE.sub(_repl_st, text)
    return text


class ClinicalNormalizer:
    def __init__(self, lexicon_path: Optional[Path] = None, kg: Optional[PharmacyKG] = None):
        self.prefer_phonetic_drugs: Set[str] = set()
        self.kg: Optional[PharmacyKG] = None
        self._known_drug_surfaces: Set[str] = set()
        if lexicon_path is not None:
            path = Path(lexicon_path)
            if path.exists():
                self.phonetic_lexicon: Dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
            else:
                self.phonetic_lexicon = {}
        elif kg is not None:
            self.kg = kg
            self.phonetic_lexicon = kg.get_phonetic_lexicon()
            self._load_prefer_phonetic(kg)
        elif DEFAULT_KG_PATH.exists():
            loaded_kg = PharmacyKG.load(DEFAULT_KG_PATH)
            self.kg = loaded_kg
            self.phonetic_lexicon = loaded_kg.get_phonetic_lexicon()
            self._load_prefer_phonetic(loaded_kg)
        else:
            self.phonetic_lexicon = {}

        if self.kg is not None:
            self._known_drug_surfaces.update(d.lower() for d in self.kg.drugs)
            self._known_drug_surfaces.update(b.lower() for b in self.kg.brand_to_drug)
        self._known_drug_surfaces.update(d.lower() for d in self.phonetic_lexicon)

        self._phonetic_patterns: List[Tuple[str, re.Pattern, str]] = [
            (
                drug.lower(),
                re.compile(
                    r"\b" + r"[-\s]+".join(re.escape(part) for part in drug.split("-")) + r"\b",
                    re.IGNORECASE,
                ),
                respelling,
            )
            for drug, respelling in sorted(
                self.phonetic_lexicon.items(), key=lambda kv: len(kv[0]), reverse=True
            )
        ]

    def _load_prefer_phonetic(self, kg: PharmacyKG) -> None:
        self.prefer_phonetic_drugs = {
            drug.lower()
            for drug, meta in kg.drugs.items()
            if meta.get("prefer_phonetic") is True and meta.get("phonetic")
        }

    def normalize(
        self,
        text: str,
        use_phonetics: bool = False,
        phonetic_targets: Optional[List[str]] = None,
        *,
        route: Optional[str] = None,
    ) -> str:
        out = text.strip()

        # Pass 1 — Markdown & Unicode Symbol Sanitization (including dashes & vulgar fractions)
        out = _MD_BULLET_RE.sub("", out)
        out = out.replace("**", "").replace("__", "").replace("`", "")
        out = out.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
        out = _UNICODE_FRAC_AFTER_DIGIT_RE.sub(
            lambda m: f"{m.group(1)} {_UNICODE_FRACTION_MAP[m.group(2)]}", out
        )
        out = _UNICODE_FRAC_RE.sub(lambda m: _UNICODE_FRACTION_MAP[m.group(1)], out)
        out = out.replace("\u00b5g", "mcg").replace("\u03bcg", "mcg")
        out = out.replace("×", "x")
        out = out.replace("°F", " degrees Fahrenheit").replace("°C", " degrees Celsius")
        out = out.replace("≥", "at least ").replace("≤", "at most ")

        # Pass 2 — Emergency & Phone Numbers
        out = _PHONE_11_RE.sub(_expand_phone_11, out)
        out = _PHONE_10_RE.sub(_expand_phone_10, out)
        out = _EMERGENCY_CODE_RE.sub(lambda m: " ".join(m.group(1)), out)

        # Pass 3 — Dates & 24h Times
        out = _DATE_MDY_RE.sub(_expand_date_mdy, out)
        out = _DATE_YMD_RE.sub(_expand_date_ymd, out)
        out = _TIME_24H_RE.sub(_expand_time_24h, out)

        # Pass 4 — DEA & Alphanumeric Rx IDs (with Denylist)
        out = _DEA_NUM_RE.sub(
            lambda m: f"D E A number {_spell_alphanumeric(m.group(1))}",
            out,
        )
        out = _RX_ID_RE.sub(
            lambda m: (
                m.group(0)
                if m.group(1).lower() in _RX_DENYLIST
                else _spell_rx_id(m.group(1), m.group(2))
            ),
            out,
        )

        # Pass 5 — ISMP Decimal Cleanup (leading zero repair, then integer & fractional trailing zeros)
        out = _NAKED_DECIMAL_RE.sub(r"0.\1", out)
        out = _TRAILING_INT_ZERO_RE.sub(r"\1", out)
        out = _TRAILING_FRAC_ZERO_RE.sub(r"\1", out)

        # Pass 6 — Concentrations, Dual-Ingredient Ratios & Percentages
        out = _EXPLICIT_RATIO_RE.sub(_expand_explicit_ratio, out)
        out = _IMPLICIT_RATIO_RE.sub(_expand_implicit_ratio, out)
        out = _PERCENT_RE.sub(r"\1 percent", out)

        # Pass 7 — Single Units (Singular/Plural + ISMP U/ug/cc)
        out = _SINGLE_UNIT_RE.sub(
            lambda m: f"{m.group(1)} {_unit_form(m.group(1), m.group(2))}",
            out,
        )

        # Pass 8 — Spoken Decimals, Mixed & Bare Fractions, Dosage Forms & Numeric Ranges
        out = _DECIMAL_RE.sub(_expand_decimal, out)
        out = _MIXED_FRAC_RE.sub(
            lambda m: f"{m.group(1)} and {_FRACTION_WORDS[m.group(2)]}", out
        )
        out = _BARE_FRAC_RE.sub(lambda m: _FRACTION_WORDS[m.group(1)], out)
        for pattern_re, replacement in _DOSAGE_ABBREV_COMPILED:
            out = pattern_re.sub(replacement, out)
        out = _RANGE_RE.sub(r"\1 to \2 \3", out)

        # Pass 9 — Word-Bounded Durations & Context-Guarded SIGs
        out = _DURATION_X_RE.sub(r"for \1", out)
        out = _Q_HOUR_RANGE_RE.sub(r"every \1 to \2 hours", out)
        out = _Q_HOUR_SINGLE_RE.sub(r"every \1 hours", out)
        out = _expand_context_guarded_sigs(out, self._known_drug_surfaces, route=route)
        for pattern_re, replacement in _SIG_CASE_SENSITIVE_COMPILED:
            out = pattern_re.sub(replacement, out)
        for pattern_re, replacement in _SIG_CASE_INSENSITIVE_COMPILED:
            out = pattern_re.sub(replacement, out)

        # De-hyphenate combination drug names so TTS never reads '-' aloud as "dash"
        def _repl_combo_hyphen(m: re.Match) -> str:
            full = m.group(1)
            parts = full.split("-")
            low = full.lower()
            if (
                low in self._known_drug_surfaces
                or all(p.lower() in self._known_drug_surfaces for p in parts)
                or (
                    not parts[1][0].isupper()
                    and any(p.lower().endswith(_COMBO_DRUG_STEMS) for p in parts)
                )
            ):
                return " ".join(parts)
            return full

        out = _HYPHEN_DRUG_RE.sub(_repl_combo_hyphen, out)

        # Pass 10 — Targeted & Shift-Left Phonetic Respelling
        if self._phonetic_patterns:
            if use_phonetics:
                if phonetic_targets is not None:
                    target_set: Optional[Set[str]] = set(self.prefer_phonetic_drugs)
                    for raw_t in phonetic_targets:
                        t_low = (raw_t or "").lower().strip()
                        if not t_low:
                            continue
                        target_set.add(t_low)
                        if "-" in t_low and t_low not in self.phonetic_lexicon:
                            for part in t_low.split("-"):
                                if part:
                                    target_set.add(part)
                else:
                    target_set = None
            elif self.prefer_phonetic_drugs:
                target_set = set(self.prefer_phonetic_drugs)
            else:
                target_set = set()

            if target_set is None or target_set:
                out_low = out.lower()
                for drug_low, pattern_re, respelling in self._phonetic_patterns:
                    if target_set is not None and drug_low not in target_set:
                        continue
                    drug_spaced = drug_low.replace("-", " ")
                    if drug_low not in out_low and drug_spaced not in out_low:
                        continue
                    out = pattern_re.sub(respelling, out)

        # Clean extra whitespace
        out = _WHITESPACE_RE.sub(" ", out).strip()
        return out

    def normalize_clinical_sig(self, raw_sig: str, *, route: Optional[str] = None) -> Optional[str]:
        """Fail-closed SIG normalizer rejecting un-speakable rates, dilutions, tapers, or leftover codes."""
        if not raw_sig or not isinstance(raw_sig, str) or not raw_sig.strip():
            return None
        sig_str = raw_sig.strip()
        if _SIG_UNSAFE_RATE_RE.search(sig_str):
            return None
        if _SIG_DILUTION_RE.search(sig_str):
            return None
        if _SIG_TAPER_RE.search(sig_str):
            return None
        route_low = (route or "").strip().lower()
        if re.search(r"\bOD\b|(?<![A-Za-z0-9_.])o\.d\.?(?![A-Za-z0-9_])", sig_str, re.IGNORECASE):
            if _NON_OPHTHALMIC_VEHICLE_RE.search(sig_str):
                return None
            if route_low != "ophthalmic" and not _OD_OPHTHALMIC_RE.search(sig_str):
                return None

        spoken = self.normalize(sig_str, route=route)
        if not spoken:
            return None
        if _LEFTOVER_NUM_SLASH_RE.search(spoken) or _LEFTOVER_ALPHA_SLASH_RE.search(spoken):
            return None
        if _LEFTOVER_UNICODE_RE.search(spoken):
            return None
        if _LEFTOVER_CLINICAL_CI_RE.search(spoken) or _LEFTOVER_CLINICAL_CS_RE.search(spoken):
            return None
        if _LEFTOVER_Q_CODE_RE.search(spoken):
            return None
        return spoken


_DEFAULT_NORMALIZER: Optional[ClinicalNormalizer] = None


def normalize_clinical_sig(
    raw_sig: str,
    *,
    route: Optional[str] = None,
    normalizer: Optional[ClinicalNormalizer] = None,
) -> Optional[str]:
    """Module-level fail-closed clinical SIG normalizer helper (M5)."""
    global _DEFAULT_NORMALIZER
    if normalizer is not None:
        return normalizer.normalize_clinical_sig(raw_sig, route=route)
    if _DEFAULT_NORMALIZER is None:
        _DEFAULT_NORMALIZER = ClinicalNormalizer()
    return _DEFAULT_NORMALIZER.normalize_clinical_sig(raw_sig, route=route)
