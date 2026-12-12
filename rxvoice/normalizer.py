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
    (r"\bBID\b", "twice daily"),
    (r"\bTID\b", "three times daily"),
    (r"\bQID\b", "four times daily"),
    (r"\bQOD\b", "every other day"),
    (r"\bQD\b", "once daily"),
    (r"\bTIW\b", "three times weekly"),
    (r"\bQWK\b", "once weekly"),
    (r"\bqHS\b", "every night at bedtime"),
    (r"\bnocte\b", "at night"),
    (r"\bPRN\b", "as needed"),
    (r"\bNKDA\b", "no known drug allergies"),
    (r"\bIVPB\b", "intravenous piggyback"),
    (r"\bSubQ\b", "subcutaneous"),
    (r"\bMDI\b", "metered dose inhaler"),
    (r"\btabs\b", "tablets"),
    (r"\btab\b", "tablet"),
    (r"\bcaps\b", "capsules"),
    (r"\bcap\b", "capsule"),
    (r"\btsp\b", "teaspoon"),
    (r"\btbsp\b", "tablespoon"),
    (r"\bgtts\b", "drops"),
    (r"\bgtt\b", "drop"),
    (r"\bDr\.", "Doctor"),
    (r"\bph\.\s*", "phone "),
)

_SIG_CASE_SENSITIVE_COMPILED: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat), repl) for pat, repl in _SIG_CASE_SENSITIVE
)
_SIG_CASE_INSENSITIVE_COMPILED: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), repl) for pat, repl in _SIG_CASE_INSENSITIVE
)

_ER_GUARD_RE = re.compile(r"\b(?:the|to|at|visit(?:ing)?)\s+$", re.IGNORECASE)
_IV_GUARD_RE = re.compile(r"\b(?:stage|grade|type|class|schedule|phase)\s+$", re.IGNORECASE)
_OD_OPHTHALMIC_RE = re.compile(
    r"\b(?:drop|drops|gtt|gtts|eye|ophthalmic|instill|apply)\b", re.IGNORECASE
)
_STREET_PRECEDING_RE = re.compile(
    r"(?:\d\s+|\b(?:Main|Oak|Elm|Park|Market|Broad|First|Second|Third|"
    r"State|Church|Maple|Cedar|Pine|Center|High|Water|North|South|East|West)\s+)$",
    re.IGNORECASE,
)

# Pre-compiled Pass 1-9 static patterns (eliminates cold first-turn regex compile latency)
_MD_BULLET_RE = re.compile(r"^\s*[-*]\s+", re.MULTILINE)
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
_TRAILING_ZERO_RE = re.compile(
    r"\b(\d+)\.0+(?=\s*(?:(?:mg|mcg|ug|g|mL|ml|L|mEq|IU|U|cc|units?|tablets?|capsules?)\b|%))"
)
_NAKED_DECIMAL_RE = re.compile(r"(?<!\d)\.(\d+)")
_EXPLICIT_RATIO_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\s*/\s*(\d+(?:\.\d+)?)\s*({_RATIO_DENOM_PATTERN})\b"
)
_IMPLICIT_RATIO_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\s*/\s*({_PER_DENOM_PATTERN})\b"
)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_SINGLE_UNIT_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\b")
_DECIMAL_RE = re.compile(r"\b(\d+)\.(\d+)\b")
_FRAC_1_2_RE = re.compile(r"\b1/2\b")
_FRAC_1_4_RE = re.compile(r"\b1/4\b")
_FRAC_3_4_RE = re.compile(r"\b3/4\b")
_FRAC_1_3_RE = re.compile(r"\b1/3\b")
_FRAC_2_3_RE = re.compile(r"\b2/3\b")
_RANGE_RE = re.compile(
    r"\b(\d+)-(\d+)\s+(tablets?|capsules?|pills?|drops?|puffs?|minutes?|hours?|days?|weeks?|months?|milligrams?|micrograms?|milliliters?)\b",
    re.IGNORECASE,
)
_DURATION_X_RE = re.compile(
    r"\bx\s*(\d+\s+(?:days?|weeks?|months?|hours?|doses?))\b", re.IGNORECASE
)
_Q_HOUR_RANGE_RE = re.compile(r"\bq(\d+)-(\d+)h\b", re.IGNORECASE)
_Q_HOUR_SINGLE_RE = re.compile(r"\bq(\d+)h\b", re.IGNORECASE)
_RELEASE_RE = re.compile(r"\b(?:ER|XR|SR)\b")
_IV_RE = re.compile(r"\bIV\b")
_OD_RE = re.compile(r"\bOD\b")
_ST_RE = re.compile(r"\bSt\.")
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


def _expand_context_guarded_sigs(text: str) -> str:
    """Apply context-guarded ER/XR/SR, IV, OD, and St. expansions."""
    # ER / XR / SR: expand ONLY when NOT preceded by the/to/at/visit(ing)
    def _repl_release(m: re.Match) -> str:
        before = text[: m.start()]
        if _ER_GUARD_RE.search(before):
            return m.group(0)
        return "sustained release" if m.group(0) == "SR" else "extended release"

    text = _RELEASE_RE.sub(_repl_release, text)

    # IV: expand ONLY when NOT preceded by stage/grade/type/class/schedule/phase
    def _repl_iv(m: re.Match) -> str:
        before = text[: m.start()]
        if _IV_GUARD_RE.search(before):
            return m.group(0)
        return "intravenous"

    text = _IV_RE.sub(_repl_iv, text)

    # OD: expand to "right eye" ONLY when preceded within 6 words by ophthalmic cues
    def _repl_od(m: re.Match) -> str:
        before_words = _ALNUM_WORD_RE.findall(text[: m.start()])
        window = " ".join(before_words[-6:])
        if _OD_OPHTHALMIC_RE.search(window):
            return "right eye"
        return m.group(0)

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
        if lexicon_path is not None:
            path = Path(lexicon_path)
            if path.exists():
                self.phonetic_lexicon: Dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
            else:
                self.phonetic_lexicon = {}
        elif kg is not None:
            self.phonetic_lexicon = kg.get_phonetic_lexicon()
            self._load_prefer_phonetic(kg)
        elif DEFAULT_KG_PATH.exists():
            loaded_kg = PharmacyKG.load(DEFAULT_KG_PATH)
            self.phonetic_lexicon = loaded_kg.get_phonetic_lexicon()
            self._load_prefer_phonetic(loaded_kg)
        else:
            self.phonetic_lexicon = {}
        self._phonetic_patterns: List[Tuple[str, re.Pattern, str]] = [
            (drug.lower(), re.compile(rf"\b{re.escape(drug)}\b", re.IGNORECASE), respelling)
            for drug, respelling in self.phonetic_lexicon.items()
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
    ) -> str:
        out = text.strip()

        # Pass 1 — Markdown & Unicode Symbol Sanitization
        out = _MD_BULLET_RE.sub("", out)
        out = out.replace("**", "").replace("__", "").replace("`", "")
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

        # Pass 5 — ISMP Decimal Cleanup
        out = _TRAILING_ZERO_RE.sub(r"\1", out)
        out = _NAKED_DECIMAL_RE.sub(r"0.\1", out)

        # Pass 6 — Concentrations, Dual-Ingredient Ratios & Percentages
        out = _EXPLICIT_RATIO_RE.sub(_expand_explicit_ratio, out)
        out = _IMPLICIT_RATIO_RE.sub(_expand_implicit_ratio, out)
        out = _PERCENT_RE.sub(r"\1 percent", out)

        # Pass 7 — Single Units (Singular/Plural + ISMP U/ug/cc)
        out = _SINGLE_UNIT_RE.sub(
            lambda m: f"{m.group(1)} {_unit_form(m.group(1), m.group(2))}",
            out,
        )

        # Pass 8 — Spoken Decimals, Dose Fractions & Numeric Ranges
        out = _DECIMAL_RE.sub(_expand_decimal, out)
        out = _FRAC_1_2_RE.sub("one half", out)
        out = _FRAC_1_4_RE.sub("one quarter", out)
        out = _FRAC_3_4_RE.sub("three quarters", out)
        out = _FRAC_1_3_RE.sub("one third", out)
        out = _FRAC_2_3_RE.sub("two thirds", out)
        out = _RANGE_RE.sub(r"\1 to \2 \3", out)

        # Pass 9 — Word-Bounded Durations & Context-Guarded SIGs
        out = _DURATION_X_RE.sub(r"for \1", out)
        out = _Q_HOUR_RANGE_RE.sub(r"every \1 to \2 hours", out)
        out = _Q_HOUR_SINGLE_RE.sub(r"every \1 hours", out)
        out = _expand_context_guarded_sigs(out)
        for pattern_re, replacement in _SIG_CASE_SENSITIVE_COMPILED:
            out = pattern_re.sub(replacement, out)
        for pattern_re, replacement in _SIG_CASE_INSENSITIVE_COMPILED:
            out = pattern_re.sub(replacement, out)

        # Pass 10 — Targeted & Shift-Left Phonetic Respelling
        if self._phonetic_patterns:
            if use_phonetics:
                target_set = (
                    {t.lower().strip() for t in phonetic_targets if t and t.strip()}
                    | self.prefer_phonetic_drugs
                    if phonetic_targets is not None
                    else None
                )
            elif self.prefer_phonetic_drugs:
                target_set = set(self.prefer_phonetic_drugs)
            else:
                target_set = set()

            if target_set is None or target_set:
                out_low = out.lower()
                for drug_low, pattern_re, respelling in self._phonetic_patterns:
                    if target_set is not None and drug_low not in target_set:
                        continue
                    if drug_low not in out_low:
                        continue
                    out = pattern_re.sub(respelling, out)

        # Clean extra whitespace
        out = _WHITESPACE_RE.sub(" ", out).strip()
        return out
