"""
normalizer.py
"Say It Right" clinical text normalization engine for TTS.
Converts medical abbreviations, alphanumeric IDs, decimals, ratios,
dates, times, phone numbers, and tricky drug names into unambiguous spoken text.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .knowledge_graph import DEFAULT_KG_PATH, PharmacyKG

SIG_MAP: Dict[str, str] = {
    r"\bRx:\s*": "Prescription: ",
    r"\bPO\b": "by mouth",
    r"\bBID\b": "twice daily",
    r"\bTID\b": "three times daily",
    r"\bQID\b": "four times daily",
    r"\bQD\b": "once daily",
    r"\bqHS\b": "every night at bedtime",
    r"\bnocte\b": "at night",
    r"\bPRN\b": "as needed",
    r"\bNKDA\b": "no known drug allergies",
    r"\bINR\b": "I N R",
    r"\bER\b": "extended release",
    r"\bXR\b": "extended release",
    r"\bSR\b": "sustained release",
    r"\bMBBS\b": "M B B S",
    r"\bMD\b": "M D",
    r"\bIVPB\b": "intravenous piggyback",
    r"\bIV\b": "intravenous",
    r"\bIM\b": "intramuscular",
    r"\bSubQ\b": "subcutaneous",
    r"\bSC\b": "subcutaneous",
    r"\bMDI\b": "metered dose inhaler",
    r"\bSTAT\b": "immediately",
    r"\bAC\b": "before meals",
    r"\bPC\b": "after meals",
    r"\bOD\b": "right eye",
    r"\bOS\b": "left eye",
    r"\bOU\b": "both eyes",
    r"\bq(\d+)h\b": r"every \1 hours",
    r"\bph\.\s*": "phone ",
}

UNIT_MAP: Dict[str, str] = {
    "mg": "milligrams",
    "mcg": "micrograms",
    "g": "grams",
    "ml": "milliliters",
    "mL": "milliliters",
    "L": "liters",
    "mEq": "milliequivalents",
    "IU": "international units",
}

_UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(UNIT_MAP, key=len, reverse=True))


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


def _expand_date(match: re.Match) -> str:
    raw = match.group(0)
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.strftime("%B %-d, %Y") if hasattr(dt, "strftime") else raw
        except ValueError:
            continue
    # Windows strftime doesn't support %-d
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw, fmt)
            return f"{dt.strftime('%B')} {dt.day}, {dt.year}"
        except ValueError:
            continue
    return raw


def _expand_time_24h(match: re.Match) -> str:
    hour = int(match.group(1))
    minute = match.group(2)
    suffix = "A M" if hour < 12 else "P M"
    display_hour = hour % 12 or 12
    if minute == "00":
        return f"{display_hour} {suffix}"
    return f"{display_hour}:{minute} {suffix}"


def _expand_phone(match: re.Match) -> str:
    area, prefix, line = match.group(1), match.group(2), match.group(3)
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


class ClinicalNormalizer:
    def __init__(self, lexicon_path: Optional[Path] = None, kg: Optional[PharmacyKG] = None):
        if lexicon_path is not None:
            path = Path(lexicon_path)
            if path.exists():
                self.phonetic_lexicon: Dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
            else:
                self.phonetic_lexicon = {}
        elif kg is not None:
            self.phonetic_lexicon = kg.get_phonetic_lexicon()
        elif DEFAULT_KG_PATH.exists():
            self.phonetic_lexicon = PharmacyKG.load(DEFAULT_KG_PATH).get_phonetic_lexicon()
        else:
            self.phonetic_lexicon = {}

    def normalize(
        self,
        text: str,
        use_phonetics: bool = False,
        phonetic_targets: Optional[List[str]] = None,
    ) -> str:
        out = text.strip()

        # 1. Expand phone numbers: (415) 555-0142
        out = re.sub(r"\((\d{3})\)\s*(\d{3})-(\d{4})", _expand_phone, out)

        # 2. Expand dates: 12/12/2026 or 2026-11-10
        out = re.sub(r"\b\d{2}/\d{2}/\d{4}\b", _expand_date, out)
        out = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", _expand_date, out)

        # 3. Expand 24h times: at 08:30
        out = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _expand_time_24h, out)

        # 4. Expand DEA / RX / alphanumeric codes so TTS doesn't read them as huge numbers
        out = re.sub(
            r"\bDEA\s*#\s*([A-Za-z0-9-]+)",
            lambda m: f"D E A number {_spell_alphanumeric(m.group(1))}",
            out,
        )
        out = re.sub(
            r"\b([A-Za-z]{2,5})-(\d{3,10})\b",
            lambda m: _spell_rx_id(m.group(1), m.group(2)),
            out,
        )

        # 5. Expand dosage ratios: 875 mg/125 mg -> 875 milligrams and 125 milligrams
        out = re.sub(
            rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\s*/\s*(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\b",
            lambda m: (
                f"{m.group(1)} {UNIT_MAP[m.group(2)]} and "
                f"{m.group(3)} {UNIT_MAP[m.group(4)]}"
            ),
            out,
        )

        # 6. Expand single units: 5 mg -> 5 milligrams
        out = re.sub(
            rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\b",
            lambda m: f"{m.group(1)} {UNIT_MAP[m.group(2)]}",
            out,
        )

        # 7. Expand decimals (e.g., 0.5 -> zero point five)
        out = re.sub(r"\b(\d+)\.(\d+)\b", _expand_decimal, out)

        # 8. Expand multiplication / duration symbol: × 7 days or x 7 days
        out = re.sub(r"[×x]\s*(\d+\s+days?)", r"for \1", out, flags=re.IGNORECASE)

        # 9. Expand Street / Doctor abbreviations
        out = re.sub(r"\bSt\.(?=\s+[A-Z]|\s*$)", "Street", out)
        out = re.sub(r"\bDr\.", "Doctor", out)

        # 10. Expand clinical SIG abbreviations
        for pattern, replacement in SIG_MAP.items():
            out = re.sub(pattern, replacement, out)

        # 11. Optional phonetic respelling for hard drug names (fallback or explicit mode)
        if use_phonetics and self.phonetic_lexicon:
            target_set = (
                {t.lower().strip() for t in phonetic_targets if t and t.strip()}
                if phonetic_targets is not None
                else None
            )
            for drug, respelling in self.phonetic_lexicon.items():
                if target_set is not None and drug.lower() not in target_set:
                    continue
                out = re.sub(rf"\b{re.escape(drug)}\b", respelling, out, flags=re.IGNORECASE)

        # Clean extra whitespace
        out = re.sub(r"\s+", " ", out).strip()
        return out
