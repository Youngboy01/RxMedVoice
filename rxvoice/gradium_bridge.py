"""
gradium_bridge.py
Clean wrapper around Gradium TTS & STT for RxVoice:
- TTS via REST (/post/speech/tts) and WebSocket streaming (tts_stream_wav)
- STT via GradiumClient WebSocket stream (with WAV chunking & keyword boosting)
- Layer 4 Round-Trip Verification with 6 typed verifiers (Date, Emergency/Phone,
  Rx-ID, Atomic Decimal & Unit-Bound Dose, LASA Hard-Reject, Multi-Word),
  audio sanity gate, dual sync/async_audit verify_mode, and HIPAA disk-cache toggle.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import io
import os
import re
import struct
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import requests

from .knowledge_graph import DEFAULT_KG_PATH, PharmacyKG, _phonetic_key
from .normalizer import ClinicalNormalizer

API_BASE = "https://api.gradium.ai/api"


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    spoken_text: str
    tts_ms: float
    roundtrip_transcript: str
    layer4_passed: bool
    retried_with_phonetics: bool
    duration_sec: float
    ttfa_ms: float = 0.0
    normalize_ms: float = 0.0


def wav_duration_seconds(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else 0.0
    except Exception:
        return 0.0


def _audio_sanity_ok(duration_sec: float, spoken_text: str) -> bool:
    """Enforce minimum duration and guard against severe TTS truncation."""
    if duration_sec < 0.3:
        return False
    # Count substantive space-delimited words (alnum len >= 2) so hyphenated phonetics
    # ("uh-pik-suh-ban") and comma-paced single digits/letters ("R X, 4, 0, 9, 2")
    # do not inflate the truncation word count.
    word_count = sum(
        1 for tok in spoken_text.split() if len(re.sub(r"[^A-Za-z0-9]", "", tok)) >= 2
    )
    if word_count >= 6 and duration_sec < word_count * 0.12:
        return False
    return True


def _patch_wav_header(wav_bytes: bytes) -> bytes:
    """Fix placeholder 0x7FFFFFFF/0xFFFFFFFF RIFF & data chunk sizes in streamed WAVs."""
    if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
        data_pos = wav_bytes.find(b"data", 12)
        if data_pos != -1 and data_pos + 8 <= len(wav_bytes):
            buf = bytearray(wav_bytes)
            buf[4:8] = struct.pack("<I", len(wav_bytes) - 8)
            buf[data_pos + 4 : data_pos + 8] = struct.pack("<I", len(wav_bytes) - (data_pos + 8))
            return bytes(buf)
    return wav_bytes


def extract_wav_pcm(wav_bytes: bytes, target_rate: int = 24000) -> Tuple[bytes, int]:
    import audioop

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())

    if channels == 2:
        pcm = audioop.tomono(pcm, sampwidth, 0.5, 0.5)
    if sampwidth != 2:
        pcm = audioop.lin2lin(pcm, sampwidth, 2)
    if rate != target_rate:
        pcm, _ = audioop.ratecv(pcm, 2, 1, rate, target_rate, None)
    return pcm, target_rate


_SPOKEN_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}

_SPOKEN_SINGLE_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_SPOKEN_DIGIT_WORD_RE = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_SPOKEN_DIGIT_STRICT_RE = r"(?:zero|one|two|three|four|five|six|seven|eight|nine)"
_SPOKEN_WHOLE_RE = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_SPOKEN_FRAC_UNIT_RE = r"(?:\d|zero|oh|one|two|three|four|five|six|seven|eight|nine)"

# Strictly disjoint canonical unit families for Verifier 4 (Atomic Decimal & Unit-Bound Dose)
_UNIT_FAMILY_REGEX = {
    "mg": r"(?:milligrams?|mg)\b",
    "mcg": r"(?:micrograms?|mcg)\b",
    "ug": r"(?:micrograms?|mcg)\b",
    "g": r"(?:grams?|g)\b",
    "ml": r"(?:milliliters?|ml)\b",
    "cc": r"(?:milliliters?|ml)\b",
    "l": r"(?:liters?|l)\b",
    "u": r"units?\b",
    "unit": r"units?\b",
    "units": r"units?\b",
    "iu": r"(?:international\s+units?|iu)\b",
    "meq": r"(?:milliequivalents?|meq)\b",
    "%": r"(?:percent\b|%)",
    "percent": r"(?:percent\b|%)",
}

_DATE_ISO_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_DATE_MDY_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_RX_ID_RE = re.compile(r"^([a-z]{2,5})-(\d{3,10})$")
_DOSE_ITEM_RE = re.compile(
    r"(?:\b(\d+(?:\.\d+)?)|\B(\.\d+))(?:\s*(mg|mcg|ug|g|ml|cc|l|iu|meq|units?|u|percent)\b|\s*(%))?",
    re.IGNORECASE,
)

_CACHED_LEXICON: Optional[dict] = None


def _get_phonetic_lexicon(kg: Optional[PharmacyKG] = None) -> dict:
    if kg is not None:
        return kg.get_phonetic_lexicon()
    global _CACHED_LEXICON
    if _CACHED_LEXICON is None:
        _CACHED_LEXICON = ClinicalNormalizer().phonetic_lexicon
    return _CACHED_LEXICON


def _build_decimal_norm(low: str) -> str:
    """Normalize spoken decimals ('zero point five', '0 point 1 2 5') and number words ('one'..'twelve')."""
    def _repl_decimal(m: re.Match) -> str:
        whole_raw = m.group(1)
        whole = _SPOKEN_NUMBER_WORDS.get(whole_raw, whole_raw)
        frac_tokens = re.findall(r"\d|[a-z]+", m.group(2))
        frac = "".join(_SPOKEN_SINGLE_DIGITS.get(ft, ft) for ft in frac_tokens)
        return f"{whole}.{frac}"

    out = re.sub(
        rf"\b({_SPOKEN_WHOLE_RE})\s+point\s+({_SPOKEN_FRAC_UNIT_RE}(?:[\s-]+{_SPOKEN_FRAC_UNIT_RE})*)\b",
        _repl_decimal,
        low,
    )
    num_words_re = "|".join(_SPOKEN_NUMBER_WORDS.keys())
    out = re.sub(
        rf"\b({num_words_re})\b",
        lambda m: _SPOKEN_NUMBER_WORDS[m.group(1)],
        out,
    )
    return out


def _matches_fuzzy_or_phonetic(
    targets: List[str],
    joined_candidates: List[str],
    candidate_pkeys: set,
) -> bool:
    for tgt in targets:
        if not tgt:
            continue
        pk = _phonetic_key(tgt)
        if len(pk) >= 4 and pk in candidate_pkeys:
            return True
        if any(
            difflib.SequenceMatcher(None, w, tgt).ratio() >= 0.72
            for w in joined_candidates
        ):
            return True
    return False


def _verify_date_token(t: str, low: str, decimal_norm: str, compact: str, compact_space: str) -> bool:
    m_iso = _DATE_ISO_RE.match(t)
    m_mdy = _DATE_MDY_RE.match(t)
    if m_iso:
        year, month, day = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
    elif m_mdy:
        month, day, year = int(m_mdy.group(1)), int(m_mdy.group(2)), int(m_mdy.group(3))
    else:
        return False
    try:
        dt = datetime(year, month, day)
    except ValueError:
        return t in low
    month_name = dt.strftime("%B").lower()
    day_re = rf"(?<!\d){dt.day}(?:st|nd|rd|th)?(?!\d)"
    year_re = rf"(?<!\d){dt.year}(?!\d)"
    month_ok = month_name in low or month_name in decimal_norm
    day_ok = any(re.search(day_re, v) for v in (decimal_norm, compact_space, compact))
    year_ok = any(re.search(year_re, v) for v in (decimal_norm, compact_space, compact))
    return (month_ok and day_ok and year_ok) or (t in low)


def _verify_rx_id_token(
    prefix: str,
    digits: str,
    low: str,
    compact: str,
    compact_space: str,
    compact_id: str = "",
) -> bool:
    digit_re = rf"(?<!\d){re.escape(digits)}(?!\d)"
    digits_ok = bool(
        re.search(digit_re, compact)
        or re.search(digit_re, compact_space)
        or (compact_id and re.search(digit_re, compact_id))
    )
    if not digits_ok:
        return False

    spaced_prefix = r"[\s,.-]+".join(re.escape(ch) for ch in prefix)
    prefix_ok = bool(
        re.search(rf"\b{re.escape(prefix)}(?:\b|\d)", low)
        or re.search(rf"\b{re.escape(prefix)}(?:\b|\d)", compact)
        or re.search(rf"\b{spaced_prefix}\b", low)
    )
    if not prefix_ok and prefix == "rx":
        prefix_ok = bool(re.search(r"\b(?:are\s+x|our\s+x|are\s+ex|our\s+ex|r\s+ex)\b", low))
    return prefix_ok


def _canonicalize_ismp_number(num_str: str) -> str:
    """Mirror ClinicalNormalizer Pass 5 ISMP cleanup: '.5' -> '0.5', '5.0' -> '5', '2.50' -> '2.5'."""
    s = num_str.strip()
    if s.startswith("."):
        s = "0" + s
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _phrase_present(phrase: str, low: str, words_set: set) -> bool:
    """Exact word-boundary presence check supporting single-word, hyphenated, and multi-word terms."""
    if not phrase:
        return False
    if " " not in phrase and "-" not in phrase:
        return phrase in words_set
    return bool(re.search(rf"\b{re.escape(phrase)}\b", low))


def _verify_dose_or_numeric_token(
    t: str,
    decimal_norm: str,
    compact: str,
    compact_space: str,
    compact_id: str = "",
) -> bool:
    t_norm = t.replace("\u00b5g", "mcg").replace("\u03bcg", "mcg")
    matches = list(_DOSE_ITEM_RE.finditer(t_norm))
    if not matches:
        return False
    for m in matches:
        raw_num = m.group(1) or m.group(2)
        if not raw_num:
            return False
        num_str = _canonicalize_ismp_number(raw_num)
        unit_str = (m.group(3) or m.group(4) or "").lower().strip()
        if unit_str:
            unit_re = _UNIT_FAMILY_REGEX.get(unit_str)
            if not unit_re:
                return False
            pat = rf"(?<!\d){re.escape(num_str)}(?!\d)(?:\s+(?:[a-z]+\s+){{0,2}}|\s*){unit_re}"
            if not re.search(pat, decimal_norm):
                return False
        else:
            num_pat = rf"(?<!\d){re.escape(num_str)}(?!\d)"
            if "." in num_str:
                if not re.search(num_pat, decimal_norm):
                    return False
            else:
                if not (
                    re.search(num_pat, decimal_norm)
                    or re.search(num_pat, compact)
                    or re.search(num_pat, compact_space)
                    or (len(num_str) >= 4 and compact_id and re.search(num_pat, compact_id))
                ):
                    return False
    return True


def check_critical_tokens(
    roundtrip_text: str,
    critical_tokens: List[str],
    kg: Optional[PharmacyKG] = None,
) -> Tuple[bool, List[str]]:
    """Verify every critical token survived TTS -> STT using 6 typed clinical verifiers."""
    if not critical_tokens:
        return True, []
    low = roundtrip_text.lower()

    # View 1: decimal_norm (canonical decimals + spoken number words -> digits)
    decimal_norm = _build_decimal_norm(low)

    # Spoken single-digit runs for compact views (e.g. "four, zero, nine, two" -> "4092")
    spoken_digits = re.sub(
        rf"\b({_SPOKEN_DIGIT_WORD_RE}(?:[\s,-]+{_SPOKEN_DIGIT_WORD_RE})+)\b",
        lambda m: "".join(_SPOKEN_SINGLE_DIGITS[w] for w in re.findall(r"[a-z]+", m.group(1))),
        low,
    )
    spoken_digits = re.sub(
        rf"\b({_SPOKEN_DIGIT_STRICT_RE})\b",
        lambda m: _SPOKEN_SINGLE_DIGITS[m.group(1)],
        spoken_digits,
    )

    # View 2: compact (collapses single-digit runs separated by [\s,-]+)
    compact = re.sub(
        r"(?<!\d)(\d(?:[\s,-]+\d)+)(?!\d)",
        lambda m: re.sub(r"[\s,-]+", "", m.group(1)),
        spoken_digits,
    )
    # View 3: compact_space (collapses space-only single-digit runs, preserving commas)
    compact_space = re.sub(
        r"(?<!\d)(\d(?:\s+\d)+)(?!\d)",
        lambda m: re.sub(r"\s+", "", m.group(1)),
        spoken_digits,
    )
    # View 4: compact_id (used strictly for >=7-digit phones, Rx-IDs, and >=4-digit bare IDs;
    # collapses STT-chunked multi-digit runs like "4, 092", "40-92", "(415) 555-0142" while
    # never crossing calendar date boundaries or words, and never used for doses/decimals/<4-digit counts)
    date_guarded = re.sub(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
        r"\s+(\d{1,2})\s*,\s*(\d{4})\b",
        r"\1 \2 year \3",
        spoken_digits,
    )
    phone_unwrapped = re.sub(r"\((\d{3})\)\s*", r"\1-", date_guarded)
    compact_id = re.sub(
        r"(?<!\d)(\d+(?:[\s,-]+\d+)+)(?!\d)",
        lambda m: re.sub(r"[\s,-]+", "", m.group(1)),
        phone_unwrapped,
    )

    words = re.findall(r"[a-z]+", low)
    words_set = set(words)
    joined_candidates = list(words)
    for n in (2, 3, 4, 5):
        for i in range(len(words) - n + 1):
            joined_candidates.append("".join(words[i : i + n]))
    candidate_pkeys = {_phonetic_key(w) for w in joined_candidates if len(w) >= 3}
    lexicon = _get_phonetic_lexicon(kg=kg)

    missing: List[str] = []
    for tok in critical_tokens:
        t = tok.lower().strip()
        if not t:
            continue

        # Verifier 1: Date Verifier (MUST run before Emergency/Phone so ISO dates aren't phone numbers)
        if _DATE_ISO_RE.match(t) or _DATE_MDY_RE.match(t):
            if not _verify_date_token(t, low, decimal_norm, compact, compact_space):
                missing.append(tok)
            continue

        # Verifier 2: Emergency / Phone Verifier
        digits_only = re.sub(r"\D", "", t)
        has_letters = bool(re.search(r"[a-z]", t))
        if t in ("911", "988"):
            if not re.search(rf"(?<!\d){re.escape(digits_only)}(?!\d)", compact):
                missing.append(tok)
            continue
        if not has_letters and len(digits_only) >= 7:
            digit_pat = rf"(?<!\d){re.escape(digits_only)}(?!\d)"
            if not (re.search(digit_pat, compact) or re.search(digit_pat, compact_id)):
                missing.append(tok)
            continue

        # Verifier 3: Alphanumeric Rx-ID Verifier
        rx_m = _RX_ID_RE.match(t)
        if rx_m:
            if not _verify_rx_id_token(rx_m.group(1), rx_m.group(2), low, compact, compact_space, compact_id):
                missing.append(tok)
            continue

        # Verifier 4: Atomic Decimal & Unit-Bound Dose Verifier
        if re.search(r"\d", t):
            if not _verify_dose_or_numeric_token(t, decimal_norm, compact, compact_space, compact_id):
                missing.append(tok)
            continue

        # Verifier 5: LASA-Aware Drug Verifier (runs BEFORE Verifier 6 so multi-word LASA drugs
        # like "morphine sulfate" or "insulin lispro" always enforce LASA hard-reject)
        lasa_twins = (
            {e.other.lower() for e in kg.get_lasa_neighbors(t) if e.other}
            if kg is not None
            else set()
        )
        full_clean = re.sub(r"[^a-z]", "", t)
        full_phonetic = lexicon.get(t)
        full_phonetic_clean = re.sub(r"[^a-z]", "", full_phonetic.lower()) if full_phonetic else ""

        if lasa_twins:
            target_exact = _phrase_present(t, low, words_set) or (full_clean in words_set)
            # Hard Reject: if any LASA twin (single-word or multi-word) appears while target does NOT -> FAIL
            if not target_exact and any(_phrase_present(twin, low, words_set) for twin in lasa_twins):
                missing.append(tok)
                continue
            if target_exact:
                continue
            # Exact phonetic lexicon respelling match
            if full_phonetic and (
                full_phonetic.lower() in low or full_phonetic_clean in joined_candidates
            ):
                continue
            # Strict margin: best_score(cand, target) >= 0.85 AND > max(best_score(cand, twin)) + 0.05
            twin_cleans = [re.sub(r"[^a-z]", "", tw) for tw in lasa_twins if re.sub(r"[^a-z]", "", tw)]
            margin_ok = False
            for cand in joined_candidates:
                t_score = difflib.SequenceMatcher(None, cand, full_clean).ratio()
                if t_score >= 0.85:
                    max_twin = max(
                        (difflib.SequenceMatcher(None, cand, tc).ratio() for tc in twin_cleans),
                        default=0.0,
                    )
                    if t_score > max_twin + 0.05:
                        margin_ok = True
                        break
            if margin_ok:
                continue
            missing.append(tok)
            continue

        # Verifier 6: Multi-Word Non-Numeric Verifier (space-separated non-LASA phrases)
        space_parts = re.findall(r"[a-z]+", t)
        if " " in t and len(space_parts) >= 2:
            if t in low or t in compact:
                continue
            sig_words = [w for w in space_parts if len(w) >= 2] or space_parts
            if all(
                any(
                    w == sw or difflib.SequenceMatcher(None, w, sw).ratio() >= 0.80
                    for w in words
                )
                for sw in sig_words
            ):
                continue
            missing.append(tok)
            continue

        # Non-LASA drug or general single-word token
        if t in low or t in compact:
            continue

        full_targets = [full_clean] if full_clean else []
        if full_phonetic_clean:
            full_targets.append(full_phonetic_clean)

        if full_targets and _matches_fuzzy_or_phonetic(full_targets, joined_candidates, candidate_pkeys):
            continue

        if "-" in t:
            hyphen_parts = [re.sub(r"[^a-z]", "", p) for p in re.split(r"-+", t)]
            hyphen_parts = [p for p in hyphen_parts if p]
            phonetic_groups = full_phonetic.lower().split() if full_phonetic else []
            if hyphen_parts:
                all_parts_ok = True
                for idx, part in enumerate(hyphen_parts):
                    part_targets = [part]
                    part_lex = lexicon.get(part)
                    if part_lex:
                        part_targets.append(re.sub(r"[^a-z]", "", part_lex.lower()))
                    if len(phonetic_groups) == len(hyphen_parts):
                        part_targets.append(re.sub(r"[^a-z]", "", phonetic_groups[idx]))
                    if not _matches_fuzzy_or_phonetic(part_targets, joined_candidates, candidate_pkeys):
                        all_parts_ok = False
                        break
                if all_parts_ok:
                    continue

        missing.append(tok)
    return len(missing) == 0, missing


class GradiumBridge:
    def __init__(
        self,
        api_key: Optional[str] = None,
        language: str = "en",
        cache_dir: Optional[Path] = None,
        enable_disk_cache: bool = True,
        kg: Optional[PharmacyKG] = None,
    ):
        self.api_key = api_key or os.environ.get("GRADIUM_API_KEY", "")
        self.language = language
        self._voice_cache = {}
        self.last_session_id: Optional[str] = None
        self.enable_disk_cache = bool(enable_disk_cache)
        if kg is not None:
            self.kg: Optional[PharmacyKG] = kg
        elif DEFAULT_KG_PATH.exists():
            self.kg = PharmacyKG.load(DEFAULT_KG_PATH)
        else:
            self.kg = None
        self.normalizer = ClinicalNormalizer(kg=self.kg)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (
            Path(__file__).resolve().parent.parent / "outputs" / "cache"
        )
        if self.enable_disk_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._verify_lock = threading.Lock()
        self._verify_threads: List[threading.Thread] = []

    def flush_verify_threads(self, timeout: Optional[float] = None) -> None:
        """Join all active async_audit verification threads."""
        with self._verify_lock:
            threads = list(self._verify_threads)
            self._verify_threads.clear()
        for t in threads:
            if t.is_alive():
                t.join(timeout=timeout)

    def _headers(self) -> dict:
        if not self.api_key:
            raise RuntimeError("GRADIUM_API_KEY not found in environment.")
        return {"x-api-key": self.api_key}

    def pick_voice(self, language: Optional[str] = None, index: int = 0) -> dict:
        lang = language or self.language
        cache_key = f"{lang}:{index}"
        if cache_key not in self._voice_cache:
            resp = requests.get(
                f"{API_BASE}/voices/",
                headers=self._headers(),
                params={"include_catalog": "true"},
                timeout=30,
            )
            resp.raise_for_status()
            matches = [v for v in resp.json() if v.get("language") == lang]
            if not matches:
                raise RuntimeError(f"No Gradium voices found for language={lang}")
            self._voice_cache[cache_key] = matches[min(index, len(matches) - 1)]
        return self._voice_cache[cache_key]

    def tts_wav(self, text: str, voice_id: Optional[str] = None, padding_bonus: float = 0.0) -> Tuple[bytes, float]:
        vid = voice_id or self.pick_voice()["uid"]
        cache_path: Optional[Path] = None
        if self.enable_disk_cache:
            cache_key = hashlib.sha256(f"{vid}|{padding_bonus}|{text}".encode("utf-8")).hexdigest()[:16]
            cache_path = self.cache_dir / f"tts_{cache_key}.wav"
            if cache_path.exists():
                return cache_path.read_bytes(), 0.0

        payload = {
            "voice_id": vid,
            "text": text,
            "output_format": "wav",
            "only_audio": True,
        }
        if padding_bonus:
            payload["json_config"] = {"padding_bonus": padding_bonus}

        t0 = time.perf_counter()
        resp = requests.post(
            f"{API_BASE}/post/speech/tts",
            headers=self._headers(),
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_session_id = resp.headers.get("X-Gradium-Session-Id")
        if cache_path is not None:
            cache_path.write_bytes(resp.content)
        return resp.content, elapsed_ms

    async def _stt_async(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
    ) -> str:
        import gradium

        client = gradium.client.GradiumClient(api_key=self.api_key)
        pcm_data, _ = extract_wav_pcm(wav_bytes)
        input_fmt = "pcm"

        # Stream in 3840-byte chunks (80ms frames at 24kHz 16-bit mono)
        chunk_size = 3840
        transcript_parts: List[str] = []

        json_cfg: dict = {"language": self.language}
        if keywords:
            json_cfg["keywords"] = {
                "words": keywords[:500],
                "boost": keyword_boost,
            }

        stt_kwargs: dict = {
            "model_name": "default",
            "input_format": input_fmt,
            "json_config": json_cfg,
        }
        if keyword_boost_id:
            stt_kwargs["keyword_boost_id"] = keyword_boost_id

        async with client.stt_realtime(**stt_kwargs) as stt:
            async def sender():
                for i in range(0, len(pcm_data), chunk_size):
                    await stt.send_audio(pcm_data[i : i + chunk_size])
                    await asyncio.sleep(0.01)
                await stt.send_eos()

            async def receiver():
                async for msg in stt:
                    if msg.get("type") == "text":
                        txt = msg.get("text", "").strip()
                        if txt:
                            transcript_parts.append(txt)
                    elif msg.get("type") == "end_of_stream":
                        return

            await asyncio.gather(sender(), receiver())

        return " ".join(transcript_parts).strip()

    def stt_wav(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
    ) -> Tuple[str, float]:
        cache_path: Optional[Path] = None
        if self.enable_disk_cache:
            boost_sig = f"{keyword_boost_id or ''}|{keyword_boost}|{','.join((keywords or [])[:500])}"
            cache_key = hashlib.sha256(wav_bytes + boost_sig.encode("utf-8")).hexdigest()[:16]
            cache_path = self.cache_dir / f"stt_{cache_key}.txt"
            if cache_path.exists():
                return cache_path.read_text(encoding="utf-8"), 0.0

        t0 = time.perf_counter()
        coro = self._stt_async(
            wav_bytes,
            keyword_boost_id=keyword_boost_id,
            keywords=keywords,
            keyword_boost=keyword_boost,
        )
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    text = pool.submit(asyncio.run, coro).result()
            else:
                text = loop.run_until_complete(coro)
        except RuntimeError:
            text = asyncio.run(coro)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cache_path is not None:
            cache_path.write_text(text, encoding="utf-8")
        return text, elapsed_ms

    async def _tts_stream_async(
        self,
        text: str,
        voice_id: str,
        padding_bonus: float = 0.0,
    ) -> Tuple[bytes, float, float]:
        import gradium

        client = gradium.client.GradiumClient(api_key=self.api_key)
        setup: gradium.TTSSetup = {
            "model_name": "default",
            "voice_id": voice_id,
            "output_format": "wav",
        }
        if padding_bonus:
            setup["json_config"] = {"padding_bonus": padding_bonus}

        t0 = time.perf_counter()
        ttfa_ms: Optional[float] = None
        chunks: List[bytes] = []
        stream = await client.tts_stream(setup, text)
        async for chunk in stream.iter_bytes():
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(chunk)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return _patch_wav_header(b"".join(chunks)), (ttfa_ms or total_ms), total_ms

    def tts_stream_wav(
        self,
        text: str,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
    ) -> Tuple[bytes, float, float]:
        """Stream TTS via WebSocket and return (wav_bytes, ttfa_ms, total_ms)."""
        vid = voice_id or self.pick_voice()["uid"]
        cache_path: Optional[Path] = None
        if self.enable_disk_cache:
            cache_key = hashlib.sha256(f"stream|{vid}|{padding_bonus}|{text}".encode("utf-8")).hexdigest()[:16]
            cache_path = self.cache_dir / f"tts_stream_{cache_key}.wav"
            if cache_path.exists():
                return _patch_wav_header(cache_path.read_bytes()), 0.0, 0.0

        coro = self._tts_stream_async(text, vid, padding_bonus=padding_bonus)
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    wav_bytes, ttfa_ms, total_ms = pool.submit(asyncio.run, coro).result()
            else:
                wav_bytes, ttfa_ms, total_ms = loop.run_until_complete(coro)
        except RuntimeError:
            wav_bytes, ttfa_ms, total_ms = asyncio.run(coro)
        if cache_path is not None:
            cache_path.write_bytes(wav_bytes)
        return wav_bytes, ttfa_ms, total_ms

    def _synthesize_once(
        self,
        spoken_text: str,
        voice_id: Optional[str],
        padding_bonus: float,
        use_streaming: bool,
    ) -> Tuple[bytes, float, float]:
        if use_streaming:
            return self.tts_stream_wav(spoken_text, voice_id=voice_id, padding_bonus=padding_bonus)
        wav_bytes, total_ms = self.tts_wav(spoken_text, voice_id=voice_id, padding_bonus=padding_bonus)
        return wav_bytes, 0.0, total_ms

    def speak_and_verify(
        self,
        raw_text: str,
        critical_tokens: Optional[List[str]] = None,
        out_path: Optional[Path] = None,
        voice_id: Optional[str] = None,
        use_streaming: bool = False,
        verify_mode: str = "sync",
        on_audit_failure: Optional[Callable[[List[str]], None]] = None,
    ) -> SynthesisResult:
        """
        Normalize text -> synthesize with Gradium TTS (REST or streaming) -> verify with Layer 4 STT.

        verify_mode:
          - "sync" (default): synchronous TTS -> STT -> check_critical_tokens() -> Pass 2 retry.
          - "async_audit": returns streamed/REST audio immediately for < 1 s live telephony and
            runs Layer 4 STT audit on a tracked daemon thread, invoking on_audit_failure on mismatch.
        """
        if verify_mode not in ("sync", "async_audit"):
            raise ValueError(f"Unsupported verify_mode: {verify_mode!r}")

        tokens = critical_tokens or []
        kw_list: List[str] = []
        seen_kw = set()
        for t in tokens:
            if re.search(r"\d", t):
                continue
            for word in re.findall(r"[a-zA-Z]{4,}", t):
                for variant in (word.lower(), word.capitalize()):
                    if variant not in seen_kw:
                        seen_kw.add(variant)
                        kw_list.append(variant)
        verify_keywords = kw_list[:500] or None

        norm_t0 = time.perf_counter()
        spoken = self.normalizer.normalize(raw_text, use_phonetics=False)
        normalize_ms = (time.perf_counter() - norm_t0) * 1000.0
        wav_bytes, ttfa_ms, tts_ms = self._synthesize_once(
            spoken, voice_id=voice_id, padding_bonus=0.0, use_streaming=use_streaming
        )
        duration_sec = wav_duration_seconds(wav_bytes)
        audio_ok = _audio_sanity_ok(duration_sec, spoken)

        if verify_mode == "async_audit":
            if out_path:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(wav_bytes)

            def _audit_worker() -> None:
                try:
                    rt_text, _ = self.stt_wav(wav_bytes, keywords=verify_keywords)
                    tokens_ok, missing_toks = check_critical_tokens(rt_text, tokens, kg=self.kg)
                    if (not tokens_ok or not audio_ok) and on_audit_failure is not None:
                        failed_items = list(missing_toks)
                        if not audio_ok:
                            failed_items.append("audio_sanity_failed")
                        on_audit_failure(failed_items)
                except Exception:
                    if on_audit_failure is not None:
                        on_audit_failure(["audit_exception"])

            worker = threading.Thread(target=_audit_worker, daemon=True)
            with self._verify_lock:
                self._verify_threads = [t for t in self._verify_threads if t.is_alive()]
                self._verify_threads.append(worker)
            worker.start()

            return SynthesisResult(
                wav_bytes=wav_bytes,
                spoken_text=spoken,
                tts_ms=tts_ms,
                roundtrip_transcript="",
                layer4_passed=audio_ok,
                retried_with_phonetics=False,
                duration_sec=duration_sec,
                ttfa_ms=ttfa_ms,
                normalize_ms=normalize_ms,
            )

        # Synchronous verification ("sync")
        rt_text, _ = self.stt_wav(wav_bytes, keywords=verify_keywords)
        tokens_ok, missing = check_critical_tokens(rt_text, tokens, kg=self.kg)
        passed = tokens_ok and audio_ok
        retried_with_phonetics = False

        if not passed:
            missing_drugs = [
                m for m in missing
                if not re.search(r"\d", m) and m.lower() in self.normalizer.phonetic_lexicon
            ]
            if missing_drugs:
                retry_norm_t0 = time.perf_counter()
                retry_spoken = self.normalizer.normalize(
                    raw_text, use_phonetics=True, phonetic_targets=missing_drugs
                )
                normalize_ms += (time.perf_counter() - retry_norm_t0) * 1000.0
                retry_padding = 0.6
            else:
                retry_spoken = spoken
                retry_padding = 0.8

            retry_wav, retry_ttfa, tts_ms_retry = self._synthesize_once(
                retry_spoken,
                voice_id=voice_id,
                padding_bonus=retry_padding,
                use_streaming=use_streaming,
            )
            tts_ms += tts_ms_retry
            retry_duration = wav_duration_seconds(retry_wav)
            retry_audio_ok = _audio_sanity_ok(retry_duration, retry_spoken)
            retry_rt_text, _ = self.stt_wav(retry_wav, keywords=verify_keywords)
            tokens_retry_ok, missing_retry = check_critical_tokens(retry_rt_text, tokens, kg=self.kg)
            passed_retry = tokens_retry_ok and retry_audio_ok

            # No-downgrade guard: only replace Pass 1 audio if retry passes or improves verification
            improved = (
                passed_retry
                or (retry_audio_ok and len(missing_retry) < len(missing))
                or (not audio_ok and retry_audio_ok and len(missing_retry) <= len(missing))
            )
            if improved:
                wav_bytes = retry_wav
                spoken = retry_spoken
                rt_text = retry_rt_text
                passed = passed_retry
                duration_sec = retry_duration
                ttfa_ms = retry_ttfa
                retried_with_phonetics = bool(missing_drugs)

        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)

        return SynthesisResult(
            wav_bytes=wav_bytes,
            spoken_text=spoken,
            tts_ms=tts_ms,
            roundtrip_transcript=rt_text,
            layer4_passed=passed,
            retried_with_phonetics=retried_with_phonetics,
            duration_sec=duration_sec,
            ttfa_ms=ttfa_ms,
            normalize_ms=normalize_ms,
        )
