"""
gradium_bridge.py
Clean wrapper around Gradium TTS & STT for RxVoice:
- VoiceTransport port & explicit DI (zero ambient credentials unless via from_env)
- Safe defaults: enable_disk_cache=False, allow_audio_export=False, audit_boost_mode="none"
- Resource-level _voice_catalog cache + multi-dimensional CallBudget (InMemory / SQLite)
- Native async APIs (stt_wav_async, tts_stream_wav_async, iter_tts_stream_async) + PlaybackGate
- Bounded sync L4 async_audit pool with terminal semaphore release
- Unified canonicalize_speech_stream(), verify_readback(), verify_caller_stt(), and check_critical_tokens()
- Real PCM signal integrity gate + canonical verification_status ("verified" | "pending" | "rejected")
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import difflib
import hashlib
import io
import logging
import math
import os
import re
import sqlite3
import struct
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Coroutine,
    Dict,
    FrozenSet,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    runtime_checkable,
)

import requests

from .knowledge_graph import DEFAULT_KG_PATH, PharmacyKG, _phonetic_key, poca_similarity
from .normalizer import ClinicalNormalizer, spell_identifier_digits
from .telemetry import configure_zero_phi_logger

API_BASE = "https://api.gradium.ai/api"
DEFAULT_MODEL_NAME = "default"
DEFAULT_OUTPUT_FORMAT = "wav"
VALID_DATA_BOUNDARIES: FrozenSet[str] = frozenset({"local", "in_vpc", "baa_zdr", "public_cloud"})
VALID_VERIFICATION_STATUSES: FrozenSet[str] = frozenset({"verified", "pending", "rejected"})
VALID_INTERRUPT_REASONS: FrozenSet[str] = frozenset({"barge_in", "emergency", "hold", "hangup"})

_BRIDGE_LOGGER = configure_zero_phi_logger(logging.getLogger("rxvoice.bridge"))
_T = TypeVar("_T")


class BudgetExceededError(RuntimeError):
    """Raised before dispatch when a Gradium API call would exceed its CallBudget."""


@runtime_checkable
class VoiceTransport(Protocol):
    """Port interface for swappable local/in-VPC/BAA/cloud voice perception & synthesis."""

    data_boundary: str

    def transcribe(
        self,
        wav_bytes: bytes,
        *,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
        keyword_boost_id: Optional[str] = None,
    ) -> Tuple[str, float]:
        ...

    def synthesize(
        self,
        text: str,
        *,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
        use_streaming: bool = False,
    ) -> Tuple[bytes, float, float]:
        ...


class InMemoryCallBudget:
    """Thread-safe multi-dimensional pre-flight budget ledger (L3)."""

    def __init__(
        self,
        *,
        max_tts_calls: Optional[int] = None,
        max_stt_calls: Optional[int] = None,
        max_catalog_calls: Optional[int] = None,
        max_tts_chars: Optional[int] = None,
        max_stt_audio_sec: Optional[float] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.max_tts_calls = max_tts_calls
        self.max_stt_calls = max_stt_calls
        self.max_catalog_calls = max_catalog_calls
        self.max_tts_chars = max_tts_chars
        self.max_stt_audio_sec = max_stt_audio_sec
        self.tts_calls = 0
        self.stt_calls = 0
        self.catalog_calls = 0
        self.tts_chars = 0
        self.stt_audio_sec = 0.0

    def reserve(
        self,
        *,
        tts_calls: int = 0,
        stt_calls: int = 0,
        catalog_calls: int = 0,
        tts_chars: int = 0,
        stt_audio_sec: float = 0.0,
    ) -> None:
        with self._lock:
            new_tts = self.tts_calls + tts_calls
            new_stt = self.stt_calls + stt_calls
            new_cat = self.catalog_calls + catalog_calls
            new_chars = self.tts_chars + tts_chars
            new_sec = self.stt_audio_sec + float(stt_audio_sec)

            if self.max_tts_calls is not None and new_tts > self.max_tts_calls:
                raise BudgetExceededError(f"TTS call limit exceeded ({new_tts} > {self.max_tts_calls})")
            if self.max_stt_calls is not None and new_stt > self.max_stt_calls:
                raise BudgetExceededError(f"STT call limit exceeded ({new_stt} > {self.max_stt_calls})")
            if self.max_catalog_calls is not None and new_cat > self.max_catalog_calls:
                raise BudgetExceededError(
                    f"Catalog call limit exceeded ({new_cat} > {self.max_catalog_calls})"
                )
            if self.max_tts_chars is not None and new_chars > self.max_tts_chars:
                raise BudgetExceededError(f"TTS char limit exceeded ({new_chars} > {self.max_tts_chars})")
            if self.max_stt_audio_sec is not None and new_sec > self.max_stt_audio_sec + 1e-6:
                raise BudgetExceededError(
                    f"STT audio seconds limit exceeded ({new_sec:.2f} > {self.max_stt_audio_sec:.2f})"
                )

            self.tts_calls = new_tts
            self.stt_calls = new_stt
            self.catalog_calls = new_cat
            self.tts_chars = new_chars
            self.stt_audio_sec = new_sec

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "tts_calls": self.tts_calls,
                "stt_calls": self.stt_calls,
                "catalog_calls": self.catalog_calls,
                "tts_chars": self.tts_chars,
                "stt_audio_sec": round(self.stt_audio_sec, 3),
                "max_tts_calls": self.max_tts_calls,
                "max_stt_calls": self.max_stt_calls,
                "max_catalog_calls": self.max_catalog_calls,
                "max_tts_chars": self.max_tts_chars,
                "max_stt_audio_sec": self.max_stt_audio_sec,
            }


class SQLiteCallBudget:
    """Multi-process atomic BEGIN IMMEDIATE budget ledger (L3)."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        max_tts_calls: Optional[int] = None,
        max_stt_calls: Optional[int] = None,
        max_catalog_calls: Optional[int] = None,
        max_tts_chars: Optional[int] = None,
        max_stt_audio_sec: Optional[float] = None,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_tts_calls = max_tts_calls
        self.max_stt_calls = max_stt_calls
        self.max_catalog_calls = max_catalog_calls
        self.max_tts_chars = max_tts_chars
        self.max_stt_audio_sec = max_stt_audio_sec
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.ledger_path, timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS call_budget_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    tts_calls INTEGER NOT NULL DEFAULT 0,
                    stt_calls INTEGER NOT NULL DEFAULT 0,
                    catalog_calls INTEGER NOT NULL DEFAULT 0,
                    tts_chars INTEGER NOT NULL DEFAULT 0,
                    stt_audio_sec REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO call_budget_state "
                "(id, tts_calls, stt_calls, catalog_calls, tts_chars, stt_audio_sec) "
                "VALUES (1, 0, 0, 0, 0, 0.0);"
            )
        finally:
            conn.close()

    def reserve(
        self,
        *,
        tts_calls: int = 0,
        stt_calls: int = 0,
        catalog_calls: int = 0,
        tts_chars: int = 0,
        stt_audio_sec: float = 0.0,
    ) -> None:
        conn = sqlite3.connect(self.ledger_path, timeout=5.0, isolation_level=None)
        in_tx = False
        try:
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True
            row = conn.execute(
                "SELECT tts_calls, stt_calls, catalog_calls, tts_chars, stt_audio_sec "
                "FROM call_budget_state WHERE id = 1"
            ).fetchone()
            cur_tts, cur_stt, cur_cat, cur_chars, cur_sec = row
            new_tts = cur_tts + tts_calls
            new_stt = cur_stt + stt_calls
            new_cat = cur_cat + catalog_calls
            new_chars = cur_chars + tts_chars
            new_sec = float(cur_sec) + float(stt_audio_sec)

            if self.max_tts_calls is not None and new_tts > self.max_tts_calls:
                raise BudgetExceededError(f"TTS call limit exceeded ({new_tts} > {self.max_tts_calls})")
            if self.max_stt_calls is not None and new_stt > self.max_stt_calls:
                raise BudgetExceededError(f"STT call limit exceeded ({new_stt} > {self.max_stt_calls})")
            if self.max_catalog_calls is not None and new_cat > self.max_catalog_calls:
                raise BudgetExceededError(
                    f"Catalog call limit exceeded ({new_cat} > {self.max_catalog_calls})"
                )
            if self.max_tts_chars is not None and new_chars > self.max_tts_chars:
                raise BudgetExceededError(f"TTS char limit exceeded ({new_chars} > {self.max_tts_chars})")
            if self.max_stt_audio_sec is not None and new_sec > self.max_stt_audio_sec + 1e-6:
                raise BudgetExceededError(
                    f"STT audio seconds limit exceeded ({new_sec:.2f} > {self.max_stt_audio_sec:.2f})"
                )

            conn.execute(
                """
                UPDATE call_budget_state
                SET tts_calls = ?, stt_calls = ?, catalog_calls = ?, tts_chars = ?, stt_audio_sec = ?
                WHERE id = 1
                """,
                (new_tts, new_stt, new_cat, new_chars, new_sec),
            )
            conn.execute("COMMIT;")
            in_tx = False
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            raise
        finally:
            conn.close()

    def snapshot(self) -> Dict[str, Any]:
        conn = sqlite3.connect(self.ledger_path, timeout=5.0)
        try:
            row = conn.execute(
                "SELECT tts_calls, stt_calls, catalog_calls, tts_chars, stt_audio_sec "
                "FROM call_budget_state WHERE id = 1"
            ).fetchone()
            return {
                "tts_calls": int(row[0]),
                "stt_calls": int(row[1]),
                "catalog_calls": int(row[2]),
                "tts_chars": int(row[3]),
                "stt_audio_sec": round(float(row[4]), 3),
                "max_tts_calls": self.max_tts_calls,
                "max_stt_calls": self.max_stt_calls,
                "max_catalog_calls": self.max_catalog_calls,
                "max_tts_chars": self.max_tts_chars,
                "max_stt_audio_sec": self.max_stt_audio_sec,
            }
        finally:
            conn.close()


class PlaybackGate:
    """Thread-safe epoch-fenced audio playback & barge-in gate (H8)."""

    def __init__(
        self,
        call_id: str,
        incarnation_id: Optional[str] = None,
        on_invalidate: Optional[Callable[[str, str, int, str], None]] = None,
    ) -> None:
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError("call_id must be a non-empty string")
        self.call_id: str = call_id.strip()
        self.incarnation_id: str = (
            incarnation_id.strip()
            if isinstance(incarnation_id, str) and incarnation_id.strip()
            else str(uuid.uuid4())
        )
        self._on_invalidate = on_invalidate
        self._lock = threading.Lock()
        self._generation: int = 0
        self._active: bool = True
        self._completed_generation: Optional[int] = None

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def begin_playback(self) -> int:
        """Allocate a new, unacknowledged generation before issuing an offer."""
        with self._lock:
            self._generation += 1
            self._completed_generation = None
            return self._generation

    def interrupt(self, reason: str = "barge_in") -> int:
        if reason not in VALID_INTERRUPT_REASONS:
            raise ValueError(f"Unsupported interrupt reason: {reason!r}")
        with self._lock:
            self._generation += 1
            self._completed_generation = None
            if reason == "hangup":
                self._active = False
            new_gen = self._generation
        if self._on_invalidate is not None:
            self._on_invalidate(self.call_id, self.incarnation_id, new_gen, reason)
        return new_gen

    def accept_frame(
        self,
        call_id: str,
        incarnation_id: str,
        generation: int,
        frame: Any = None,
    ) -> bool:
        del frame
        if type(generation) is not int:
            return False
        with self._lock:
            return (
                self._active is True
                and call_id == self.call_id
                and incarnation_id == self.incarnation_id
                and generation == self._generation
            )

    def mark_completed(self, call_id: str, incarnation_id: str, generation: int) -> bool:
        if type(generation) is not int:
            return False
        with self._lock:
            if (
                self._active is True
                and call_id == self.call_id
                and incarnation_id == self.incarnation_id
                and generation == self._generation
            ):
                self._completed_generation = generation
                return True
            return False

    def is_generation_completed(self, call_id: str, incarnation_id: str, generation: int) -> bool:
        if type(generation) is not int:
            return False
        with self._lock:
            return (
                self._active is True
                and call_id == self.call_id
                and incarnation_id == self.incarnation_id
                and self._completed_generation == generation
            )


@dataclass(init=False)
class SynthesisResult:
    wav_bytes: bytes
    spoken_text: str
    tts_ms: float
    roundtrip_transcript: str
    verification_status: Literal["verified", "pending", "rejected"]
    retried_with_phonetics: bool
    duration_sec: float
    ttfa_ms: float
    normalize_ms: float
    tts_cache_hit: bool
    stt_cache_hit: bool
    pass1_passed: Optional[bool]
    retry_count: int
    session_id: Optional[str]

    def __init__(
        self,
        wav_bytes: bytes,
        spoken_text: str,
        tts_ms: float,
        roundtrip_transcript: str,
        layer4_passed: Optional[bool] = None,
        retried_with_phonetics: bool = False,
        duration_sec: float = 0.0,
        ttfa_ms: float = 0.0,
        normalize_ms: float = 0.0,
        *,
        verification_status: Optional[Literal["verified", "pending", "rejected"]] = None,
        tts_cache_hit: bool = False,
        stt_cache_hit: bool = False,
        pass1_passed: Optional[bool] = None,
        retry_count: int = 0,
        session_id: Optional[str] = None,
    ) -> None:
        if verification_status is not None:
            if verification_status not in VALID_VERIFICATION_STATUSES:
                raise ValueError(f"Invalid verification_status: {verification_status!r}")
            resolved_status: Literal["verified", "pending", "rejected"] = verification_status
        elif layer4_passed is not None:
            resolved_status = "verified" if bool(layer4_passed) else "rejected"
        else:
            resolved_status = "rejected"

        self.wav_bytes = wav_bytes
        self.spoken_text = spoken_text
        self.tts_ms = float(tts_ms)
        self.roundtrip_transcript = roundtrip_transcript
        self.verification_status = resolved_status
        self.retried_with_phonetics = bool(retried_with_phonetics)
        self.duration_sec = float(duration_sec)
        self.ttfa_ms = float(ttfa_ms)
        self.normalize_ms = float(normalize_ms)
        self.tts_cache_hit = bool(tts_cache_hit)
        self.stt_cache_hit = bool(stt_cache_hit)
        self.pass1_passed = pass1_passed
        self.retry_count = int(retry_count)
        self.session_id = session_id

    @property
    def layer4_passed(self) -> bool:
        return self.verification_status == "verified"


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
    word_count = sum(
        1 for tok in spoken_text.split() if len(re.sub(r"[^A-Za-z0-9]", "", tok)) >= 2
    )
    if word_count >= 6 and duration_sec < word_count * 0.12:
        return False
    return True


def _check_pcm_integrity(wav_bytes: bytes, spoken_text: str) -> Tuple[bool, str]:
    """Validate WAV container, exact frame completeness, duration, AC signal energy, and clipping (H5)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except Exception:
        return False, "invalid_wav"

    if sampwidth != 2 or channels < 1 or framerate <= 0 or nframes <= 0:
        return False, "invalid_pcm_format"
    expected_bytes = nframes * channels * sampwidth
    if len(raw) != expected_bytes:
        return False, "truncated_pcm_buffer"

    duration_sec = nframes / float(framerate)
    if not _audio_sanity_ok(duration_sec, spoken_text):
        return False, "duration_or_truncation_failed"

    n_samples = len(raw) // 2
    samples = struct.unpack(f"<{n_samples}h", raw)
    total = sum(samples)
    mean = total / n_samples
    mean_sq = sum(s * s for s in samples) / n_samples
    pstdev = math.sqrt(max(0.0, mean_sq - mean * mean))
    if pstdev < 100.0:
        return False, "silent_or_dc_audio"

    clipped = sum(1 for s in samples if abs(s) >= 32760)
    clipped_pct = (clipped / n_samples) * 100.0
    if clipped_pct >= 1.0:
        return False, "clipped_audio"

    return True, "ok"


def _patch_wav_header(wav_bytes: bytes) -> bytes:
    """Fix placeholder 0x7FFFFFFF/0xFFFFFFFF RIFF & data chunk sizes in REST/streamed WAVs."""
    if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
        riff_size = struct.unpack_from("<I", wav_bytes, 4)[0]
        data_pos = -1
        pos = 12
        while pos + 8 <= len(wav_bytes):
            chunk_id = wav_bytes[pos : pos + 4]
            chunk_sz = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
            if chunk_id == b"data":
                data_pos = pos
                break
            if chunk_sz in (0x7FFFFFFF, 0xFFFFFFFF):
                break
            pos += 8 + chunk_sz + (chunk_sz & 1)
        if data_pos == -1:
            data_pos = wav_bytes.find(b"data", 12)
        if data_pos != -1 and data_pos + 8 <= len(wav_bytes):
            data_size = struct.unpack_from("<I", wav_bytes, data_pos + 4)[0]
            if riff_size in (0x7FFFFFFF, 0xFFFFFFFF) or data_size in (0x7FFFFFFF, 0xFFFFFFFF):
                buf = bytearray(wav_bytes)
                buf[4:8] = struct.pack("<I", len(wav_bytes) - 8)
                buf[data_pos + 4 : data_pos + 8] = struct.pack(
                    "<I", len(wav_bytes) - (data_pos + 8)
                )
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


def pcm_sha256(wav_bytes: bytes) -> str:
    """Compute SHA-256 of decoded PCM sample frames (pre-WAV-header / pre-perturbation) (M7)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
        return hashlib.sha256(pcm).hexdigest()
    except Exception:
        return hashlib.sha256(wav_bytes).hexdigest()


# ---------------------------------------------------------------------------
# Unified Canonical Speech-Stream Tokenizer & Readback Verifiers (C15, H6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpeechToken:
    kind: str
    value: Any


_MONTH_MAP: Dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_UNITS_NUM: Dict[str, int] = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS_NUM: Dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_ORDINAL_WORDS: Dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "twenty-first": 21, "twenty-second": 22,
    "twenty-third": 23, "twenty-fourth": 24, "twenty-fifth": 25,
    "twenty-sixth": 26, "twenty-seventh": 27, "twenty-eighth": 28,
    "twenty-ninth": 29, "thirtieth": 30, "thirty-first": 31,
}
_FRAC_DENOM_WORDS: Dict[str, int] = {
    "half": 2, "halves": 2,
    "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4,
    "third": 3, "thirds": 3,
    "fifth": 5, "fifths": 5,
    "eighth": 8, "eighths": 8,
}
_SINGLE_DIGIT_WORDS: Dict[str, str] = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

_CANON_UNIT_MAP: Dict[str, str] = {
    "mg": "mg", "milligram": "mg", "milligrams": "mg",
    "mcg": "mcg", "ug": "mcg", "microgram": "mcg", "micrograms": "mcg",
    "g": "g", "gram": "g", "grams": "g", "gramme": "g", "grammes": "g",
    "ml": "ml", "cc": "ml", "milliliter": "ml", "milliliters": "ml",
    "millilitre": "ml", "millilitres": "ml",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "u": "unit", "unit": "unit", "units": "unit",
    "iu": "iu",
    "meq": "meq", "milliequivalent": "meq", "milliequivalents": "meq",
    "%": "%", "percent": "%",
    "hr": "hr", "hour": "hr", "hours": "hr", "h": "hr",
    "day": "day", "days": "day",
    "min": "min", "minute": "min", "minutes": "min",
}
_PER_DENOM_UNITS: FrozenSet[str] = frozenset({"ml", "l", "hr", "day", "min"})
_MASS_OR_COUNT_DOSE_UNITS: FrozenSet[str] = frozenset({"mg", "mcg", "g", "ml", "l", "unit", "iu", "meq", "%"})

_RX_DENYLIST: FrozenSet[str] = frozenset({
    "omega", "covid", "sars", "vitamin", "coq", "type", "stage", "grade",
    "class", "phase", "step", "tier", "group", "table", "level",
})

_RELEASE_PHRASES: Mapping[str, str] = {
    "extended release": "ER",
    "extended-release": "ER",
    "sustained release": "SR",
    "sustained-release": "SR",
    "controlled release": "CR",
    "controlled-release": "CR",
    "delayed release": "DR",
    "delayed-release": "DR",
    "immediate release": "IR",
    "immediate-release": "IR",
    "er": "ER",
    "xr": "XR",
    "sr": "SR",
    "xl": "XL",
    "cr": "CR",
    "dr": "DR",
    "ir": "IR",
}

_US_UK_WORD_MAP: Dict[str, str] = {
    "cancelled": "canceled",
    "labelled": "labeled",
    "counselling": "counseling",
    "sulphate": "sulfate",
    "millilitre": "milliliter",
    "millilitres": "milliliters",
    "litre": "liter",
    "litres": "liters",
    "gramme": "gram",
    "grammes": "grams",
}

_NEGATION_WORDS: FrozenSet[str] = frozenset({
    "not", "no", "never", "without", "neither", "nor",
})

_GLUE_WORDS: FrozenSet[str] = frozenset({
    "a", "an", "the",
    "please", "thank", "thanks", "sorry", "hi", "hello", "hey",
    "i", "me", "my", "we", "our", "you", "your", "it", "its",
    "that", "this", "these", "those", "they", "them", "their", "there", "here",
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "s", "m", "re", "ve", "ll", "d",
})

_OOV_USAN_STEMS: Tuple[str, ...] = (
    "pril", "statin", "sartan", "olol", "prazole", "cillin", "mycin",
    "dipine", "zepam", "triptan", "gliptin", "tinib", "zumab", "xaban",
    "pram", "floxacin", "cycline", "conazole", "lukast", "glitazone",
)

_NON_ASCII_SUPERSCRIPTS = frozenset("\u00b2\u00b3\u00b9\u2070\u2074\u2075\u2076\u2077\u2078\u2079\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")

_KG_TOKEN_CACHE_LOCK = threading.Lock()
_KG_TOKEN_MAPS_CACHE: Dict[str, Tuple[Mapping[str, str], Mapping[str, str], Mapping[str, str], FrozenSet[str], Mapping[str, str], int]] = {}
_DEFAULT_KG_OBJ: Optional[PharmacyKG] = None


def _get_default_kg() -> Optional[PharmacyKG]:
    global _DEFAULT_KG_OBJ
    if _DEFAULT_KG_OBJ is None and DEFAULT_KG_PATH.exists():
        _DEFAULT_KG_OBJ = PharmacyKG.load(DEFAULT_KG_PATH)
    return _DEFAULT_KG_OBJ


def _get_kg_token_maps(
    kg: Optional[PharmacyKG],
) -> Tuple[Mapping[str, str], Mapping[str, str], Mapping[str, str], FrozenSet[str], Mapping[str, str], int]:
    """Return cached (surface_to_canon, collapsed_to_canon, phonetic_to_drug, warning_lasa, allergen_map, max_words)."""
    resolved_kg = kg if kg is not None else _get_default_kg()
    if resolved_kg is None:
        return {}, {}, {}, frozenset(), {}, 1

    cache_key = resolved_kg.version_sha256
    with _KG_TOKEN_CACHE_LOCK:
        cached = _KG_TOKEN_MAPS_CACHE.get(cache_key)
        if cached is not None:
            return cached

    surface_to_canon: Dict[str, str] = {}
    collapsed_to_canon: Dict[str, str] = {}
    brand_release_map: Dict[str, str] = {}

    for d in resolved_kg.drugs:
        d_norm = re.sub(r"[^a-z0-9]+", " ", d.lower()).strip()
        if d_norm:
            surface_to_canon[d_norm] = d
        c_key = re.sub(r"[\s-]+", "", d_norm)
        if c_key:
            collapsed_to_canon[c_key] = d

    for brand, canon in resolved_kg.brand_to_drug.items():
        b_norm = re.sub(r"[^a-z0-9]+", " ", brand.lower()).strip()
        if b_norm:
            surface_to_canon[b_norm] = canon
        c_key = re.sub(r"[\s-]+", "", b_norm)
        if c_key:
            collapsed_to_canon.setdefault(c_key, canon)
        spec = resolved_kg.product_spec_index.brand_specs.get(brand)
        if spec is not None and spec.release_form:
            brand_release_map[b_norm] = spec.release_form

    warning_set = frozenset(
        re.sub(r"[^a-z0-9]+", " ", w.lower()).strip()
        for w in resolved_kg.warning_only_lasa_terms
        if w.strip()
    )
    for w_norm in warning_set:
        surface_to_canon.setdefault(w_norm, w_norm)
        c_key = re.sub(r"[\s-]+", "", w_norm)
        if c_key:
            collapsed_to_canon.setdefault(c_key, w_norm)

    phonetic_lexicon = resolved_kg.get_phonetic_lexicon()
    phonetic_to_drug: Dict[str, str] = {}
    for d, p in phonetic_lexicon.items():
        p_norm = re.sub(r"[^a-z0-9]+", " ", p.lower()).strip()
        if p_norm:
            phonetic_to_drug[p_norm] = d
            p_coll = p_norm.replace(" ", "")
            collapsed_to_canon.setdefault(p_coll, d)

    # Also register component-wise surface/phonetic combinations for hyphenated KG combo drugs
    # (e.g. "amoxicillin clavulanate" partial or full phonetic respellings).
    for d in resolved_kg.drugs:
        if "-" not in d:
            continue
        parts = [pt for pt in d.split("-") if pt]
        if len(parts) < 2 or len(parts) > 3:
            continue
        part_variants: List[List[str]] = []
        for pt in parts:
            pt_surf = re.sub(r"[^a-z0-9]+", " ", pt.lower()).strip()
            variants = [pt_surf] if pt_surf else []
            pt_phon = phonetic_lexicon.get(pt)
            if pt_phon:
                pt_phon_norm = re.sub(r"[^a-z0-9]+", " ", pt_phon.lower()).strip()
                if pt_phon_norm and pt_phon_norm not in variants:
                    variants.append(pt_phon_norm)
            if not variants:
                part_variants = []
                break
            part_variants.append(variants)
        if not part_variants:
            continue
        combos = [[v] for v in part_variants[0]]
        for pv in part_variants[1:]:
            combos = [prev + [nxt] for prev in combos for nxt in pv]
        for combo in combos:
            joined = " ".join(combo)
            if joined not in surface_to_canon:
                phonetic_to_drug.setdefault(joined, d)
                collapsed_to_canon.setdefault(joined.replace(" ", ""), d)

    allergen_map: Dict[str, str] = {}
    for alias, groups in resolved_kg.allergy_alias_to_groups.items():
        a_norm = re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
        if not a_norm or a_norm in surface_to_canon:
            continue
        if groups:
            allergen_map[a_norm] = sorted(groups)[0]

    max_words = max(
        [len(k.split()) for k in surface_to_canon]
        + [len(k.split()) for k in phonetic_to_drug]
        + [len(k.split()) for k in allergen_map]
        + [1]
    )

    result = (
        surface_to_canon,
        collapsed_to_canon,
        phonetic_to_drug,
        warning_set,
        allergen_map,
        min(max_words, 20),
    )
    with _KG_TOKEN_CACHE_LOCK:
        _KG_TOKEN_MAPS_CACHE[cache_key] = result
    return result


def _get_phonetic_lexicon(kg: Optional[PharmacyKG] = None) -> dict:
    if kg is not None:
        return kg.get_phonetic_lexicon()
    def_kg = _get_default_kg()
    return def_kg.get_phonetic_lexicon() if def_kg is not None else {}


def _has_non_ascii_digit(tok: str) -> bool:
    for ch in tok:
        if ch in _NON_ASCII_SUPERSCRIPTS:
            return True
        if ch.isdigit() and not ("0" <= ch <= "9"):
            return True
    return False


def _preprocess_speech_text(text: str) -> str:
    """Normalize punctuation, symbols, and English contractions while preserving non-ASCII digits."""
    s = (text or "").strip()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    s = s.replace("\u00b5g", "mcg").replace("\u03bcg", "mcg")
    s = s.replace("\u00bd", " 1/2 ").replace("\u00bc", " 1/4 ").replace("\u00be", " 3/4 ")
    s = s.replace("\u2153", " 1/3 ").replace("\u2154", " 2/3 ")
    s = s.replace("%", " percent ")
    s = s.replace("\u2109", "°F").replace("\u2103", "°C")
    s = re.sub(r"(?<=\d)\s*°\s*(?=degrees?\b)", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\s*°\s*F(?![A-Za-z0-9])", " degrees fahrenheit ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\s*°\s*C(?![A-Za-z0-9])", " degrees celsius ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\s*°", " degrees ", s)

    # Expand contractions into explicit NOT tokens before punctuation stripping
    for pat, repl in (
        (r"\bcan't\b", "can not"),
        (r"\bcannot\b", "can not"),
        (r"\bdon't\b", "do not"),
        (r"\bdidn't\b", "did not"),
        (r"\bwon't\b", "will not"),
        (r"\bwouldn't\b", "would not"),
        (r"\bshouldn't\b", "should not"),
        (r"\bcouldn't\b", "could not"),
        (r"\bisn't\b", "is not"),
        (r"\baren't\b", "are not"),
        (r"\bwasn't\b", "was not"),
        (r"\bweren't\b", "were not"),
        (r"\bhasn't\b", "has not"),
        (r"\bhaven't\b", "have not"),
        (r"\bhadn't\b", "had not"),
    ):
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)

    # Split stuck alpha+digit dose/time patterns like "5mg", "apixaban5mg", "0.5mg", "8am", "8a.m."
    s = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", s)
    s = re.sub(r"(?<=\d)(?=(?:mg|mcg|ug|g|ml|l|iu|meq)\b)", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)(?=(?:a\.m\.?|p\.m\.?|am|pm)(?![A-Za-z0-9]))", " ", s, flags=re.IGNORECASE)
    return s


def _parse_int_words(words: Sequence[str], start: int) -> Tuple[Optional[int], int]:
    """Parse English integer words (0..999,999) from words[start:]. Returns (val, consumed)."""
    n = len(words)
    if start >= n:
        return None, 0
    w0 = words[start]
    if w0 in _UNITS_NUM:
        # Check for "<1..9> hundred ..." or "<1..9> thousand ..."
        total = _UNITS_NUM[w0]
        idx = start + 1
        if idx < n and words[idx] == "hundred":
            total *= 100
            idx += 1
            sub_val, sub_cons = _parse_int_words(words, idx)
            if sub_val is not None and sub_val < 100:
                total += sub_val
                idx += sub_cons
        if idx < n and words[idx] == "thousand":
            total *= 1000
            idx += 1
            sub_val, sub_cons = _parse_int_words(words, idx)
            if sub_val is not None and sub_val < 1000:
                total += sub_val
                idx += sub_cons
        return total, idx - start

    if w0 in _TENS_NUM:
        total = _TENS_NUM[w0]
        idx = start + 1
        if idx < n and words[idx] in _UNITS_NUM and 1 <= _UNITS_NUM[words[idx]] <= 9:
            total += _UNITS_NUM[words[idx]]
            idx += 1
        if idx < n and words[idx] == "thousand":
            total *= 1000
            idx += 1
            sub_val, sub_cons = _parse_int_words(words, idx)
            if sub_val is not None and sub_val < 1000:
                total += sub_val
                idx += sub_cons
        return total, idx - start

    return None, 0


def _parse_number_at(words: Sequence[str], start: int) -> Tuple[Optional[Fraction], int]:
    """Parse numeric literal, spoken decimal, spoken integer, or mixed/bare fraction."""
    n = len(words)
    if start >= n:
        return None, 0
    w0 = words[start]
    if _has_non_ascii_digit(w0):
        return None, 0

    # 1. Literal digit / decimal / slash fraction (e.g. "0.5", ".5", "5.0", "1/2", "1,000")
    if re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)", w0):
        clean_num = w0.replace(",", "")
        if clean_num.startswith("."):
            clean_num = "0" + clean_num
        base = Fraction(clean_num)
        idx = start + 1
        # Check spoken "point <digits>" after integer literal (e.g. "0 point 1 2 5")
        if "." not in clean_num and idx + 1 < n and words[idx] == "point":
            frac_digits: List[str] = []
            j = idx + 1
            while j < n:
                wj = words[j]
                if wj in _SINGLE_DIGIT_WORDS:
                    frac_digits.append(_SINGLE_DIGIT_WORDS[wj])
                    j += 1
                elif re.fullmatch(r"\d+", wj):
                    frac_digits.append(wj)
                    j += 1
                else:
                    break
            if frac_digits:
                return Fraction(f"{clean_num}.{''.join(frac_digits)}"), j - start
        # Check mixed fraction: "1 1/2" or "1 and 1/2" or "1 and one half" or "1 one half"
        if "." not in clean_num:
            j = idx
            if j < n and words[j] == "and":
                j += 1
            if j < n and re.fullmatch(r"\d+/\d+", words[j]):
                num_s, den_s = words[j].split("/")
                if int(den_s) != 0:
                    return base + Fraction(int(num_s), int(den_s)), j + 1 - start
            if j + 1 < n and words[j] in _UNITS_NUM and words[j + 1] in _FRAC_DENOM_WORDS:
                return base + Fraction(_UNITS_NUM[words[j]], _FRAC_DENOM_WORDS[words[j + 1]]), j + 2 - start
        return base, 1

    if re.fullmatch(r"\d+/\d+", w0):
        num_s, den_s = w0.split("/")
        if int(den_s) != 0:
            return Fraction(int(num_s), int(den_s)), 1
        return None, 0

    # 2. Spoken integer / decimal / fraction ("zero point five", "twenty five", "one half", "one and one half")
    int_val, cons = _parse_int_words(words, start)
    if int_val is not None:
        idx = start + cons
        if idx + 1 < n and words[idx] == "point":
            frac_digits = []
            j = idx + 1
            while j < n:
                wj = words[j]
                if wj in _SINGLE_DIGIT_WORDS:
                    frac_digits.append(_SINGLE_DIGIT_WORDS[wj])
                    j += 1
                elif re.fullmatch(r"\d+", wj):
                    frac_digits.append(wj)
                    j += 1
                else:
                    break
            if frac_digits:
                return Fraction(f"{int_val}.{''.join(frac_digits)}"), j - start
        # Bare spoken fraction ("one half", "three quarters")
        if cons == 1 and idx < n and words[idx] in _FRAC_DENOM_WORDS:
            return Fraction(int_val, _FRAC_DENOM_WORDS[words[idx]]), cons + 1
        # Mixed spoken fraction ("1 and one half", "one and one half")
        j = idx
        if j < n and words[j] == "and":
            j += 1
            if j + 1 < n and words[j] in _UNITS_NUM and words[j + 1] in _FRAC_DENOM_WORDS:
                return Fraction(int_val) + Fraction(_UNITS_NUM[words[j]], _FRAC_DENOM_WORDS[words[j + 1]]), j + 2 - start
            if j < n and re.fullmatch(r"\d+/\d+", words[j]):
                num_s, den_s = words[j].split("/")
                if int(den_s) != 0:
                    return Fraction(int_val) + Fraction(int(num_s), int(den_s)), j + 1 - start
        return Fraction(int_val), cons

    return None, 0


_DOTTED_INITIALISM_RE = re.compile(
    r"^(?:[Aa]\.[Mm]|[Pp]\.[Mm]|[Ii]\.[Nn]\.[Rr]|[Dd]\.[Ee]\.[Aa]|[Mm]\.[Dd]|[Mm]\.[Bb]\.[Bb]\.[Ss]|[Nn]\.[Ss]\.[Aa]\.[Ii]\.[Dd]\.?[Ss]?)\.?$"
)
_CONTIGUOUS_SPACED_INITIALISMS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("n", "s", "a", "i", "d", "s"), "nsaids"),
    (("n", "s", "a", "i", "d"), "nsaid"),
    (("m", "b", "b", "s"), "mbbs"),
    (("i", "n", "r"), "inr"),
    (("d", "e", "a"), "dea"),
    (("m", "d"), "md"),
)
_NON_RX_INITIALISMS: FrozenSet[str] = frozenset({
    "am", "pm", "inr", "dea", "md", "mbbs", "nsaid", "nsaids",
})


def _lex_raw_items_ex(text: str) -> List[Tuple[str, bool, str]]:
    """Split preprocessed text into (lowercased_item, was_uppercase, raw_surface) tuples."""
    pre = _preprocess_speech_text(text)
    pre = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", pre)
    raw_items: List[Tuple[str, bool, str]] = []
    pattern = re.compile(
        r"\d{4}-\d{1,2}-\d{1,2}"
        r"|\d{1,2}/\d{1,2}/\d{4}"
        r"|\b(?:1\.)?\d{3}\.\d{3}\.\d{4}\b"
        r"|(?<![A-Za-z0-9])[Nn]-[Ss][Aa][Ii][Dd][Ss]?(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])[Nn]\.[Ss]\.[Aa]\.[Ii]\.[Dd]\.?[Ss]?\.?(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])(?:[Aa]\.[Mm]|[Pp]\.[Mm]|[Ii]\.[Nn]\.[Rr]|[Dd]\.[Ee]\.[Aa]|[Mm]\.[Dd]|[Mm]\.[Bb]\.[Bb]\.[Ss])\.?(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9])[Dd][Rr]\.(?![A-Za-z0-9])"
        r"|[A-Za-z]{2,5}-\d{3,10}"
        r"|\d+(?:\.\d+)?/\d+(?:\.\d+)?"
        r"|\.\d+"
        r"|\d{1,2}(?:st|nd|rd|th|ST|ND|RD|TH)\b"
        r"|\d+(?:\.\d+)?"
        r"|[A-Za-z0-9\u00b2\u00b3\u00b9\u2070-\u2089\uff10-\uff19]+"
        r"|[,/;]"
    )
    for m in pattern.finditer(pre):
        raw_tok = m.group(0)
        low_tok = raw_tok.lower()
        if low_tok == "dr.":
            raw_items.append(("doctor", False, "dr."))
            continue
        if re.fullmatch(r"n-saids?", low_tok):
            raw_items.append((low_tok.replace("-", ""), False, low_tok))
            continue
        if _DOTTED_INITIALISM_RE.fullmatch(raw_tok):
            raw_items.append((low_tok.replace(".", ""), False, low_tok))
            continue
        is_upper = raw_tok.isalpha() and raw_tok.isupper()
        surf = raw_tok if raw_tok in ("AM", "PM") else low_tok
        raw_items.append((low_tok, is_upper, surf))
    return raw_items


def _lex_raw_items(text: str) -> List[Tuple[str, bool]]:
    """Split preprocessed text into (lowercased_item, was_uppercase) pairs."""
    return [(it, up) for it, up, _ in _lex_raw_items_ex(text)]


def _collapse_spaced_initialisms(
    raw_items: List[Tuple[str, bool, str]],
) -> List[Tuple[str, bool, str]]:
    """Collapse spaced clinical/time initialisms before glue-word filtering with strict context guards."""
    out: List[Tuple[str, bool, str]] = []
    k = 0
    n = len(raw_items)
    while k < n:
        matched_seq = False
        for seq, canon in _CONTIGUOUS_SPACED_INITIALISMS:
            slen = len(seq)
            if k + slen <= n and tuple(raw_items[j][0] for j in range(k, k + slen)) == seq:
                surf = " ".join(raw_items[j][2] for j in range(k, k + slen))
                out.append((canon, False, surf))
                k += slen
                matched_seq = True
                break
        if matched_seq:
            continue

        if k + 1 < n and (raw_items[k][0], raw_items[k + 1][0]) in (("a", "m"), ("p", "m")):
            both_upper = raw_items[k][1] and raw_items[k + 1][1]
            prev_it = out[-1][0] if out else ""
            follows_time_num = bool(
                prev_it
                and (
                    re.fullmatch(r"\d+(?:\.\d+)?", prev_it)
                    or prev_it in _UNITS_NUM
                    or prev_it in _TENS_NUM
                )
            )
            if both_upper or follows_time_num:
                canon_ap = raw_items[k][0] + raw_items[k + 1][0]
                surf = f"{raw_items[k][2]} {raw_items[k + 1][2]}"
                out.append((canon_ap, False, surf))
                k += 2
                continue

        out.append(raw_items[k])
        k += 1
    return out


_KNOWN_UNHYPHENATED_RX_PREFIXES: FrozenSet[str] = frozenset({
    "rx", "med", "pid", "id", "ndc", "lot",
})


def _canonicalize_speech_stream_with_surfaces(
    text: str, kg: Optional[PharmacyKG] = None
) -> Tuple[List[SpeechToken], List[str]]:
    """Tokenize raw/normalized/STT clinical speech into (SpeechTokens, raw_surfaces) (C15, H6)."""
    if not text or not str(text).strip():
        return [], []

    (
        surface_to_canon,
        collapsed_to_canon,
        phonetic_to_drug,
        _,
        allergen_map,
        max_kg_words,
    ) = _get_kg_token_maps(kg)
    resolved_kg = kg if kg is not None else _get_default_kg()
    brand_specs = resolved_kg.product_spec_index.brand_specs if resolved_kg is not None else {}

    raw_pairs = _collapse_spaced_initialisms(_lex_raw_items_ex(text))
    items = [p[0] for p in raw_pairs]
    uppers = [p[1] for p in raw_pairs]
    raw_surfs = [p[2] for p in raw_pairs]
    tokens: List[SpeechToken] = []
    surfaces: List[str] = []
    n = len(items)
    i = 0

    def _emit(tok: SpeechToken, surf: str) -> None:
        tokens.append(tok)
        surfaces.append(surf)

    def _consume_release_mod(idx: int) -> Tuple[Optional[str], int]:
        if idx >= n:
            return None, 0
        if idx + 1 < n:
            two = f"{items[idx]} {items[idx + 1]}"
            if two in _RELEASE_PHRASES:
                return _RELEASE_PHRASES[two], 2
        one = items[idx]
        if one in _RELEASE_PHRASES:
            if one == "dr" and not uppers[idx]:
                return None, 0
            return _RELEASE_PHRASES[one], 1
        return None, 0

    def _extract_digit_run_for_phone(
        start: int,
        *,
        allow_dash: bool = False,
        allow_spoken_pairs: bool = False,
    ) -> Tuple[Optional[str], int]:
        """Collect single/chunked digit runs separated by spaces/commas(/dash/pair-words for Rx-IDs)."""
        digits_parts: List[str] = []
        j = start
        last_digit_idx = -1
        while j < n:
            it = items[j]
            if it == "/":
                break
            if it == "," or (allow_dash and it in ("dash", "hyphen")):
                j += 1
                continue
            if re.fullmatch(r"\d+", it):
                if allow_spoken_pairs and j + 1 < n and items[j + 1] in ("hundred", "thousand"):
                    break
                digits_parts.append(it)
                last_digit_idx = j
                j += 1
            elif it in _SINGLE_DIGIT_WORDS:
                if allow_spoken_pairs and j + 1 < n and items[j + 1] in ("hundred", "thousand"):
                    break
                digits_parts.append(_SINGLE_DIGIT_WORDS[it])
                last_digit_idx = j
                j += 1
            elif allow_spoken_pairs and it in _UNITS_NUM and 10 <= _UNITS_NUM[it] <= 19:
                if j + 1 < n and items[j + 1] in ("hundred", "thousand"):
                    break
                digits_parts.append(str(_UNITS_NUM[it]))
                last_digit_idx = j
                j += 1
            elif allow_spoken_pairs and it in _TENS_NUM:
                if j + 1 < n and items[j + 1] in ("hundred", "thousand"):
                    break
                val = _TENS_NUM[it]
                if j + 1 < n and items[j + 1] in _UNITS_NUM and 1 <= _UNITS_NUM[items[j + 1]] <= 9:
                    if j + 2 < n and items[j + 2] in ("hundred", "thousand"):
                        break
                    val += _UNITS_NUM[items[j + 1]]
                    digits_parts.append(str(val))
                    last_digit_idx = j + 1
                    j += 2
                else:
                    digits_parts.append(str(val))
                    last_digit_idx = j
                    j += 1
            else:
                break
        if last_digit_idx == -1:
            return None, 0
        return "".join(digits_parts), (last_digit_idx + 1 - start)

    while i < n:
        tok = items[i]
        if tok in (",", ";"):
            i += 1
            continue

        # 0. Reject non-ASCII digits immediately via INVALID_NUM
        if _has_non_ascii_digit(tok):
            _emit(SpeechToken("INVALID_NUM", tok), tok)
            i += 1
            continue

        # 1a. Literal ISO or MDY Date
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", tok):
            y_s, m_s, d_s = tok.split("-")
            try:
                dt = datetime(int(y_s), int(m_s), int(d_s))
                _emit(SpeechToken("DATE", (dt.year, dt.month, dt.day)), tok)
            except ValueError:
                _emit(SpeechToken("INVALID_DATE", tok), tok)
            i += 1
            continue

        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", tok):
            m_s, d_s, y_s = tok.split("/")
            try:
                dt = datetime(int(y_s), int(m_s), int(d_s))
                _emit(SpeechToken("DATE", (dt.year, dt.month, dt.day)), tok)
            except ValueError:
                _emit(SpeechToken("INVALID_DATE", tok), tok)
            i += 1
            continue

        # 1b. Spoken Month Date ("December 20, 2026", "January 15th, 2027", "January twenty-first, 2027", "May 2 2026")
        if tok in _MONTH_MAP:
            month_num = _MONTH_MAP[tok]
            j = i + 1
            if j < n and items[j] == ",":
                j += 1
            if j < n and items[j] == "the":
                j += 1
            day_num: Optional[int] = None
            if j < n:
                m_ord = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?", items[j])
                if m_ord:
                    day_num = int(m_ord.group(1))
                    j += 1
                elif items[j] in _ORDINAL_WORDS:
                    day_num = _ORDINAL_WORDS[items[j]]
                    j += 1
                elif (
                    items[j] in ("twenty", "thirty")
                    and j + 1 < n
                    and items[j + 1] in _ORDINAL_WORDS
                    and 1 <= _ORDINAL_WORDS[items[j + 1]] <= 9
                ):
                    day_num = (20 if items[j] == "twenty" else 30) + _ORDINAL_WORDS[items[j + 1]]
                    j += 2
                else:
                    d_val, d_cons = _parse_int_words(items, j)
                    if d_val is not None and 1 <= d_val <= 31:
                        day_num = d_val
                        j += d_cons
            if day_num is not None:
                if j < n and items[j] == ",":
                    j += 1
                if j < n and re.fullmatch(r"\d{4}", items[j]):
                    year_num = int(items[j])
                    surf_dt = " ".join(items[i : j + 1])
                    try:
                        dt = datetime(year_num, month_num, day_num)
                        _emit(SpeechToken("DATE", (dt.year, dt.month, dt.day)), surf_dt)
                    except ValueError:
                        _emit(SpeechToken("INVALID_DATE", f"{tok} {day_num} {year_num}"), surf_dt)
                    i = j + 1
                    continue

        # 2. Alphanumeric Rx-ID (literal e.g. "rx-4092", "med-7319", or spaced/chunked "r, x-4, 092", "r x dash 4092", "are x 4 0 9 2")
        m_rx = re.fullmatch(r"([a-z]{2,5})-(\d{3,10})", tok)
        if m_rx and m_rx.group(1) not in _RX_DENYLIST:
            _emit(SpeechToken("RX_ID", (m_rx.group(1), m_rx.group(2))), tok)
            i += 1
            continue

        # Joined alpha+digits like "rx4092"
        m_rx_joined = re.fullmatch(r"([a-z]{2,5})(\d{3,10})", tok)
        if m_rx_joined and m_rx_joined.group(1) not in _RX_DENYLIST:
            _emit(SpeechToken("RX_ID", (m_rx_joined.group(1), m_rx_joined.group(2))), tok)
            i += 1
            continue

        # Spaced/homophone Rx-ID prefix ("r x", "r, x", "m e d", "are x", "our x", "are ex", "our ex")
        # or explicit un-hyphenated Rx prefix (known prefix or uppercase like "RX 40 92", "RX dash 4092", "ID 234")
        rx_pfx: Optional[str] = None
        rx_pfx_end = i
        if tok in ("are", "our", "r") and i + 1 < n and items[i + 1] in ("x", "ex"):
            rx_pfx = "rx"
            rx_pfx_end = i + 2
        elif (
            re.fullmatch(r"[a-z]{2,5}", tok)
            and tok not in _RX_DENYLIST
            and tok not in _NON_RX_INITIALISMS
            and (tok in _KNOWN_UNHYPHENATED_RX_PREFIXES or uppers[i])
        ):
            j = i + 1
            while j < n and items[j] in (",", "dash", "hyphen"):
                j += 1
            if j < n and (
                re.fullmatch(r"\d+", items[j])
                or items[j] in _UNITS_NUM
                or items[j] in _TENS_NUM
            ):
                rx_pfx = tok
                rx_pfx_end = i + 1
        elif len(tok) == 1 and tok.isalpha():
            letters: List[str] = [tok]
            j = i + 1
            while j < n and len(letters) < 5:
                if items[j] == ",":
                    j += 1
                    continue
                if len(items[j]) == 1 and items[j].isalpha():
                    letters.append(items[j])
                    j += 1
                else:
                    break
            if len(letters) >= 2:
                cand_pfx = "".join(letters)
                if cand_pfx not in _RX_DENYLIST and cand_pfx not in _NON_RX_INITIALISMS:
                    rx_pfx = cand_pfx
                    rx_pfx_end = j

        if rx_pfx is not None:
            dig_str, dig_cons = _extract_digit_run_for_phone(
                rx_pfx_end, allow_dash=True, allow_spoken_pairs=True
            )
            if dig_str is not None and 3 <= len(dig_str) <= 10:
                nxt_rx_idx = rx_pfx_end + dig_cons
                nxt_rx = items[nxt_rx_idx] if nxt_rx_idx < n else ""
                is_non_rx_unit = (
                    nxt_rx in _CANON_UNIT_MAP
                    or nxt_rx in (
                        "tablet", "tablets", "pill", "pills", "capsule", "capsules",
                        "drop", "drops", "puff", "puffs", "time", "times",
                        "day", "days", "week", "weeks", "month", "months", "year", "years",
                        "hundred", "thousand", "percent", "degree", "degrees",
                    )
                )
                if not is_non_rx_unit:
                    _emit(SpeechToken("RX_ID", (rx_pfx, dig_str)), " ".join(items[i : rx_pfx_end + dig_cons]))
                    i = rx_pfx_end + dig_cons
                    continue

        # 3. Emergency 911 / 988 and 7+ digit Phones (including dot-separated 10/11-digit phones)
        if re.fullmatch(r"(?:1\.)?\d{3}\.\d{3}\.\d{4}", tok):
            nxt = items[i + 1] if i + 1 < n else ""
            if nxt not in _CANON_UNIT_MAP and nxt not in ("tablet", "tablets", "pill", "pills", "refill", "refills"):
                _emit(SpeechToken("PHONE", tok.replace(".", "")), tok)
                i += 1
                continue

        if tok in ("911", "988"):
            # Guard against "911 mg" or "911 refills"
            nxt = items[i + 1] if i + 1 < n else ""
            if nxt not in _CANON_UNIT_MAP and nxt not in ("tablet", "tablets", "pill", "pills", "refill", "refills"):
                _emit(SpeechToken("PHONE", tok), tok)
                i += 1
                continue

        dig_run, dig_cons = _extract_digit_run_for_phone(i)
        if dig_run is not None:
            nxt_after = items[i + dig_cons] if i + dig_cons < n else ""
            is_dose_next = nxt_after in _CANON_UNIT_MAP
            if dig_run in ("911", "988") and not is_dose_next and nxt_after not in (
                "tablet", "tablets", "pill", "pills", "refill", "refills"
            ):
                _emit(SpeechToken("PHONE", dig_run), " ".join(items[i : i + dig_cons]))
                i += dig_cons
                continue
            if len(dig_run) >= 7 and not is_dose_next:
                _emit(SpeechToken("PHONE", dig_run), " ".join(items[i : i + dig_cons]))
                i += dig_cons
                continue

        # 4. Ratios & Doses & Numbers
        num_val, num_cons = _parse_number_at(items, i)
        if num_val is not None:
            j = i + num_cons
            u1 = _CANON_UNIT_MAP.get(items[j]) if j < n else None
            if u1 and u1 in _MASS_OR_COUNT_DOSE_UNITS:
                k = j + 1
                # Check explicit or implicit Ratio: "<num> <u1> (/ | per | and) [<den_num>] <u2>"
                if k < n and items[k] in ("/", "per", "and"):
                    conn_raw = items[k]
                    m_idx = k + 1
                    den_val, den_cons = _parse_number_at(items, m_idx)
                    if den_val is not None:
                        u2_idx = m_idx + den_cons
                        u2 = _CANON_UNIT_MAP.get(items[u2_idx]) if u2_idx < n else None
                        if u2:
                            expected_conn = "per" if u2 in _PER_DENOM_UNITS else "and"
                            # Require matching connector semantics when explicit words ("per"/"and") are spoken
                            if conn_raw == "/" or conn_raw == expected_conn:
                                _emit(
                                    SpeechToken("RATIO", (num_val, u1, expected_conn, den_val, u2)),
                                    " ".join(items[i : u2_idx + 1]),
                                )
                                i = u2_idx + 1
                                continue
                    else:
                        u2 = _CANON_UNIT_MAP.get(items[m_idx]) if m_idx < n else None
                        if u2 and u2 in _PER_DENOM_UNITS and conn_raw in ("/", "per"):
                            _emit(
                                SpeechToken("RATIO", (num_val, u1, "per", Fraction(1), u2)),
                                " ".join(items[i : m_idx + 1]),
                            )
                            i = m_idx + 1
                            continue

                _emit(SpeechToken("DOSE", (num_val, u1)), " ".join(items[i : j + 1]))
                i = j + 1
                continue

            _emit(SpeechToken("NUMBER", num_val), " ".join(items[i : j]))
            if j < n and items[j] in ("degree", "degrees"):
                _emit(SpeechToken("WORD", "degrees"), items[j])
                j += 1
                if j < n and items[j] in ("f", "fahrenheit"):
                    _emit(SpeechToken("WORD", "fahrenheit"), items[j])
                    j += 1
                elif j < n and items[j] in ("c", "celsius", "centigrade"):
                    _emit(SpeechToken("WORD", "celsius"), items[j])
                    j += 1
            i = j
            continue

        # 5. Orphaned clinical unit
        if tok in _CANON_UNIT_MAP and tok not in ("hr", "h", "hour", "hours", "day", "days", "min", "minute", "minutes", "l"):
            _emit(SpeechToken("UNIT", _CANON_UNIT_MAP[tok]), tok)
            i += 1
            continue

        # 6. Negation
        if tok in _NEGATION_WORDS:
            _emit(SpeechToken("NEGATION", "NOT"), tok)
            i += 1
            continue

        # 7. Drugs (exact KG/brand/warning-LASA/phonetic longest match + ASR split collapse)
        # Collect contiguous alpha-like items (skipping no commas) up to max_kg_words
        matched_drug: Optional[Tuple[str, Optional[str], int]] = None
        for span_len in range(min(max_kg_words, n - i), 0, -1):
            span_items = items[i : i + span_len]
            if any(it in (",", "/", ";") for it in span_items):
                continue
            phrase = " ".join(span_items)
            if phrase in surface_to_canon:
                canon = surface_to_canon[phrase]
                rel = brand_specs[phrase].release_form if phrase in brand_specs else None
                matched_drug = (canon, rel, span_len)
                break
            if phrase in phonetic_to_drug:
                matched_drug = (phonetic_to_drug[phrase], None, span_len)
                break
            if span_len >= 2:
                collapsed = "".join(span_items)
                if collapsed in collapsed_to_canon and all(len(it) <= 6 for it in span_items):
                    matched_drug = (collapsed_to_canon[collapsed], None, span_len)
                    break

        if matched_drug is not None:
            canon_drug, base_rel, consumed = matched_drug
            post_rel, rel_cons = _consume_release_mod(i + consumed)
            final_rel = post_rel or base_rel
            _emit(
                SpeechToken("DRUG", (canon_drug, final_rel)),
                " ".join(items[i : i + consumed]),
            )
            i += consumed + rel_cons
            continue

        # 8. Data-driven Allergen group aliases
        matched_allergen: Optional[Tuple[str, int]] = None
        for span_len in range(min(max_kg_words, n - i), 0, -1):
            span_items = items[i : i + span_len]
            if any(it in (",", "/", ";") for it in span_items):
                continue
            phrase = " ".join(span_items)
            if phrase in allergen_map:
                matched_allergen = (allergen_map[phrase], span_len)
                break
        if matched_allergen is not None:
            _emit(SpeechToken("ALLERGEN", matched_allergen[0]), " ".join(items[i : i + matched_allergen[1]]))
            i += matched_allergen[1]
            continue

        # 9. General Word
        if tok == "/":
            i += 1
            continue
        if tok == "dr":
            _emit(SpeechToken("WORD", "doctor"), raw_surfs[i])
            i += 1
            continue
        norm_w = _US_UK_WORD_MAP.get(tok, tok)
        _emit(SpeechToken("WORD", norm_w), raw_surfs[i])
        i += 1

    return tokens, surfaces


def canonicalize_speech_stream(text: str, kg: Optional[PharmacyKG] = None) -> List[SpeechToken]:
    """Tokenize raw/normalized/STT clinical speech into typed canonical SpeechTokens (C15, H6)."""
    tokens, _ = _canonicalize_speech_stream_with_surfaces(text, kg=kg)
    return tokens


def _is_trivial_noun_plural(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) < 3 or len(b) < 3:
        return False
    if a.endswith(("ed", "ing", "ly")) or b.endswith(("ed", "ing", "ly")):
        return False
    if a + "s" == b or b + "s" == a:
        return True
    if a.endswith("y") and a[:-1] + "ies" == b:
        return True
    if b.endswith("y") and b[:-1] + "ies" == a:
        return True
    return False


def _is_oov_drug_mention(seq: Sequence[SpeechToken], idx: int, kg: Optional[PharmacyKG]) -> bool:
    tok = seq[idx]
    if tok.kind != "WORD" or not isinstance(tok.value, str):
        return False
    w = tok.value
    if len(w) < 5 or not w.isalpha():
        return False
    if w in _GLUE_WORDS or w in _NEGATION_WORDS:
        return False
    resolved_kg = kg if kg is not None else _get_default_kg()
    if resolved_kg is not None:
        if w in resolved_kg.drugs or w in resolved_kg.brand_to_drug or w in resolved_kg.warning_only_lasa_terms:
            return False
    if any(w.endswith(stem) for stem in _OOV_USAN_STEMS):
        return True
    if idx + 1 < len(seq) and seq[idx + 1].kind in ("DOSE", "RATIO"):
        return True
    if idx - 1 >= 0 and seq[idx - 1].kind in ("DOSE", "RATIO"):
        return True
    return False


def _oov_acoustic_match(expected_word: str, candidate_word: str, kg: Optional[PharmacyKG]) -> bool:
    if not candidate_word or not candidate_word.isalpha():
        return False
    resolved_kg = kg if kg is not None else _get_default_kg()
    if resolved_kg is not None:
        if (
            candidate_word in resolved_kg.drugs
            or candidate_word in resolved_kg.brand_to_drug
            or candidate_word in resolved_kg.warning_only_lasa_terms
        ):
            return False
        status, _ = resolved_kg.resolve_term(candidate_word)
        if status == "ambiguous_lasa":
            return False
    poca = poca_similarity(expected_word, candidate_word)
    ratio = difflib.SequenceMatcher(None, expected_word, candidate_word).ratio()
    return poca >= 0.82 and ratio >= 0.80


def _drug_token_matches_word(
    canon_d: str,
    exp_rel: Optional[str],
    exp_surface: str,
    cand_word: str,
    kg: Optional[PharmacyKG],
) -> bool:
    """Verify STT acoustic drift on a drug token with strict LASA hard-reject & margin (C15)."""
    if exp_rel is not None or not cand_word or not cand_word.isalpha():
        return False
    cand_clean = re.sub(r"[^a-z]", "", cand_word.lower())
    if len(cand_clean) < 4:
        return False

    resolved_kg = kg if kg is not None else _get_default_kg()
    lasa_twins: Set[str] = set()
    if resolved_kg is not None:
        if (
            cand_clean in resolved_kg.drugs
            or cand_clean in resolved_kg.brand_to_drug
            or cand_clean in resolved_kg.warning_only_lasa_terms
        ):
            return False
        for ref in (canon_d, exp_surface):
            if ref:
                for edge in resolved_kg.get_lasa_neighbors(ref):
                    if edge.other:
                        lasa_twins.add(edge.other.lower())
        if not lasa_twins:
            status, _ = resolved_kg.resolve_term(cand_clean)
            if status == "ambiguous_lasa":
                return False

    refs: List[str] = []
    for raw_ref in (canon_d, exp_surface):
        ref_clean = re.sub(r"[^a-z]", "", (raw_ref or "").lower())
        if ref_clean and ref_clean not in refs:
            refs.append(ref_clean)
    if not refs:
        return False

    if lasa_twins:
        twin_cleans = [re.sub(r"[^a-z]", "", tw) for tw in lasa_twins if re.sub(r"[^a-z]", "", tw)]
        for ref in refs:
            t_score = difflib.SequenceMatcher(None, cand_clean, ref).ratio()
            if t_score >= 0.85:
                max_twin = max(
                    (difflib.SequenceMatcher(None, cand_clean, tc).ratio() for tc in twin_cleans),
                    default=0.0,
                )
                if t_score > max_twin + 0.05:
                    return True
        return False

    for ref in refs:
        if (
            poca_similarity(ref, cand_clean) >= 0.82
            and difflib.SequenceMatcher(None, ref, cand_clean).ratio() >= 0.80
        ):
            return True
    return False


def _match_drug_slice_to_rt(
    exp_slice: Sequence[SpeechToken],
    exp_surf_slice: Sequence[str],
    rt_slice: Sequence[SpeechToken],
    kg: Optional[PharmacyKG],
    *,
    preceded_by_drug: bool = False,
) -> bool:
    """Match 1+ expected DRUG tokens against acoustic STT drift or combo splits in rt_slice."""
    if not exp_slice or not rt_slice or not all(t.kind == "DRUG" for t in exp_slice):
        return False

    # 1. Single DRUG -> single WORD
    if len(exp_slice) == 1 and len(rt_slice) == 1 and rt_slice[0].kind == "WORD":
        canon_d, exp_rel = exp_slice[0].value
        return _drug_token_matches_word(canon_d, exp_rel, exp_surf_slice[0], str(rt_slice[0].value), kg)

    # Strip spoken "dash"/"hyphen" separators only when aligning multi-part combo drugs
    rt_no_dash = [t for t in rt_slice if not (t.kind == "WORD" and t.value in ("dash", "hyphen"))]
    has_dash = len(rt_no_dash) < len(rt_slice)

    # 2. Single hyphenated combo DRUG ("amoxicillin-clavulanate") -> component DRUG/WORD tokens
    if len(exp_slice) == 1:
        canon_d, exp_rel = exp_slice[0].value
        if "-" in canon_d and exp_rel is None:
            parts = [p for p in canon_d.split("-") if p]
            if len(rt_no_dash) == len(parts):
                all_ok = True
                for part, rt_tok in zip(parts, rt_no_dash):
                    if rt_tok.kind == "DRUG":
                        if rt_tok.value[0] != part or rt_tok.value[1] is not None:
                            all_ok = False
                            break
                    elif rt_tok.kind == "WORD":
                        if not _drug_token_matches_word(part, None, part, str(rt_tok.value), kg):
                            all_ok = False
                            break
                    else:
                        all_ok = False
                        break
                if all_ok:
                    return True

        # 2b. Second component after a matched DRUG ("losartan" + ["dash", "hydrochlorotheazide"])
        if preceded_by_drug and has_dash and len(rt_no_dash) == 1:
            rt_tok = rt_no_dash[0]
            if rt_tok.kind == "WORD":
                return _drug_token_matches_word(canon_d, exp_rel, exp_surf_slice[0], str(rt_tok.value), kg)

        # 2c. Single DRUG split into 2..4 WORD fragments ("a pix a ban")
        if 2 <= len(rt_slice) <= 4 and all(t.kind == "WORD" for t in rt_slice):
            joined = "".join(str(t.value) for t in rt_slice)
            return _drug_token_matches_word(canon_d, exp_rel, exp_surf_slice[0], joined, kg)
        return False

    # 3. Multiple adjacent DRUG tokens (e.g. ["losartan", "hydrochlorothiazide"] vs ["losartin", "dash", "hydrochlorotheazide"])
    if (
        len(exp_slice) >= 2
        and len(rt_no_dash) == 1
        and rt_no_dash[0].kind == "DRUG"
        and "-" in rt_no_dash[0].value[0]
        and rt_no_dash[0].value[1] is None
        and all(e.value[1] is None for e in exp_slice)
        and rt_no_dash[0].value[0].split("-") == [e.value[0] for e in exp_slice]
    ):
        return True
    if len(rt_no_dash) == len(exp_slice):
        for idx_k, (e_tok, r_tok) in enumerate(zip(exp_slice, rt_no_dash)):
            if e_tok == r_tok:
                continue
            if r_tok.kind == "WORD":
                canon_d, exp_rel = e_tok.value
                if not _drug_token_matches_word(canon_d, exp_rel, exp_surf_slice[idx_k], str(r_tok.value), kg):
                    return False
            else:
                return False
        return True
    return False


def _filter_glue_tokens(
    raw_seq: Sequence[SpeechToken], raw_surfs: Sequence[str]
) -> Tuple[List[SpeechToken], List[str]]:
    out_toks: List[SpeechToken] = []
    out_surfs: List[str] = []
    for idx, (t, s) in enumerate(zip(raw_seq, raw_surfs)):
        if t.kind == "WORD" and t.value in _GLUE_WORDS:
            if t.value == "am" and (
                (idx > 0 and raw_seq[idx - 1].kind == "NUMBER")
                or (
                    s in ("a m", "a.m.", "a.m", "AM")
                    and not (idx > 0 and raw_seq[idx - 1] == SpeechToken("WORD", "i"))
                )
            ):
                out_toks.append(t)
                out_surfs.append(s)
            continue
        out_toks.append(t)
        out_surfs.append(s)
    return out_toks, out_surfs


def verify_readback(
    expected_spoken: str,
    roundtrip_text: str,
    kg: Optional[PharmacyKG] = None,
    critical_tokens: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """Verify full clinical readback fidelity via single-stream ordered alignment + critical tokens (C15)."""
    exp_raw, exp_raw_surf = _canonicalize_speech_stream_with_surfaces(expected_spoken, kg=kg)
    rt_raw, rt_raw_surf = _canonicalize_speech_stream_with_surfaces(roundtrip_text, kg=kg)

    issues: List[str] = []
    if any(t.kind in ("INVALID_DATE", "INVALID_NUM") for t in rt_raw):
        issues.append("invalid_numeric_or_date")
    exp_orphaned_units = sum(1 for t in exp_raw if t.kind == "UNIT")
    rt_orphaned_units = sum(1 for t in rt_raw if t.kind == "UNIT")
    if rt_orphaned_units > exp_orphaned_units:
        issues.append("orphaned_unit")

    exp_seq, exp_surf = _filter_glue_tokens(exp_raw, exp_raw_surf)
    rt_seq, _ = _filter_glue_tokens(rt_raw, rt_raw_surf)

    matcher = difflib.SequenceMatcher(None, exp_seq, rt_seq, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            for t in exp_seq[i1:i2]:
                issues.append(f"missing:{t.kind}:{t.value}")
        elif tag == "insert":
            for t in rt_seq[j1:j2]:
                issues.append(f"inserted:{t.kind}:{t.value}")
        elif tag == "replace":
            exp_slice = exp_seq[i1:i2]
            exp_surf_slice = exp_surf[i1:i2]
            rt_slice = rt_seq[j1:j2]
            if all(t.kind == "DRUG" for t in exp_slice) and _match_drug_slice_to_rt(
                exp_slice,
                exp_surf_slice,
                rt_slice,
                kg,
                preceded_by_drug=(i1 > 0 and exp_seq[i1 - 1].kind == "DRUG"),
            ):
                continue
            if len(exp_slice) == 1 and len(rt_slice) == 1:
                t1, t2 = exp_slice[0], rt_slice[0]
                if t1.kind == "WORD" and t2.kind == "WORD":
                    if _is_trivial_noun_plural(t1.value, t2.value):
                        continue
                    if _is_oov_drug_mention(exp_seq, i1, kg) and _oov_acoustic_match(t1.value, t2.value, kg):
                        continue
                issues.append(f"mismatch:{t1.kind}:{t1.value}->{t2.kind}:{t2.value}")
            elif (
                len(exp_slice) == 1
                and 2 <= len(rt_slice) <= 4
                and exp_slice[0].kind == "WORD"
                and all(t.kind == "WORD" for t in rt_slice)
                and _is_oov_drug_mention(exp_seq, i1, kg)
            ):
                joined = "".join(str(t.value) for t in rt_slice)
                if _oov_acoustic_match(str(exp_slice[0].value), joined, kg):
                    continue
                issues.append(f"mismatch:WORD:{exp_slice[0].value}->{joined}")
            else:
                issues.append(f"span_mismatch:{len(exp_slice)}->{len(rt_slice)}")

    if critical_tokens:
        crit_ok, crit_missing = check_critical_tokens(roundtrip_text, critical_tokens, kg=kg)
        if not crit_ok:
            for m in crit_missing:
                marker = f"critical:{m}"
                if marker not in issues:
                    issues.append(marker)

    return len(issues) == 0, issues


def verify_caller_stt(
    caller_script: str,
    caller_stt: str,
    kg: Optional[PharmacyKG] = None,
    expected_keywords: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """Verify Layer 1 caller STT after applying Shriberg self-repair to both streams (H11, C15)."""
    from .nlu_extractor import clean_disfluencies

    cleaned_script = clean_disfluencies(caller_script)
    cleaned_stt = clean_disfluencies(caller_stt)
    # Strip conversational "yeah" filler when comparing caller utterances if both are non-empty
    ok, issues = verify_readback(
        cleaned_script,
        cleaned_stt,
        kg=kg,
        critical_tokens=expected_keywords,
    )
    if not ok and expected_keywords is None:
        # Tolerate filler "yeah" differences only when not clinically meaningful
        filtered = [iss for iss in issues if iss not in ("missing:WORD:yeah", "inserted:WORD:yeah")]
        if not filtered:
            return True, []
    return ok, issues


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


def _phrase_present(phrase: str, low: str, words_set: set) -> bool:
    if not phrase:
        return False
    if " " not in phrase and "-" not in phrase:
        return phrase in words_set
    return bool(re.search(rf"\b{re.escape(phrase)}\b", low))


def _single_drug_critical_present(
    canon_d: str,
    exp_rel: Optional[str],
    t_str: str,
    *,
    expected_canons: Set[str],
    rt_drugs: Sequence[Tuple[str, Optional[str]]],
    rt_drug_canons: Set[str],
    low: str,
    words_set: set,
    joined_candidates: List[str],
    candidate_pkeys: set,
    lexicon: dict,
    kg: Optional[PharmacyKG],
) -> bool:
    """Verify a single DRUG token in roundtrip text with strict LASA hard-reject & margin."""
    lasa_twins = (
        {e.other.lower() for e in kg.get_lasa_neighbors(t_str) if e.other}
        if kg is not None
        else set()
    )
    lasa_twin_canons = set()
    for tw in lasa_twins:
        c_tw = kg.canonicalize(tw) if kg is not None else None
        lasa_twin_canons.add(c_tw or tw)

    # Reject if an unexpected LASA twin appears while expected drug is missing OR paired as correction
    unexpected_twins = (lasa_twin_canons & rt_drug_canons) - expected_canons - {canon_d}
    if unexpected_twins:
        return False

    matching_drugs = [d for d in rt_drugs if d[0] == canon_d]
    if matching_drugs:
        if exp_rel is None:
            return any(d[1] is None for d in matching_drugs)
        return any(d[1] == exp_rel for d in matching_drugs)

    # If LASA drug not matched cleanly in rt_drugs, enforce LASA hard-reject + strict margin
    full_clean = re.sub(r"[^a-z]", "", t_str)
    full_phonetic = lexicon.get(canon_d) or lexicon.get(t_str)
    full_phonetic_clean = re.sub(r"[^a-z]", "", full_phonetic.lower()) if full_phonetic else ""
    if lasa_twins:
        if any(_phrase_present(tw, low, words_set) for tw in lasa_twins if tw not in expected_canons):
            return False
        twin_cleans = [re.sub(r"[^a-z]", "", tw) for tw in lasa_twins if re.sub(r"[^a-z]", "", tw)]
        for cand in joined_candidates:
            t_score = difflib.SequenceMatcher(None, cand, full_clean).ratio()
            if t_score >= 0.85:
                max_twin = max(
                    (difflib.SequenceMatcher(None, cand, tc).ratio() for tc in twin_cleans),
                    default=0.0,
                )
                if t_score > max_twin + 0.05:
                    return True
        return False

    # Non-LASA drug fuzzy/phonetic tolerance
    full_targets = [full_clean] if full_clean else []
    if full_phonetic_clean:
        full_targets.append(full_phonetic_clean)
    if full_targets and _matches_fuzzy_or_phonetic(full_targets, joined_candidates, candidate_pkeys):
        return True
    if "-" in t_str:
        hyphen_parts = [re.sub(r"[^a-z]", "", p) for p in re.split(r"-+", t_str) if re.sub(r"[^a-z]", "", p)]
        if hyphen_parts and all(
            _matches_fuzzy_or_phonetic([part], joined_candidates, candidate_pkeys)
            for part in hyphen_parts
        ):
            return True
    return False


def check_critical_tokens(
    roundtrip_text: str,
    critical_tokens: List[str],
    kg: Optional[PharmacyKG] = None,
) -> Tuple[bool, List[str]]:
    """Verify critical clinical tokens via canonicalize_speech_stream() typed tokens (C15, H6)."""
    if not critical_tokens:
        return True, []

    rt_stream = canonicalize_speech_stream(roundtrip_text, kg=kg)
    rt_dates = {t.value for t in rt_stream if t.kind == "DATE"}
    rt_phones = {t.value for t in rt_stream if t.kind == "PHONE"}
    rt_rx_ids = {t.value for t in rt_stream if t.kind == "RX_ID"}
    rt_rx_digits = {t.value[1] for t in rt_stream if t.kind == "RX_ID"}
    rt_ratios = {t.value for t in rt_stream if t.kind == "RATIO"}
    rt_doses = {t.value for t in rt_stream if t.kind == "DOSE"}
    rt_numbers = {t.value for t in rt_stream if t.kind == "NUMBER"}
    rt_drugs = [t.value for t in rt_stream if t.kind == "DRUG"]
    rt_drug_canons = {d[0] for d in rt_drugs}
    rt_allergens = {t.value for t in rt_stream if t.kind == "ALLERGEN"}

    low = (roundtrip_text or "").lower()
    words = re.findall(r"[a-z]+", low)
    words_set = set(words)
    joined_candidates = list(words)
    for n in (2, 3, 4, 5):
        for i in range(len(words) - n + 1):
            joined_candidates.append("".join(words[i : i + n]))
    candidate_pkeys = {_phonetic_key(w) for w in joined_candidates if len(w) >= 3}
    lexicon = _get_phonetic_lexicon(kg=kg)

    # Collect all expected canonical drug names so dual-twin lasa_disambiguate prompts are allowed
    expected_canons: Set[str] = set()
    for raw_tok in critical_tokens:
        for st in canonicalize_speech_stream(raw_tok, kg=kg):
            if st.kind == "DRUG":
                expected_canons.add(st.value[0])

    missing: List[str] = []
    for tok in critical_tokens:
        t = tok.lower().strip()
        if not t:
            continue

        tok_stream = canonicalize_speech_stream(tok, kg=kg)
        if not tok_stream or any(st.kind in ("INVALID_DATE", "INVALID_NUM") for st in tok_stream):
            missing.append(tok)
            continue

        # Single typed token dispatch (Dates -> Phones -> Rx-IDs -> Ratios -> Doses -> Numbers)
        if len(tok_stream) == 1:
            st = tok_stream[0]
            if st.kind == "DATE":
                if st.value not in rt_dates:
                    missing.append(tok)
                continue
            if st.kind == "PHONE":
                if st.value not in rt_phones:
                    missing.append(tok)
                continue
            if st.kind == "RX_ID":
                if st.value not in rt_rx_ids:
                    missing.append(tok)
                continue
            if st.kind == "RATIO":
                if st.value not in rt_ratios:
                    missing.append(tok)
                continue
            if st.kind == "DOSE":
                if st.value not in rt_doses:
                    missing.append(tok)
                continue
            if st.kind == "NUMBER":
                # Allow 4+ digit bare IDs to match RX_ID digits (e.g. "4092" on "R, X-4, 092")
                if st.value in rt_numbers:
                    continue
                if st.value.denominator == 1 and len(str(st.value.numerator)) >= 4:
                    if str(st.value.numerator) in rt_rx_digits:
                        continue
                missing.append(tok)
                continue
            if st.kind == "ALLERGEN":
                if st.value not in rt_allergens and st.value not in words_set:
                    missing.append(tok)
                continue
            if st.kind == "DRUG":
                canon_d, exp_rel = st.value
                if not _single_drug_critical_present(
                    canon_d,
                    exp_rel,
                    t,
                    expected_canons=expected_canons,
                    rt_drugs=rt_drugs,
                    rt_drug_canons=rt_drug_canons,
                    low=low,
                    words_set=words_set,
                    joined_candidates=joined_candidates,
                    candidate_pkeys=candidate_pkeys,
                    lexicon=lexicon,
                    kg=kg,
                ):
                    missing.append(tok)
                continue

        # Multi-token DRUG combination (e.g. "losartan-hydrochlorothiazide" -> [DRUG("losartan"), DRUG("hydrochlorothiazide")])
        if len(tok_stream) >= 2 and all(st.kind == "DRUG" for st in tok_stream):
            if all(
                _single_drug_critical_present(
                    st.value[0],
                    st.value[1],
                    st.value[0],
                    expected_canons=expected_canons,
                    rt_drugs=rt_drugs,
                    rt_drug_canons=rt_drug_canons,
                    low=low,
                    words_set=words_set,
                    joined_candidates=joined_candidates,
                    candidate_pkeys=candidate_pkeys,
                    lexicon=lexicon,
                    kg=kg,
                )
                for st in tok_stream
            ):
                continue

        # Contiguous temperature phrase (e.g. "77°F" -> [NUMBER(77), WORD("degrees"), WORD("fahrenheit")])
        if (
            len(tok_stream) == 3
            and tok_stream[0].kind == "NUMBER"
            and tok_stream[1] == SpeechToken("WORD", "degrees")
            and tok_stream[2].kind == "WORD"
            and tok_stream[2].value in ("fahrenheit", "celsius")
        ):
            if any(
                rt_stream[idx_r : idx_r + 3] == tok_stream
                for idx_r in range(max(0, len(rt_stream) - 2))
            ):
                continue
            missing.append(tok)
            continue

        # Multi-token critical token (e.g. "no known drug allergies", "double dose", "875 mg/125 mg" already RATIO)
        if all(st in rt_stream for st in tok_stream):
            continue
        # Fallback for multi-word non-numeric phrase ("no known drug allergies")
        space_parts = re.findall(r"[a-z]+", t)
        if " " in t and len(space_parts) >= 2 and not any(st.kind in ("DATE", "PHONE", "RX_ID", "RATIO", "DOSE", "NUMBER") for st in tok_stream):
            sig_words = [w for w in space_parts if len(w) >= 2] or space_parts
            if all(
                any(w == sw or difflib.SequenceMatcher(None, w, sw).ratio() >= 0.80 for w in words)
                for sw in sig_words
            ):
                continue

        # Single non-KG word fallback (e.g. OOV drug or keyword)
        if len(tok_stream) == 1 and tok_stream[0].kind == "WORD":
            full_clean = re.sub(r"[^a-z]", "", t)
            if full_clean and _matches_fuzzy_or_phonetic([full_clean], joined_candidates, candidate_pkeys):
                continue

        missing.append(tok)

    return len(missing) == 0, missing


# ---------------------------------------------------------------------------
# Safe Sync Adapter & Atomic File Helpers (M6, H7)
# ---------------------------------------------------------------------------

def _run_async_sync(coro_factory: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """Safely run an async coroutine factory from sync code without re-awaiting consumed coroutines (M6)."""
    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False
    if running:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(coro_factory())).result()
    return asyncio.run(coro_factory())


def _atomic_write_bytes(dest_path: Path, data: bytes) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=".tmp_",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(data)
            tf.flush()
        os.replace(tmp_path, dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_text(dest_path: Path, text: str) -> None:
    _atomic_write_bytes(dest_path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# GradiumBridge (VoiceTransport, C5, C15, H5, H7, H8, M6, L3)
# ---------------------------------------------------------------------------

class GradiumBridge:
    def __init__(
        self,
        api_key: Optional[str] = None,
        language: str = "en",
        cache_dir: Optional[Path] = None,
        enable_disk_cache: bool = False,
        allow_audio_export: bool = False,
        data_boundary: str = "public_cloud",
        kg: Optional[PharmacyKG] = None,
        budget: Optional[Any] = None,
        io_timeout: float = 25.0,
        pronunciation_id: Optional[str] = None,
    ):
        if not math.isfinite(io_timeout) or io_timeout <= 0:
            raise ValueError("io_timeout must be finite and positive")
        self.io_timeout = io_timeout
        self._http_slots = threading.BoundedSemaphore(2)
        if type(enable_disk_cache) is not bool:
            raise TypeError("enable_disk_cache must be a bool")
        if type(allow_audio_export) is not bool:
            raise TypeError("allow_audio_export must be a bool")
        if data_boundary not in VALID_DATA_BOUNDARIES:
            raise ValueError(f"Unsupported data_boundary: {data_boundary!r}")

        self.api_key = api_key if isinstance(api_key, str) else ""
        self.language = language
        self.data_boundary = data_boundary
        self.enable_disk_cache = enable_disk_cache
        self.allow_audio_export = allow_audio_export
        self.budget = budget
        self.pronunciation_id: Optional[str] = (
            pronunciation_id.strip() if isinstance(pronunciation_id, str) and pronunciation_id.strip() else None
        )

        self._voice_lock = threading.Lock()
        self._voice_catalog: Optional[Tuple[dict, ...]] = None
        self._voice_cache: Dict[str, dict] = {}
        self.last_session_id: Optional[str] = None
        self.last_stt_session_id: Optional[str] = None
        self.session_log: List[Dict[str, Any]] = []
        self.last_tts_cache_hit: bool = False
        self.last_stt_cache_hit: bool = False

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

        # Bounded sync audit pool (M6)
        self._verify_lock = threading.Lock()
        self._audit_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="rxvoice-l4-audit"
        )
        self._audit_semaphore = threading.BoundedSemaphore(8)
        self._pending_futures: Set[concurrent.futures.Future] = set()
        self.audit_failures_count: int = 0
        self.audit_dropped_count: int = 0
        self.audit_callback_errors: int = 0

    @classmethod
    def from_env(cls, **kwargs: Any) -> GradiumBridge:
        """Explicit opt-in helper reading GRADIUM_API_KEY from environment for demos/notebooks (C5)."""
        api_key = kwargs.pop("api_key", None) or os.environ.get("GRADIUM_API_KEY", "")
        return cls(api_key=api_key, **kwargs)

    def _reserve_budget(
        self,
        *,
        tts_calls: int = 0,
        stt_calls: int = 0,
        catalog_calls: int = 0,
        tts_chars: int = 0,
        stt_audio_sec: float = 0.0,
    ) -> None:
        if self.budget is not None:
            self.budget.reserve(
                tts_calls=tts_calls,
                stt_calls=stt_calls,
                catalog_calls=catalog_calls,
                tts_chars=tts_chars,
                stt_audio_sec=stt_audio_sec,
            )

    def flush_verify_threads(self, timeout: Optional[float] = None) -> None:
        """Wait on active async_audit futures without clearing unfinished futures (M6)."""
        with self._verify_lock:
            pending = list(self._pending_futures)
        if pending:
            concurrent.futures.wait(pending, timeout=timeout)

    def close(self, wait: bool = True, cancel_futures: bool = False) -> None:
        """Shut down the bounded async_audit executor cleanly (M6)."""
        self._audit_executor.shutdown(wait=wait, cancel_futures=cancel_futures)

    def _headers(self) -> dict:
        if not self.api_key:
            raise RuntimeError("Gradium api_key is required (use GradiumBridge.from_env() for env opt-in).")
        return {"x-api-key": self.api_key}

    def _http(self, request, *args, **kwargs):
        """Bound caller wait even during DNS or slow trickle. Late results stay private."""
        if not self._http_slots.acquire(blocking=False):
            raise TimeoutError("Voice requests still in flight")
        future = concurrent.futures.Future()

        def send():
            try:
                future.set_result(request(*args, **kwargs))
            except Exception as exc:
                future.set_exception(exc)
            finally:
                self._http_slots.release()

        try:
            threading.Thread(target=send, daemon=True).start()
        except Exception:
            self._http_slots.release()
            raise
        return future.result(timeout=self.io_timeout)

    def pick_voice(self, language: Optional[str] = None, index: int = 0) -> dict:
        lang = language or self.language
        cache_key = f"{lang}:{index}"
        with self._voice_lock:
            if cache_key in self._voice_cache:
                return self._voice_cache[cache_key]
            catalog = self._voice_catalog

        if catalog is None:
            self._reserve_budget(catalog_calls=1)
            resp = self._http(requests.get,
                f"{API_BASE}/voices/",
                headers=self._headers(),
                params={"include_catalog": "true"},
                timeout=self.io_timeout,
            )
            resp.raise_for_status()
            fetched = tuple(resp.json())
            with self._voice_lock:
                if self._voice_catalog is None:
                    self._voice_catalog = fetched
                catalog = self._voice_catalog

        matches = [v for v in catalog if v.get("language") == lang]
        if not matches:
            raise RuntimeError(f"No Gradium voices found for language={lang}")
        chosen = matches[min(index, len(matches) - 1)]
        with self._voice_lock:
            self._voice_cache[cache_key] = chosen
        return chosen

    @staticmethod
    def _extract_session_header(headers: Optional[Mapping[str, Any]]) -> Optional[str]:
        if not headers:
            return None
        for key in ("X-Gradium-Session-Id", "x-gradium-session-id"):
            val = headers.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == "x-gradium-session-id" and isinstance(v, str) and v.strip():
                return v.strip()
        return None

    def _record_session_event(
        self,
        op: str,
        session_id: Optional[str],
        *,
        voice_id: Optional[str] = None,
        pronunciation_id: Optional[str] = None,
        latency_ms: float = 0.0,
        ttfa_ms: float = 0.0,
    ) -> None:
        if session_id:
            self.last_session_id = session_id
            if op == "stt":
                self.last_stt_session_id = session_id
        self.session_log.append(
            {
                "op": op,
                "session_id": session_id,
                "voice_id": voice_id,
                "pronunciation_id": pronunciation_id,
                "latency_ms": round(float(latency_ms), 2),
                "ttfa_ms": round(float(ttfa_ms), 2),
                "ts": datetime.utcnow().isoformat() + "Z",
            }
        )
        if len(self.session_log) > 200:
            self.session_log = self.session_log[-200:]

    @staticmethod
    def format_finding(
        *,
        sent: str,
        expected: str,
        observed: str,
        session_id: Optional[str] = None,
        category: str = "pronunciation",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Format a structured finding record with X-Gradium-Session-Id for submission."""
        return {
            "category": category,
            "sent": sent,
            "session_id": session_id or "",
            "expected": expected,
            "observed": observed,
            "notes": notes,
        }

    def build_clinical_pronunciation_rules(
        self,
        drugs: Optional[Sequence[str]] = None,
        *,
        include_lasa_only: bool = False,
    ) -> List[Dict[str, str]]:
        """Build Gradium pronunciation dictionary rules from PharmacyKG phonetics (0 API credits)."""
        rules: List[Dict[str, str]] = []
        seen: Set[str] = set()
        target_set: Optional[Set[str]] = (
            {str(d).strip().lower() for d in drugs if str(d).strip()} if drugs is not None else None
        )
        lexicon = self.kg.get_phonetic_lexicon() if self.kg is not None else self.normalizer.phonetic_lexicon
        for drug_key, phonetic in sorted(lexicon.items()):
            key_low = drug_key.lower()
            if target_set is not None and key_low not in target_set:
                continue
            if include_lasa_only and self.kg is not None and not self.kg.get_lasa_neighbors(drug_key):
                continue
            if phonetic and phonetic.strip() and key_low not in seen:
                seen.add(key_low)
                rules.append({"original": drug_key, "rewrite": phonetic.strip()})
        return rules

    def create_pronunciation_dictionary(
        self,
        name: str,
        rules: Sequence[Mapping[str, str]],
        *,
        language: Optional[str] = None,
        set_default: bool = False,
    ) -> dict:
        """Create a Gradium Pronunciation Dictionary via REST and optionally set as default."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Pronunciation dictionary name must be non-empty")
        clean_rules: List[Dict[str, str]] = []
        for rule in rules:
            orig = str(rule.get("original", "")).strip()
            rw = str(rule.get("rewrite") or rule.get("replacement") or "").strip()
            if not orig or not rw:
                raise ValueError("Each pronunciation rule must include non-empty 'original' and 'rewrite'")
            clean_rules.append({"original": orig, "rewrite": rw})
        if not clean_rules:
            raise ValueError("At least one pronunciation rule is required")

        self._reserve_budget(catalog_calls=1)
        t0 = time.perf_counter()
        resp = self._http(
            requests.post,
            f"{API_BASE}/pronunciations/",
            headers=self._headers(),
            json={
                "name": clean_name,
                "language": (language or self.language).strip(),
                "rules": clean_rules,
            },
            timeout=self.io_timeout,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        session_id = self._extract_session_header(getattr(resp, "headers", None))
        data = resp.json()
        pid = data.get("pronunciation_id") or data.get("uid") or data.get("id")
        if set_default and isinstance(pid, str) and pid.strip():
            self.pronunciation_id = pid.strip()
        self._record_session_event(
            "pronunciation_create",
            session_id,
            pronunciation_id=pid if isinstance(pid, str) else None,
            latency_ms=elapsed_ms,
        )
        return data

    def list_pronunciation_dictionaries(self) -> List[dict]:
        """List available Gradium Pronunciation Dictionaries via REST."""
        self._reserve_budget(catalog_calls=1)
        t0 = time.perf_counter()
        resp = self._http(
            requests.get,
            f"{API_BASE}/pronunciations/",
            headers=self._headers(),
            timeout=self.io_timeout,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        session_id = self._extract_session_header(getattr(resp, "headers", None))
        self._record_session_event("pronunciation_list", session_id, latency_ms=elapsed_ms)
        body = resp.json()
        return list(body) if isinstance(body, list) else list(body.get("items", []))

    def design_voice_candidates(
        self,
        prompt: str,
        *,
        language: Optional[str] = None,
        n_samples: int = 3,
        wait: bool = True,
        timeout: float = 120.0,
    ) -> dict:
        """Generate draft voice embeddings via Gradium Voice Design (GradiumClient.voice_generate)."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Voice design prompt must be non-empty")
        if not (1 <= int(n_samples) <= 5):
            raise ValueError("n_samples must be between 1 and 5")
        if not self.api_key:
            raise RuntimeError("Gradium api_key is required (use GradiumBridge.from_env() for env opt-in).")

        self._reserve_budget(catalog_calls=1)
        lang = language or self.language

        async def _run() -> dict:
            import gradium

            client = gradium.client.GradiumClient(api_key=self.api_key)
            return await client.voice_generate(
                clean_prompt,
                language=lang,
                n_samples=int(n_samples),
                wait=wait,
                timeout=timeout,
            )

        t0 = time.perf_counter()
        result = _run_async_sync(_run)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sid = result.get("session_id") or result.get("request_id") if isinstance(result, dict) else None
        self._record_session_event("voice_design_generate", sid, latency_ms=elapsed_ms)
        return result

    def preview_voice_embedding(self, embedding_id: str, text: str) -> bytes:
        """Preview a draft voice embedding (vox_emb_...) as WAV bytes."""
        emb = (embedding_id or "").strip()
        clean_text = (text or "").strip()
        if not emb:
            raise ValueError("embedding_id must be non-empty")
        if not clean_text:
            raise ValueError("Preview text must be non-empty")
        if not self.api_key:
            raise RuntimeError("Gradium api_key is required (use GradiumBridge.from_env() for env opt-in).")

        self._reserve_budget(tts_calls=1, tts_chars=len(clean_text))

        async def _run() -> Tuple[bytes, Optional[str]]:
            import gradium

            client = gradium.client.GradiumClient(api_key=self.api_key)
            preview = await client.voice_tts(emb, clean_text)
            raw = getattr(preview, "raw_data", preview)
            raw_sid = getattr(preview, "session_id", None)
            raw_rid = getattr(preview, "request_id", None)
            sid = (
                raw_sid.strip()
                if isinstance(raw_sid, str) and raw_sid.strip()
                else (raw_rid.strip() if isinstance(raw_rid, str) and raw_rid.strip() else None)
            )
            return bytes(raw), sid

        t0 = time.perf_counter()
        raw_bytes, sid = _run_async_sync(_run)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._record_session_event("voice_design_preview", sid, voice_id=emb, latency_ms=elapsed_ms)
        return _patch_wav_header(raw_bytes) if raw_bytes[:4] == b"RIFF" else raw_bytes

    def create_voice_from_embedding(
        self,
        embedding_id: str,
        name: str,
        *,
        description: Optional[str] = None,
    ) -> dict:
        """Promote a draft voice embedding to a permanent Gradium voice UID."""
        emb = (embedding_id or "").strip()
        clean_name = (name or "").strip()
        if not emb or not clean_name:
            raise ValueError("embedding_id and name must be non-empty")
        if not self.api_key:
            raise RuntimeError("Gradium api_key is required (use GradiumBridge.from_env() for env opt-in).")

        self._reserve_budget(catalog_calls=1)

        async def _run() -> dict:
            import gradium

            client = gradium.client.GradiumClient(api_key=self.api_key)
            return await client.voice_from_embedding(emb, name=clean_name, description=description)

        t0 = time.perf_counter()
        voice_meta = _run_async_sync(_run)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._voice_lock:
            self._voice_catalog = None
            self._voice_cache.clear()
        uid = voice_meta.get("uid") if isinstance(voice_meta, dict) else None
        sid = voice_meta.get("session_id") or voice_meta.get("request_id") if isinstance(voice_meta, dict) else None
        self._record_session_event("voice_design_promote", sid, voice_id=uid, latency_ms=elapsed_ms)
        return voice_meta

    def _tts_cache_key(
        self,
        mode: str,
        vid: str,
        padding_bonus: float,
        text: str,
        pronunciation_id: Optional[str] = None,
    ) -> str:
        if pronunciation_id:
            raw = (
                f"{mode}|{DEFAULT_MODEL_NAME}|{self.language}|{vid}|{pronunciation_id}|"
                f"{padding_bonus}|{DEFAULT_OUTPUT_FORMAT}|{text}"
            )
        else:
            raw = f"{mode}|{DEFAULT_MODEL_NAME}|{self.language}|{vid}|{padding_bonus}|{DEFAULT_OUTPUT_FORMAT}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _stt_cache_key(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str],
        keywords: Optional[List[str]],
        keyword_boost: float,
    ) -> str:
        sig = (
            f"|{DEFAULT_MODEL_NAME}|{self.language}|{keyword_boost_id or ''}|"
            f"{keyword_boost}|{','.join((keywords or [])[:500])}"
        )
        return hashlib.sha256(wav_bytes + sig.encode("utf-8")).hexdigest()[:32]

    def tts_wav(
        self,
        text: str,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
        pronunciation_id: Optional[str] = None,
    ) -> Tuple[bytes, float]:
        vid = voice_id or self.pick_voice()["uid"]
        eff_pid = pronunciation_id if pronunciation_id is not None else self.pronunciation_id
        cache_path: Optional[Path] = None
        if self.enable_disk_cache:
            cache_key = self._tts_cache_key("tts", vid, padding_bonus, text, pronunciation_id=eff_pid)
            cache_path = self.cache_dir / f"tts_{cache_key}.wav"
            if cache_path.exists():
                self.last_tts_cache_hit = True
                return _patch_wav_header(cache_path.read_bytes()), 0.0

        self.last_tts_cache_hit = False
        self._reserve_budget(tts_calls=1, tts_chars=len(text))

        payload: Dict[str, Any] = {
            "voice_id": vid,
            "text": text,
            "output_format": DEFAULT_OUTPUT_FORMAT,
            "only_audio": True,
        }
        if eff_pid:
            payload["pronunciation_id"] = eff_pid
        if padding_bonus:
            payload["json_config"] = {"padding_bonus": padding_bonus}

        t0 = time.perf_counter()
        resp = self._http(requests.post,
            f"{API_BASE}/post/speech/tts",
            headers=self._headers(),
            json=payload,
            timeout=self.io_timeout,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        session_id = self._extract_session_header(getattr(resp, "headers", None))
        self.last_session_id = session_id
        self._record_session_event(
            "tts_rest",
            session_id,
            voice_id=vid,
            pronunciation_id=eff_pid,
            latency_ms=elapsed_ms,
        )
        wav_bytes = _patch_wav_header(resp.content)
        if cache_path is not None:
            _atomic_write_bytes(cache_path, wav_bytes)
        return wav_bytes, elapsed_ms

    async def _stt_async(self, wav_bytes: bytes, **options) -> str:
        async with asyncio.timeout(self.io_timeout):
            return await self._recognize(wav_bytes, **options)

    async def _recognize(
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

        chunk_size = 3840
        transcript_parts: List[str] = []

        json_cfg: dict = {"language": self.language}
        if keywords:
            json_cfg["delay_in_frames"] = 16
            json_cfg["keywords"] = {
                "words": keywords[:500],
                "boost": keyword_boost,
            }

        stt_kwargs: dict = {
            "model_name": DEFAULT_MODEL_NAME,
            "input_format": input_fmt,
            "json_config": json_cfg,
        }
        if keyword_boost_id:
            stt_kwargs["keyword_boost_id"] = keyword_boost_id

        stt_session_id: Optional[str] = None
        t_stt = time.perf_counter()
        async with client.stt_realtime(**stt_kwargs) as stt:
            raw_sid = getattr(stt, "request_id", None) or getattr(stt, "session_id", None)
            if isinstance(raw_sid, str) and raw_sid.strip():
                stt_session_id = raw_sid.strip()

            async def sender():
                for i in range(0, len(pcm_data), chunk_size):
                    await stt.send_audio(pcm_data[i : i + chunk_size])
                    await asyncio.sleep(0.01)
                await stt.send_eos()

            async def receiver():
                nonlocal stt_session_id
                async for msg in stt:
                    msg_type = msg.get("type")
                    if msg_type == "ready" and not stt_session_id:
                        rid = msg.get("request_id") or msg.get("session_id")
                        if isinstance(rid, str) and rid.strip():
                            stt_session_id = rid.strip()
                    elif msg_type == "text":
                        txt = msg.get("text", "").strip()
                        if txt:
                            transcript_parts.append(txt)
                    elif msg_type == "end_of_stream":
                        return

            await asyncio.gather(sender(), receiver())

        if stt_session_id:
            self._record_session_event(
                "stt",
                stt_session_id,
                latency_ms=(time.perf_counter() - t_stt) * 1000.0,
            )
        return " ".join(transcript_parts).strip()

    async def stt_wav_async(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
    ) -> Tuple[str, float]:
        """Native async STT entrypoint (M6)."""
        cache_path: Optional[Path] = None
        if self.enable_disk_cache:
            cache_key = self._stt_cache_key(wav_bytes, keyword_boost_id, keywords, keyword_boost)
            cache_path = self.cache_dir / f"stt_{cache_key}.txt"
            if cache_path.exists():
                self.last_stt_cache_hit = True
                return cache_path.read_text(encoding="utf-8"), 0.0

        self.last_stt_cache_hit = False
        self._reserve_budget(stt_calls=1, stt_audio_sec=wav_duration_seconds(wav_bytes))

        t0 = time.perf_counter()
        text = await self._stt_async(
            wav_bytes,
            keyword_boost_id=keyword_boost_id,
            keywords=keywords,
            keyword_boost=keyword_boost,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cache_path is not None:
            _atomic_write_text(cache_path, text)
        return text, elapsed_ms

    def stt_wav(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
    ) -> Tuple[str, float]:
        cache_path: Optional[Path] = None
        if self.enable_disk_cache:
            cache_key = self._stt_cache_key(wav_bytes, keyword_boost_id, keywords, keyword_boost)
            cache_path = self.cache_dir / f"stt_{cache_key}.txt"
            if cache_path.exists():
                self.last_stt_cache_hit = True
                return cache_path.read_text(encoding="utf-8"), 0.0

        self.last_stt_cache_hit = False
        self._reserve_budget(stt_calls=1, stt_audio_sec=wav_duration_seconds(wav_bytes))

        t0 = time.perf_counter()
        text = _run_async_sync(
            lambda: self._stt_async(
                wav_bytes,
                keyword_boost_id=keyword_boost_id,
                keywords=keywords,
                keyword_boost=keyword_boost,
            )
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cache_path is not None:
            _atomic_write_text(cache_path, text)
        return text, elapsed_ms

    async def iter_tts_stream_async(
        self,
        text: str,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
        playback_gate: Optional[PlaybackGate] = None,
        generation: Optional[int] = None,
        call_id: Optional[str] = None,
        incarnation_id: Optional[str] = None,
        pronunciation_id: Optional[str] = None,
    ) -> AsyncIterator[bytes]:
        """True incremental live TTS chunk generator with PlaybackGate preemption (H8, M6)."""
        import gradium

        gate_cid = call_id or (playback_gate.call_id if playback_gate is not None else "")
        gate_inc = incarnation_id or (playback_gate.incarnation_id if playback_gate is not None else "")
        gate_gen = (
            generation
            if generation is not None
            else (playback_gate.generation if playback_gate is not None else 0)
        )

        def current():
            return playback_gate is None or playback_gate.accept_frame(gate_cid, gate_inc, gate_gen)

        async def receive(operation):
            # Wait for network progress without tying cancellation to the next frame.
            async with asyncio.timeout(self.io_timeout):
                if playback_gate is None:
                    return await operation
                pending = asyncio.ensure_future(operation)
                try:
                    while not pending.done():
                        if not current():
                            return None
                        await asyncio.wait((pending,), timeout=.03)
                    return pending.result()
                finally:
                    if not pending.done():
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)

        if not current():
            return
        if not voice_id:
            voice = await receive(asyncio.to_thread(self.pick_voice))
            if not current() or voice is None:
                return
            voice_id = voice["uid"]
        self._reserve_budget(tts_calls=1, tts_chars=len(text))
        vid = voice_id
        eff_pid = pronunciation_id if pronunciation_id is not None else self.pronunciation_id
        client = gradium.client.GradiumClient(api_key=self.api_key)
        setup: gradium.TTSSetup = {
            "model_name": DEFAULT_MODEL_NAME,
            "voice_id": vid,
            "output_format": DEFAULT_OUTPUT_FORMAT,
        }
        if eff_pid:
            setup["pronunciation_id"] = eff_pid
        if padding_bonus:
            setup["json_config"] = {"padding_bonus": padding_bonus}

        t_stream = time.perf_counter()
        stream = await receive(client.tts_stream(setup, text))
        if stream is None:
            return
        stream_sid = getattr(stream, "request_id", None) or getattr(stream, "session_id", None)
        if not isinstance(stream_sid, str) or not stream_sid.strip():
            stream_sid = None
        else:
            stream_sid = stream_sid.strip()
            self.last_session_id = stream_sid
        chunks = aiter(stream.iter_bytes())
        try:
            while current():
                chunk = await receive(anext(chunks, None))
                if chunk is None or not current():
                    break
                yield chunk
        finally:
            if stream_sid:
                self._record_session_event(
                    "tts_stream",
                    stream_sid,
                    voice_id=vid,
                    pronunciation_id=eff_pid,
                    latency_ms=(time.perf_counter() - t_stream) * 1000.0,
                )
            # Gradium 0.6.5 exposes iter_bytes but holds its WebSocket generator
            # on _stream. Close both on a break between frames.
            transport = stream if callable(getattr(stream, "aclose", None)) else getattr(stream, "_stream", None)
            for resource in (chunks, transport):
                close = getattr(resource, "aclose", None)
                if callable(close):
                    async with asyncio.timeout(self.io_timeout):
                        await close()
        # Only the playback consumer can acknowledge a verified, drained response.
        # Exhausting a network iterator does not establish that it was heard.

    async def _tts_stream_async(
        self,
        text: str,
        voice_id: str,
        padding_bonus: float = 0.0,
        playback_gate: Optional[PlaybackGate] = None,
        generation: Optional[int] = None,
        pronunciation_id: Optional[str] = None,
    ) -> Tuple[bytes, float, float]:
        t0 = time.perf_counter()
        ttfa_ms: Optional[float] = None
        if playback_gate is not None and generation is None:
            generation = playback_gate.generation
        data = bytearray()
        stream_kwargs: Dict[str, Any] = dict(
            voice_id=voice_id,
            padding_bonus=padding_bonus,
            playback_gate=playback_gate,
            generation=generation,
        )
        if pronunciation_id is not None:
            stream_kwargs["pronunciation_id"] = pronunciation_id
        async for chunk in self.iter_tts_stream_async(text, **stream_kwargs):
            data.extend(chunk)
            if ttfa_ms is None and len(data) >= 44:
                # A header or half a sample cannot be played. wave handles padded
                # metadata chunks and interleaved channels across packet boundaries.
                try:
                    with wave.open(io.BytesIO(data), "rb") as wav:
                        if len(wav.readframes(1)) == wav.getnchannels() * wav.getsampwidth():
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                except (EOFError, wave.Error):
                    pass
        if playback_gate is not None and not playback_gate.accept_frame(
            playback_gate.call_id, playback_gate.incarnation_id, generation
        ):
            raise InterruptedError("Playback interrupted before synthesis completed")
        if ttfa_ms is None:
            raise ValueError("Voice stream ended without a complete WAV frame")
        total_ms = (time.perf_counter() - t0) * 1000.0
        return _patch_wav_header(bytes(data)), ttfa_ms, total_ms

    async def tts_stream_wav_async(
        self,
        text: str,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
        playback_gate: Optional[PlaybackGate] = None,
        generation: Optional[int] = None,
        pronunciation_id: Optional[str] = None,
    ) -> Tuple[bytes, float, float]:
        """Native async streaming TTS entrypoint (M6)."""
        if playback_gate is not None and generation is None:
            generation = playback_gate.generation
        vid = voice_id or (await asyncio.to_thread(self.pick_voice))["uid"]
        eff_pid = pronunciation_id if pronunciation_id is not None else self.pronunciation_id
        cache_path: Optional[Path] = None
        if self.enable_disk_cache and playback_gate is None:
            cache_key = self._tts_cache_key("stream", vid, padding_bonus, text, pronunciation_id=eff_pid)
            cache_path = self.cache_dir / f"tts_stream_{cache_key}.wav"
            if cache_path.exists():
                self.last_tts_cache_hit = True
                return _patch_wav_header(cache_path.read_bytes()), 0.0, 0.0

        self.last_tts_cache_hit = False
        wav_bytes, ttfa_ms, total_ms = await self._tts_stream_async(
            text,
            vid,
            padding_bonus=padding_bonus,
            playback_gate=playback_gate,
            generation=generation,
            pronunciation_id=eff_pid,
        )
        if cache_path is not None:
            _atomic_write_bytes(cache_path, wav_bytes)
        return wav_bytes, ttfa_ms, total_ms

    def tts_stream_wav(
        self,
        text: str,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
        playback_gate: Optional[PlaybackGate] = None,
        generation: Optional[int] = None,
        pronunciation_id: Optional[str] = None,
    ) -> Tuple[bytes, float, float]:
        """Stream TTS via WebSocket and return (wav_bytes, ttfa_ms, total_ms)."""
        if playback_gate is not None and generation is None:
            generation = playback_gate.generation
        vid = voice_id or self.pick_voice()["uid"]
        eff_pid = pronunciation_id if pronunciation_id is not None else self.pronunciation_id
        cache_path: Optional[Path] = None
        if self.enable_disk_cache and playback_gate is None:
            cache_key = self._tts_cache_key("stream", vid, padding_bonus, text, pronunciation_id=eff_pid)
            cache_path = self.cache_dir / f"tts_stream_{cache_key}.wav"
            if cache_path.exists():
                self.last_tts_cache_hit = True
                return _patch_wav_header(cache_path.read_bytes()), 0.0, 0.0

        self.last_tts_cache_hit = False
        wav_bytes, ttfa_ms, total_ms = _run_async_sync(
            lambda: self._tts_stream_async(
                text,
                vid,
                padding_bonus=padding_bonus,
                playback_gate=playback_gate,
                generation=generation,
                pronunciation_id=eff_pid,
            )
        )
        if cache_path is not None:
            _atomic_write_bytes(cache_path, wav_bytes)
        return wav_bytes, ttfa_ms, total_ms

    # VoiceTransport port methods (C5)
    def transcribe(
        self,
        wav_bytes: bytes,
        *,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
        keyword_boost_id: Optional[str] = None,
    ) -> Tuple[str, float]:
        return self.stt_wav(
            wav_bytes,
            keyword_boost_id=keyword_boost_id,
            keywords=keywords,
            keyword_boost=keyword_boost,
        )

    def synthesize(
        self,
        text: str,
        *,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
        use_streaming: bool = False,
        pronunciation_id: Optional[str] = None,
    ) -> Tuple[bytes, float, float]:
        return self._synthesize_once(
            text, voice_id, padding_bonus, use_streaming, pronunciation_id=pronunciation_id
        )

    def _synthesize_once(
        self,
        spoken_text: str,
        voice_id: Optional[str],
        padding_bonus: float,
        use_streaming: bool,
        pronunciation_id: Optional[str] = None,
    ) -> Tuple[bytes, float, float]:
        extra = {"pronunciation_id": pronunciation_id} if pronunciation_id is not None else {}
        if use_streaming:
            return self.tts_stream_wav(spoken_text, voice_id=voice_id, padding_bonus=padding_bonus, **extra)
        wav_bytes, total_ms = self.tts_wav(spoken_text, voice_id=voice_id, padding_bonus=padding_bonus, **extra)
        return wav_bytes, 0.0, total_ms

    def _extract_missing_drugs(
        self,
        tokens: List[str],
        spoken_text: str,
        rt_text: str,
        crit_missing: List[str],
    ) -> List[str]:
        candidates: List[str] = []
        seen: Set[str] = set()

        def _add_drug_or_parts(raw_drug: str) -> None:
            d_low = (raw_drug or "").lower().strip()
            if not d_low or re.search(r"\d", d_low):
                return
            if d_low in self.normalizer.phonetic_lexicon:
                if d_low not in seen:
                    seen.add(d_low)
                    candidates.append(d_low)
                return
            if "-" in d_low:
                for part in d_low.split("-"):
                    if part and part in self.normalizer.phonetic_lexicon and part not in seen:
                        seen.add(part)
                        candidates.append(part)

        for m in crit_missing:
            _add_drug_or_parts(m)
        if not candidates:
            exp_drugs = {
                st.value[0]
                for st in canonicalize_speech_stream(spoken_text, kg=self.kg)
                if st.kind == "DRUG"
            }
            rt_drugs = {
                st.value[0]
                for st in canonicalize_speech_stream(rt_text, kg=self.kg)
                if st.kind == "DRUG"
            }
            for d in sorted(exp_drugs - rt_drugs):
                _add_drug_or_parts(d)
        return candidates

    def speak_and_verify(
        self,
        raw_text: str,
        critical_tokens: Optional[List[str]] = None,
        out_path: Optional[Path] = None,
        voice_id: Optional[str] = None,
        use_streaming: bool = False,
        verify_mode: str = "sync",
        on_audit_failure: Optional[Callable[[List[str]], None]] = None,
        audit_boost_mode: Literal["none", "formulary"] = "none",
        pronunciation_id: Optional[str] = None,
    ) -> SynthesisResult:
        """
        Normalize text -> synthesize with Gradium TTS -> verify PCM & Layer 4 readback.
        Fail-closed audio export: raises PermissionError before I/O when allow_audio_export=False.
        """
        if verify_mode not in ("sync", "async_audit"):
            raise ValueError(f"Unsupported verify_mode: {verify_mode!r}")
        if audit_boost_mode not in ("none", "formulary"):
            raise ValueError(f"Unsupported audit_boost_mode: {audit_boost_mode!r}")
        if out_path is not None and not self.allow_audio_export:
            raise PermissionError("Audio export is disabled (allow_audio_export=False).")

        tokens = critical_tokens or []
        verify_keywords: Optional[List[str]] = None
        if audit_boost_mode == "formulary" and self.kg is not None:
            verify_keywords = self.kg.get_stt_boost_terms() or None

        norm_t0 = time.perf_counter()
        spoken = self.normalizer.normalize(raw_text, use_phonetics=False)
        normalize_ms = (time.perf_counter() - norm_t0) * 1000.0
        wav_bytes, ttfa_ms, tts_ms = self._synthesize_once(
            spoken,
            voice_id=voice_id,
            padding_bonus=0.0,
            use_streaming=use_streaming,
            pronunciation_id=pronunciation_id,
        )
        tts_session_id = self.last_session_id
        tts_cache_hit = self.last_tts_cache_hit
        duration_sec = wav_duration_seconds(wav_bytes)
        audio_ok, audio_reason = _check_pcm_integrity(wav_bytes, spoken)

        if verify_mode == "async_audit":
            if not self._audit_semaphore.acquire(blocking=False):
                with self._verify_lock:
                    self.audit_dropped_count += 1
                _BRIDGE_LOGGER.warning("l4_audit_saturated")
                if on_audit_failure is not None:
                    try:
                        on_audit_failure(["audit_saturated"])
                    except Exception:
                        with self._verify_lock:
                            self.audit_callback_errors += 1
                return SynthesisResult(
                    wav_bytes=wav_bytes,
                    spoken_text=spoken,
                    tts_ms=tts_ms,
                    roundtrip_transcript="",
                    retried_with_phonetics=False,
                    duration_sec=duration_sec,
                    ttfa_ms=ttfa_ms,
                    normalize_ms=normalize_ms,
                    verification_status="rejected",
                    tts_cache_hit=tts_cache_hit,
                    session_id=tts_session_id,
                )

            def _audit_worker() -> None:
                failed_items: Optional[List[str]] = None
                try:
                    rt_text, _ = self.stt_wav(wav_bytes, keywords=verify_keywords)
                    crit_ok, missing_toks = check_critical_tokens(rt_text, tokens, kg=self.kg)
                    rb_ok, issues = verify_readback(spoken, rt_text, kg=self.kg, critical_tokens=tokens)
                    if not crit_ok or not rb_ok or not audio_ok:
                        failed_items = list(missing_toks)
                        for iss in issues:
                            if iss not in failed_items:
                                failed_items.append(iss)
                        if not audio_ok:
                            failed_items.append(audio_reason)
                except Exception:
                    failed_items = ["audit_exception"]

                if failed_items is not None:
                    with self._verify_lock:
                        self.audit_failures_count += 1
                    if on_audit_failure is not None:
                        try:
                            on_audit_failure(failed_items)
                        except Exception:
                            with self._verify_lock:
                                self.audit_callback_errors += 1

            def _on_future_done(fut: concurrent.futures.Future) -> None:
                with self._verify_lock:
                    self._pending_futures.discard(fut)
                self._audit_semaphore.release()

            try:
                fut = self._audit_executor.submit(_audit_worker)
            except Exception:
                self._audit_semaphore.release()
                raise
            with self._verify_lock:
                self._pending_futures.add(fut)
            fut.add_done_callback(_on_future_done)

            return SynthesisResult(
                wav_bytes=wav_bytes,
                spoken_text=spoken,
                tts_ms=tts_ms,
                roundtrip_transcript="",
                retried_with_phonetics=False,
                duration_sec=duration_sec,
                ttfa_ms=ttfa_ms,
                normalize_ms=normalize_ms,
                verification_status="pending",
                tts_cache_hit=tts_cache_hit,
                session_id=tts_session_id,
            )

        # Synchronous verification ("sync")
        rt_text, _ = self.stt_wav(wav_bytes, keywords=verify_keywords)
        stt_cache_hit = self.last_stt_cache_hit
        crit_ok, missing = check_critical_tokens(rt_text, tokens, kg=self.kg)
        rb_ok, rb_issues = verify_readback(spoken, rt_text, kg=self.kg, critical_tokens=tokens)
        passed = crit_ok and rb_ok and audio_ok
        pass1_passed = passed
        retried_with_phonetics = False
        retry_count = 0

        if not passed:
            missing_drugs = self._extract_missing_drugs(tokens, spoken, rt_text, missing)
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

            # Change the acoustic rendering on retry, keeping identifier semantics exact.
            retry_spoken = spell_identifier_digits(retry_spoken)
            retry_count = 1
            retry_wav, retry_ttfa, tts_ms_retry = self._synthesize_once(
                retry_spoken,
                voice_id=voice_id,
                padding_bonus=retry_padding,
                use_streaming=use_streaming,
                pronunciation_id=pronunciation_id,
            )
            retry_session_id = self.last_session_id
            tts_ms += tts_ms_retry
            retry_duration = wav_duration_seconds(retry_wav)
            retry_audio_ok, _ = _check_pcm_integrity(retry_wav, retry_spoken)
            retry_rt_text, _ = self.stt_wav(retry_wav, keywords=verify_keywords)
            crit_retry_ok, missing_retry = check_critical_tokens(retry_rt_text, tokens, kg=self.kg)
            # Phonetic respelling changes TTS pronunciation hints, not semantic meaning, so verify
            # against canonical Pass-1 spoken text first (accepting retry_spoken parity on custom lexicons).
            rb_retry_ok, rb_issues_retry = verify_readback(
                spoken, retry_rt_text, kg=self.kg, critical_tokens=tokens
            )
            if not rb_retry_ok and retry_spoken != spoken:
                rb_alt_ok, rb_alt_issues = verify_readback(
                    retry_spoken, retry_rt_text, kg=self.kg, critical_tokens=tokens
                )
                if rb_alt_ok or len(rb_alt_issues) < len(rb_issues_retry):
                    rb_retry_ok, rb_issues_retry = rb_alt_ok, rb_alt_issues
            passed_retry = crit_retry_ok and rb_retry_ok and retry_audio_ok

            pass1_score = (len(missing), len(rb_issues))
            retry_score = (len(missing_retry), len(rb_issues_retry))
            improved = (
                passed_retry
                or (retry_audio_ok and retry_score < pass1_score)
                or (not audio_ok and retry_audio_ok and retry_score <= pass1_score)
            )
            if improved:
                wav_bytes = retry_wav
                spoken = retry_spoken
                rt_text = retry_rt_text
                passed = passed_retry
                duration_sec = retry_duration
                ttfa_ms = retry_ttfa
                retried_with_phonetics = bool(missing_drugs)
                stt_cache_hit = self.last_stt_cache_hit
                tts_session_id = retry_session_id

        ver_status: Literal["verified", "pending", "rejected"] = "verified" if passed else "rejected"
        if out_path is not None and ver_status == "verified" and self.allow_audio_export:
            _atomic_write_bytes(Path(out_path), wav_bytes)

        return SynthesisResult(
            wav_bytes=wav_bytes,
            spoken_text=spoken,
            tts_ms=tts_ms,
            roundtrip_transcript=rt_text,
            retried_with_phonetics=retried_with_phonetics,
            duration_sec=duration_sec,
            ttfa_ms=ttfa_ms,
            normalize_ms=normalize_ms,
            verification_status=ver_status,
            tts_cache_hit=tts_cache_hit,
            stt_cache_hit=stt_cache_hit,
            pass1_passed=pass1_passed,
            retry_count=retry_count,
            session_id=tts_session_id,
        )

    def synthesize_verified(
        self,
        text: Optional[str] = None,
        *,
        raw_text: Optional[str] = None,
        critical_tokens: Optional[List[str]] = None,
        out_path: Optional[Path] = None,
        voice_id: Optional[str] = None,
        use_streaming: bool = False,
        verify_mode: str = "sync",
        on_audit_failure: Optional[Callable[[List[str]], None]] = None,
        audit_boost_mode: Literal["none", "formulary"] = "none",
        pronunciation_id: Optional[str] = None,
    ) -> SynthesisResult:
        """Convenience alias for speak_and_verify() used by live probe scripts."""
        msg = raw_text if raw_text is not None else (text or "")
        return self.speak_and_verify(
            msg,
            critical_tokens=critical_tokens,
            out_path=out_path,
            voice_id=voice_id,
            use_streaming=use_streaming,
            verify_mode=verify_mode,
            on_audit_failure=on_audit_failure,
            audit_boost_mode=audit_boost_mode,
            pronunciation_id=pronunciation_id,
        )
