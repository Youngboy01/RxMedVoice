"""
telemetry.py
Zero-PHI per-stage latency tracking and structured JSON telemetry logging for RxVoice.
Uses only Python stdlib (logging, time.perf_counter, dataclasses, json, uuid) for < 0.05 ms overhead.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional

_TELEMETRY_LOGGER = logging.getLogger("rxvoice.telemetry")
_NLU_LOGGER = logging.getLogger("rxvoice.nlu")
_LOG_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Closed Code-Owned Registries (H12)
# ---------------------------------------------------------------------------

VALID_SAFETY_ACTIONS: FrozenSet[str] = frozenset({
    "",
    "unknown",
    "refill_confirmed",
    "refill_requested",
    "confirm_refill",
    "dosage_info",
    "status_info",
    "cancelled",
    "auth_required",
    "clarify_intent",
    "clarify_strength",
    "clarify_mismatch",
    "lasa_disambiguate",
    "multi_refill_clarify",
    "not_found",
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
    # NLU intent labels allowed when TurnTelemetry records NLU benchmarks
    "refill",
    "status",
    "interaction_query",
    "cancel",
    "discontinue_or_stop",
    "transfer",
    "complaint",
    "emergency",
    "handoff",
})

VALID_GATE0_RULES: FrozenSet[str] = frozenset({
    "unknown",
    "airway_breathing_difficulty",
    "airway_acute_distress",
    "airway_cyanosis",
    "airway_severe_wheezing",
    "anaphylaxis_throat_swelling",
    "anaphylaxis_swelling_reverse",
    "anaphylaxis_epipen_explicit",
    "anaphylaxis_epipen_admin",
    "anaphylaxis_epipen_need",
    "anaphylaxis_severe_hives",
    "anaphylaxis_hives_systemic",
    "cardiac_chest_pain",
    "cardiac_pain_in_chest",
    "cardiac_heart_attack_radiating",
    "cardiac_heart_attack",
    "cardiac_radiating_pain",
    "stroke_facial_droop",
    "stroke_speech_confusion",
    "stroke_limb_weakness",
    "stroke_explicit",
    "neuro_seizure_syncope",
    "stroke_seizure",
    "hemorrhage_vomiting_blood",
    "hemorrhage_gi_bleed",
    "hemorrhage_uncontrolled_bleeding",
    "severe_adr_sjs_blistering",
    "severe_hypoglycemia",
    "self_harm_active_ingestion",
    "self_harm_ideation",
    "self_harm_passive_ideation",
    "overdose_double_or_wrong_dose",
    "overdose_explicit",
    "overdose_dependent_or_pet",
    "overdose_repeat_dose",
    "human_handoff_request",
    "human_handoff_direct",
    "acute_adr_uncertain_dose",
    "acute_adr_symptoms",
})

VALID_NLU_SOURCES: FrozenSet[str] = frozenset({
    "skipped",
    "gemini",
    "nvidia_nim",
    "deterministic",
    "hybrid",
    "unknown",
})

VALID_FALLBACK_REASONS: FrozenSet[str] = frozenset({
    "circuit_open",
    "timeout",
    "read_timeout",
    "connect_timeout",
    "connection_error",
    "rate_limited",
    "http_400",
    "http_401",
    "http_403",
    "http_404",
    "http_429",
    "http_500",
    "http_502",
    "http_503",
    "http_504",
    "invalid_json",
    "schema_violation",
    "budget_exhausted",
    "unknown",
})

VALID_CIRCUIT_STATES: FrozenSet[str] = frozenset({
    "CLOSED",
    "OPEN",
    "HALF_OPEN",
    "unknown",
})

VALID_VERIFY_MODES: FrozenSet[str] = frozenset({
    "sync",
    "async_audit",
    "unknown",
})

VALID_TELEMETRY_ERRORS: FrozenSet[str] = frozenset({
    "action_mismatch",
    "target_mismatch",
    "db_state_mismatch",
    "l4_missing",
    "l4_audio_failed",
    "l1_heard_mismatch",
    "intent_mismatch",
    "nlu_fallback",
    "audit_saturated",
    "audit_exception",
    "unknown",
})

VALID_OVERALL_STATUSES: FrozenSet[str] = frozenset({
    "",
    "PASS",
    "FAIL",
    "INCOMPLETE",
})

_UUID4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
_SAFE_CASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}(?:#t\d{1,2})?$")
_DISALLOWED_CASE_ID_RE = re.compile(
    r"(?:\b\d{4}-\d{2}-\d{2}\b|^(?:rx|med|pid|p)-\d+)", re.IGNORECASE
)

_STANDARD_LOG_ATTRS: FrozenSet[str] = frozenset({
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
})

_ALLOWED_NLU_EXTRA_ATTRS: FrozenSet[str] = frozenset({
    "provider",
    "model",
    "error_type",
    "http_status",
    "latency_ms",
    "circuit_state",
    "fallback_to",
})

_TELEMETRY_SAFE_KEYS: FrozenSet[str] = frozenset({
    "trace_id",
    "case_id",
    "stt_ms",
    "gate0_ms",
    "nlu_ms",
    "kg_resolve_ms",
    "sqlite_freshness_ms",
    "safety_gates_ms",
    "sqlite_commit_ms",
    "normalizer_ms",
    "tts_ttfa_ms",
    "tts_total_ms",
    "l4_stt_ms",
    "total_turn_ms",
    "gate0_rule",
    "nlu_source",
    "nlu_fallback_reason",
    "action",
    "l4_passed",
    "overall_status",
    "verify_mode",
    "errors",
})


def _safe_ms(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    if not math.isfinite(val) or val < 0.0:
        return 0.0
    return round(float(val), 3)


def _coerce_enum(val: Any, valid: FrozenSet[str], default: str = "unknown") -> str:
    if not isinstance(val, str):
        return default
    cleaned = val.strip()
    return cleaned if cleaned in valid else default


def _coerce_optional_enum(val: Any, valid: FrozenSet[str]) -> Optional[str]:
    if val is None:
        return None
    if not isinstance(val, str):
        return "unknown"
    cleaned = val.strip()
    if not cleaned:
        return None
    return cleaned if cleaned in valid else "unknown"


def _validate_trace_id(val: Any) -> str:
    if isinstance(val, str):
        low = val.strip().lower()
        if _UUID4_RE.match(low):
            return low
    return str(uuid.uuid4())


def _validate_case_id(val: Any) -> str:
    if not isinstance(val, str):
        return ""
    s = val.strip()
    if not s:
        return ""
    if _DISALLOWED_CASE_ID_RE.search(s):
        return ""
    if _SAFE_CASE_ID_RE.match(s):
        return s
    return ""


class _ZeroPhiLogFilter(logging.Filter):
    """Strip stack traces, exception text, unlisted extras, and control chars before emission (H12)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        allowed = _STANDARD_LOG_ATTRS
        if record.name == "rxvoice.nlu":
            allowed = _STANDARD_LOG_ATTRS | _ALLOWED_NLU_EXTRA_ATTRS
        for attr in list(record.__dict__.keys()):
            if attr not in allowed:
                del record.__dict__[attr]
        if isinstance(record.msg, str):
            record.msg = record.msg.replace("\r", " ").replace("\n", " ").replace("\x00", "")
        if record.name == "rxvoice.telemetry" and isinstance(record.msg, str):
            try:
                parsed = json.loads(record.msg)
                if not isinstance(parsed, dict) or not set(parsed.keys()).issubset(_TELEMETRY_SAFE_KEYS):
                    return False
            except Exception:
                return False
        return True


def configure_zero_phi_logger(logger: logging.Logger) -> logging.Logger:
    """Lock down a logger with propagate=False and a single _ZeroPhiLogFilter."""
    logger.propagate = False
    if not any(isinstance(f, _ZeroPhiLogFilter) for f in logger.filters):
        logger.addFilter(_ZeroPhiLogFilter())
    return logger


configure_zero_phi_logger(_TELEMETRY_LOGGER)
configure_zero_phi_logger(_NLU_LOGGER)


@dataclass
class TurnTelemetry:
    case_id: str = ""
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # Stage timings (milliseconds)
    stt_ms: float = 0.0
    gate0_ms: float = 0.0
    nlu_ms: float = 0.0
    kg_resolve_ms: float = 0.0
    sqlite_freshness_ms: float = 0.0
    safety_gates_ms: float = 0.0
    sqlite_commit_ms: float = 0.0
    normalizer_ms: float = 0.0
    tts_ttfa_ms: float = 0.0
    tts_total_ms: float = 0.0
    l4_stt_ms: float = 0.0
    total_turn_ms: float = 0.0
    # Non-PHI diagnostic metadata
    gate0_rule: Optional[str] = None
    nlu_source: str = "skipped"                # "skipped" | "nvidia_nim" | "gemini" | "deterministic"
    nlu_fallback_reason: Optional[str] = None  # closed enum in VALID_FALLBACK_REASONS
    action: str = ""                           # SafetyDecision.action
    l4_passed: Optional[bool] = None
    overall_status: str = ""                   # "" | "PASS" | "FAIL" | "INCOMPLETE"
    verify_mode: str = "sync"                  # "sync" | "async_audit"
    errors: List[str] = field(default_factory=list)

    def to_safe_dict(self) -> Dict[str, Any]:
        """Serialize strictly whitelisted and enum-validated non-PHI fields."""
        safe_errors = [
            _coerce_enum(err, VALID_TELEMETRY_ERRORS, "unknown")
            for err in (self.errors or [])
        ]
        safe_l4 = self.l4_passed if type(self.l4_passed) is bool else None
        raw_overall = self.overall_status.upper() if isinstance(self.overall_status, str) else ""
        safe_overall = raw_overall if raw_overall in VALID_OVERALL_STATUSES else ""
        return {
            "trace_id": _validate_trace_id(self.trace_id),
            "case_id": _validate_case_id(self.case_id),
            "stt_ms": _safe_ms(self.stt_ms),
            "gate0_ms": _safe_ms(self.gate0_ms),
            "nlu_ms": _safe_ms(self.nlu_ms),
            "kg_resolve_ms": _safe_ms(self.kg_resolve_ms),
            "sqlite_freshness_ms": _safe_ms(self.sqlite_freshness_ms),
            "safety_gates_ms": _safe_ms(self.safety_gates_ms),
            "sqlite_commit_ms": _safe_ms(self.sqlite_commit_ms),
            "normalizer_ms": _safe_ms(self.normalizer_ms),
            "tts_ttfa_ms": _safe_ms(self.tts_ttfa_ms),
            "tts_total_ms": _safe_ms(self.tts_total_ms),
            "l4_stt_ms": _safe_ms(self.l4_stt_ms),
            "total_turn_ms": _safe_ms(self.total_turn_ms),
            "gate0_rule": _coerce_optional_enum(self.gate0_rule, VALID_GATE0_RULES),
            "nlu_source": _coerce_enum(self.nlu_source, VALID_NLU_SOURCES, "unknown"),
            "nlu_fallback_reason": _coerce_optional_enum(
                self.nlu_fallback_reason, VALID_FALLBACK_REASONS
            ),
            "action": _coerce_enum(self.action, VALID_SAFETY_ACTIONS, "unknown"),
            "l4_passed": safe_l4,
            "overall_status": safe_overall,
            "verify_mode": _coerce_enum(self.verify_mode, VALID_VERIFY_MODES, "unknown"),
            "errors": safe_errors,
        }


class StageTimer:
    """Context manager measuring wall-clock milliseconds via time.perf_counter()."""

    def __init__(
        self,
        telemetry: Optional[TurnTelemetry] = None,
        field_name: Optional[str] = None,
        accumulate: bool = True,
    ):
        self.telemetry = telemetry
        self.field_name = field_name
        self.accumulate = accumulate
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> StageTimer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        if self.telemetry is not None and self.field_name:
            if self.accumulate:
                prev = getattr(self.telemetry, self.field_name, 0.0)
                setattr(self.telemetry, self.field_name, prev + self.elapsed_ms)
            else:
                setattr(self.telemetry, self.field_name, self.elapsed_ms)


def log_turn_telemetry(t: TurnTelemetry) -> None:
    """Emit one thread-safe zero-PHI structured JSON line to rxvoice.telemetry."""
    payload = t.to_safe_dict()
    line = json.dumps(payload, sort_keys=True)
    with _LOG_LOCK:
        _TELEMETRY_LOGGER.info(line)


def _derive_overall_label(r: TurnTelemetry) -> str:
    safe = r.to_safe_dict()
    if safe["overall_status"]:
        return str(safe["overall_status"])
    if safe["errors"] or safe["l4_passed"] is False:
        return "FAIL"
    if safe["l4_passed"] is None:
        return "INCOMPLETE"
    return "PASS"


def format_telemetry_table(records: List[TurnTelemetry]) -> str:
    """Render a compact aligned ASCII table of per-stage latencies, overall status, and error counts."""
    if not records:
        return "(no telemetry records)"

    headers = [
        "case_id",
        "action",
        "nlu_src",
        "gate0",
        "nlu",
        "kg",
        "db_sync",
        "gates",
        "commit",
        "norm",
        "ttfa",
        "tts",
        "l4_stt",
        "total",
        "overall",
        "l4",
        "errs",
    ]
    rows: List[List[str]] = []
    for r in records:
        safe = r.to_safe_dict()
        l4_val = safe["l4_passed"]
        l4_str = "-" if l4_val is None else ("PASS" if l4_val else "FAIL")
        overall_str = _derive_overall_label(r)
        rows.append([
            safe["case_id"] or "-",
            safe["action"] or "-",
            safe["nlu_source"] or "-",
            f"{safe['gate0_ms']:.2f}",
            f"{safe['nlu_ms']:.2f}",
            f"{safe['kg_resolve_ms']:.2f}",
            f"{safe['sqlite_freshness_ms']:.2f}",
            f"{safe['safety_gates_ms']:.2f}",
            f"{safe['sqlite_commit_ms']:.2f}",
            f"{safe['normalizer_ms']:.2f}",
            f"{safe['tts_ttfa_ms']:.1f}",
            f"{safe['tts_total_ms']:.1f}",
            f"{safe['l4_stt_ms']:.1f}",
            f"{safe['total_turn_ms']:.2f}",
            overall_str,
            l4_str,
            str(len(safe["errors"])),
        ])

    widths = [
        max(len(headers[i]), max(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    right_align = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16}

    def _fmt_row(cols: List[str]) -> str:
        parts = []
        for idx, val in enumerate(cols):
            if idx in right_align:
                parts.append(val.rjust(widths[idx]))
            else:
                parts.append(val.ljust(widths[idx]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


__all__ = [
    "StageTimer",
    "TurnTelemetry",
    "VALID_CIRCUIT_STATES",
    "VALID_FALLBACK_REASONS",
    "VALID_GATE0_RULES",
    "VALID_NLU_SOURCES",
    "VALID_OVERALL_STATUSES",
    "VALID_SAFETY_ACTIONS",
    "VALID_TELEMETRY_ERRORS",
    "VALID_VERIFY_MODES",
    "configure_zero_phi_logger",
    "format_telemetry_table",
    "log_turn_telemetry",
]
