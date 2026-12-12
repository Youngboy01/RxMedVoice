"""
telemetry.py
Zero-PHI per-stage latency tracking and structured JSON telemetry logging for RxVoice.
Uses only Python stdlib (logging, time.perf_counter, dataclasses, json) for < 0.05 ms overhead.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_TELEMETRY_LOGGER = logging.getLogger("rxvoice.telemetry")
_LOG_LOCK = threading.Lock()


@dataclass
class TurnTelemetry:
    case_id: str = ""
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
    nlu_source: str = "deterministic"          # "nvidia_nim" | "gemini" | "deterministic"
    nlu_fallback_reason: Optional[str] = None  # e.g. "http_429", "read_timeout", "circuit_open"
    action: str = ""                           # SafetyDecision.action
    l4_passed: Optional[bool] = None
    verify_mode: str = "sync"                  # "sync" | "async_audit"
    errors: List[str] = field(default_factory=list)

    def to_safe_dict(self) -> Dict[str, Any]:
        """Serialize strictly whitelisted non-PHI fields for structured logging."""
        return {
            "case_id": self.case_id,
            "stt_ms": round(float(self.stt_ms), 3),
            "gate0_ms": round(float(self.gate0_ms), 3),
            "nlu_ms": round(float(self.nlu_ms), 3),
            "kg_resolve_ms": round(float(self.kg_resolve_ms), 3),
            "sqlite_freshness_ms": round(float(self.sqlite_freshness_ms), 3),
            "safety_gates_ms": round(float(self.safety_gates_ms), 3),
            "sqlite_commit_ms": round(float(self.sqlite_commit_ms), 3),
            "normalizer_ms": round(float(self.normalizer_ms), 3),
            "tts_ttfa_ms": round(float(self.tts_ttfa_ms), 3),
            "tts_total_ms": round(float(self.tts_total_ms), 3),
            "l4_stt_ms": round(float(self.l4_stt_ms), 3),
            "total_turn_ms": round(float(self.total_turn_ms), 3),
            "gate0_rule": self.gate0_rule,
            "nlu_source": self.nlu_source,
            "nlu_fallback_reason": self.nlu_fallback_reason,
            "action": self.action,
            "l4_passed": self.l4_passed,
            "verify_mode": self.verify_mode,
            "errors": list(self.errors),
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


def format_telemetry_table(records: List[TurnTelemetry]) -> str:
    """Render a compact aligned ASCII table of per-stage latencies and error counts."""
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
        "l4",
        "errs",
    ]
    rows: List[List[str]] = []
    for r in records:
        l4_str = "-" if r.l4_passed is None else ("PASS" if r.l4_passed else "FAIL")
        rows.append([
            r.case_id or "-",
            r.action or "-",
            r.nlu_source or "-",
            f"{r.gate0_ms:.2f}",
            f"{r.nlu_ms:.2f}",
            f"{r.kg_resolve_ms:.2f}",
            f"{r.sqlite_freshness_ms:.2f}",
            f"{r.safety_gates_ms:.2f}",
            f"{r.sqlite_commit_ms:.2f}",
            f"{r.normalizer_ms:.2f}",
            f"{r.tts_ttfa_ms:.1f}",
            f"{r.tts_total_ms:.1f}",
            f"{r.l4_stt_ms:.1f}",
            f"{r.total_turn_ms:.2f}",
            l4_str,
            str(len(r.errors)),
        ])

    widths = [
        max(len(headers[i]), max(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    right_align = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15}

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
    "format_telemetry_table",
    "log_turn_telemetry",
]
