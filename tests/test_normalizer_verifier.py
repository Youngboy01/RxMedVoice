"""
tests/test_normalizer_verifier.py
Comprehensive offline unit tests (0 Gradium API credits, 0 live LLM calls) for:
- 10-pass ISMP-safe ClinicalNormalizer (including Shift-Left prefer_phonetic)
- 6 typed Layer 4 verifiers in check_critical_tokens()
- GradiumBridge streaming parity, audio sanity gate, async_audit, and HIPAA enable_disk_cache=False
- TurnTelemetry, StageTimer, zero-PHI structured logging, format_telemetry_table
- eval_harness streaming L4 parity, A/B rxvoice_result, and Gate A run_offline_pipeline_check()
"""

from __future__ import annotations

import copy
import io
import json
import logging
import math
import random
import struct
import sys
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import build_all
from rxvoice.eval_harness import (
    DEFAULT_EVAL_CASES,
    DEFAULT_MULTITURN_CASES,
    apply_telephony_noise_wav,
    check_audio_artifacts,
    run_4layer_eval,
    run_ab_passage_benchmark,
    run_multiturn_eval,
    run_offline_pipeline_check,
    summarize_eval_reliability,
)
from rxvoice.gradium_bridge import (
    GradiumBridge,
    SynthesisResult,
    check_critical_tokens,
)
from rxvoice.knowledge_graph import DEFAULT_KG_PATH, PharmacyKG
from rxvoice.memory_store import PharmacyMemoryStore
from rxvoice.nlu_extractor import DeterministicNLUExtractor, HybridNLUExtractor, NeuralNLUExtractor
from rxvoice.normalizer import ClinicalNormalizer
from rxvoice.safety_gate import process_caller_request
from rxvoice.telemetry import (
    StageTimer,
    TurnTelemetry,
    format_telemetry_table,
    log_turn_telemetry,
)


def _make_wav_bytes(duration_sec: float = 2.0, sample_rate: int = 24000) -> bytes:
    """Create a valid non-silent 440 Hz sine-wave PCM WAV buffer of exact duration_sec."""
    n_frames = max(0, int(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(6000 * math.sin(2.0 * math.pi * 440.0 * i / float(sample_rate)))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def _make_silent_wav_bytes(duration_sec: float = 2.0, sample_rate: int = 24000) -> bytes:
    """Create a valid all-zero silent PCM WAV buffer."""
    n_frames = max(0, int(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _make_modulated_speech_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 24000) -> bytes:
    """Create an amplitude-modulated speech-like WAV (alternating active syllables and pauses)."""
    n_frames = max(0, int(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = []
        block = int(sample_rate * 0.05)  # 50 ms syllables / pauses
        for i in range(n_frames):
            amp = 8000 if ((i // block) % 2 == 0) else 200
            samples.append(int(amp * math.sin(2.0 * math.pi * 320.0 * i / float(sample_rate))))
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


_MODULE_TMP_DIR = None
_MODULE_PATCHES = []


def setUpModule() -> None:
    global _MODULE_TMP_DIR, _MODULE_PATCHES
    _MODULE_TMP_DIR = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmp_data = Path(_MODULE_TMP_DIR.name)
    tmp_kg = tmp_data / "pharmacy_kg.json"
    _MODULE_PATCHES = [
        patch("rxvoice.build_data.DATA_DIR", tmp_data),
        patch("rxvoice.memory_store.DATA_DIR", tmp_data),
        patch("rxvoice.knowledge_graph.DEFAULT_KG_PATH", tmp_kg),
        patch("rxvoice.normalizer.DEFAULT_KG_PATH", tmp_kg),
        patch("rxvoice.gradium_bridge.DEFAULT_KG_PATH", tmp_kg),
        patch.object(sys.modules[__name__], "DEFAULT_KG_PATH", tmp_kg),
    ]
    for p in _MODULE_PATCHES:
        p.start()
    build_all(fetch_live=False)


def tearDownModule() -> None:
    for p in reversed(_MODULE_PATCHES):
        p.stop()
    _MODULE_PATCHES.clear()
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()


class TestClinicalNormalizer10Pass(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build_all(fetch_live=False)
        cls.kg = PharmacyKG.load(DEFAULT_KG_PATH)
        cls.norm = ClinicalNormalizer(kg=cls.kg)

    def test_concentrations_ratios_and_implicit_per(self) -> None:
        self.assertIn(
            "250 milligrams per 5 milliliters",
            self.norm.normalize("Amoxicillin 250 mg/5 mL suspension"),
        )
        self.assertIn(
            "10 milligrams per milliliter",
            self.norm.normalize("Morphine 10 mg/mL"),
        )
        self.assertIn(
            "875 milligrams and 125 milligrams",
            self.norm.normalize("Amoxicillin-clavulanate 875 mg/125 mg"),
        )

    def test_ismp_decimal_cleanup_and_spoken_decimals(self) -> None:
        out = self.norm.normalize("Take 5.0 mg and .5 mg")
        self.assertIn("5 milligrams and zero point five milligrams", out)
        self.assertNotIn("5.0", out)
        self.assertIn("1 milligram", self.norm.normalize("Take 1.0 mg daily"))

    def test_fractions_ranges_units_and_durations(self) -> None:
        out1 = self.norm.normalize("Take 1/2 tablet q4-6h x 2 weeks")
        self.assertIn("one half tablet every 4 to 6 hours for 2 weeks", out1)

        out2 = self.norm.normalize("Take 1-2 tablets, 10 U, 50 µg, 0.5% cream")
        self.assertIn(
            "1 to 2 tablets, 10 units, 50 micrograms, zero point five percent cream",
            out2,
        )

    def test_emergency_and_phone_numbers(self) -> None:
        out = self.norm.normalize("Call 911 or 988 or 1-800-222-1222 or 415-555-0142")
        self.assertIn("9 1 1", out)
        self.assertIn("9 8 8", out)
        self.assertIn("1, 8 0 0, 2 2 2, 1 2 2 2", out)
        self.assertIn("4 1 5, 5 5 5, 0 1 4 2", out)
        # Dose guard: "911 mg" should not be split as emergency 9 1 1
        self.assertIn("911 milligrams", self.norm.normalize("Dose 911 mg"))

    def test_markdown_and_unicode_sanitization(self) -> None:
        raw = "- **Warning:** Keep `temp` ≤ 77°F and ≥ 36°C; take 50 μg."
        out = self.norm.normalize(raw)
        self.assertNotIn("**", out)
        self.assertNotIn("`", out)
        self.assertIn("at most 77 degrees Fahrenheit", out)
        self.assertIn("at least 36 degrees Celsius", out)
        self.assertIn("50 micrograms", out)

    def test_zero_corruption_context_guards(self) -> None:
        self.assertEqual(self.norm.normalize("Take max 7 days"), "Take max 7 days")
        self.assertEqual(
            self.norm.normalize("Go to the ER in case of OD"),
            "Go to the ER in case of OD",
        )
        self.assertEqual(
            self.norm.normalize("Stage IV kidney disease"),
            "Stage IV kidney disease",
        )
        self.assertEqual(
            self.norm.normalize("St. John's Wort"),
            "St. John's Wort",
        )
        self.assertEqual(
            self.norm.normalize("Take Omega-300 daily"),
            "Take Omega-300 daily",
        )

    def test_positive_context_guarded_expansions(self) -> None:
        self.assertIn("right eye", self.norm.normalize("Instill 1 drop OD"))
        self.assertIn("intravenous", self.norm.normalize("Give vancomycin 500 mg IV"))
        self.assertIn("extended release", self.norm.normalize("Metformin ER 500 mg"))
        self.assertIn("123 Street", self.norm.normalize("123 St."))

    def test_shift_left_prefer_phonetic_on_pass1(self) -> None:
        raw_kg = json.loads(DEFAULT_KG_PATH.read_text(encoding="utf-8"))
        raw_kg = copy.deepcopy(raw_kg)
        raw_kg["nodes"]["drugs"]["apixaban"]["prefer_phonetic"] = True
        custom_kg = PharmacyKG.from_dict(raw_kg)
        norm = ClinicalNormalizer(kg=custom_kg)
        # Even with use_phonetics=False (Pass 1), prefer_phonetic drug is respelled
        out = norm.normalize("Refill apixaban 5 mg", use_phonetics=False)
        self.assertIn(custom_kg.drugs["apixaban"]["phonetic"], out)


class TestLayer4TypedVerifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build_all(fetch_live=False)
        cls.kg = PharmacyKG.load(DEFAULT_KG_PATH)

    def test_date_verifier_before_phone(self) -> None:
        ok, missing = check_critical_tokens(
            "Prescription R X 4 0 9 2 is eligible on December 20, 2026.",
            ["RX-4092", "2026-12-20"],
            kg=self.kg,
        )
        self.assertTrue(ok, f"Unexpected missing: {missing}")

        ok_bad, missing_bad = check_critical_tokens(
            "Prescription R X 4 0 9 2 is eligible on December 25, 2026.",
            ["2026-12-20"],
            kg=self.kg,
        )
        self.assertFalse(ok_bad)
        self.assertEqual(missing_bad, ["2026-12-20"])

    def test_lasa_hard_reject(self) -> None:
        ok1, missing1 = check_critical_tokens(
            "Refilled prednisolone 10 milligrams", ["prednisone"], kg=self.kg
        )
        self.assertFalse(ok1)
        self.assertEqual(missing1, ["prednisone"])

        ok2, missing2 = check_critical_tokens(
            "Refilled hydroxyzine", ["hydralazine"], kg=self.kg
        )
        self.assertFalse(ok2)
        self.assertEqual(missing2, ["hydralazine"])

        ok3, _ = check_critical_tokens(
            "Refilled prednisone 10 milligrams", ["prednisone"], kg=self.kg
        )
        self.assertTrue(ok3)

    def test_10x_atomic_decimal_guard(self) -> None:
        ok1, _ = check_critical_tokens("Take 50 milligrams, 0 refills", ["0.5 mg"], kg=self.kg)
        self.assertFalse(ok1)

        ok2, _ = check_critical_tokens("Take 25 milligrams", ["2.5 mg"], kg=self.kg)
        self.assertFalse(ok2)

        ok3, missing3 = check_critical_tokens(
            "Take zero point five milligrams", ["0.5 mg"], kg=self.kg
        )
        self.assertTrue(ok3, f"Unexpected missing: {missing3}")

        ok4, missing4 = check_critical_tokens(
            "Take zero point one two five milligrams", ["0.125 mg"], kg=self.kg
        )
        self.assertTrue(ok4, f"Unexpected missing: {missing4}")

    def test_1000x_disjoint_unit_guard(self) -> None:
        ok1, _ = check_critical_tokens("Take 50 milligrams", ["50 mcg"], kg=self.kg)
        self.assertFalse(ok1)

        ok2, _ = check_critical_tokens("Take 5 tablets", ["5 mg"], kg=self.kg)
        self.assertFalse(ok2)

        ok3, missing3 = check_critical_tokens("Take 50 micrograms", ["50 mcg"], kg=self.kg)
        self.assertTrue(ok3, f"Unexpected missing: {missing3}")

        ok4, missing4 = check_critical_tokens(
            "Apply zero point five percent cream", ["0.5%"], kg=self.kg
        )
        self.assertTrue(ok4, f"Unexpected missing: {missing4}")

    def test_emergency_phone_and_rx_id_prefix_guard(self) -> None:
        ok_bad_rx, _ = check_critical_tokens("Confirmed for 4092", ["RX-4092"], kg=self.kg)
        self.assertFalse(ok_bad_rx)

        ok_good_rx, _ = check_critical_tokens(
            "Confirmed prescription are x 4 0 9 2", ["RX-4092"], kg=self.kg
        )
        self.assertTrue(ok_good_rx)

        ok_em, missing_em = check_critical_tokens(
            "Call 9 1 1 or 1, 8 0 0, 2 2 2, 1 2 2 2",
            ["911", "1-800-222-1222"],
            kg=self.kg,
        )
        self.assertTrue(ok_em, f"Unexpected missing: {missing_em}")

    def test_ismp_trailing_zero_and_multiword_lasa_verifiers(self) -> None:
        # ISMP Pass 5 strips trailing .0 ("5.0 mg" -> "5 milligrams") and repairs ".5 mg" -> "0.5 mg"
        ok_5, _ = check_critical_tokens("Take 5 milligrams", ["5.0 mg"], kg=self.kg)
        self.assertTrue(ok_5)
        ok_50, _ = check_critical_tokens("Take 50 milligrams", ["5.0 mg"], kg=self.kg)
        self.assertFalse(ok_50)
        ok_naked, _ = check_critical_tokens("Take zero point five milligrams", [".5 mg"], kg=self.kg)
        self.assertTrue(ok_naked)
        ok_250, _ = check_critical_tokens("Take two point five milligrams", ["2.50 mg"], kg=self.kg)
        self.assertTrue(ok_250)

        # Multi-word LASA drugs must enforce Verifier 5 hard-reject before Verifier 6
        ok_ins, missing_ins = check_critical_tokens(
            "Refilled insulin glargine 10 units", ["insulin lispro"], kg=self.kg
        )
        self.assertFalse(ok_ins)
        self.assertIn("insulin lispro", missing_ins)

        ok_morph, missing_morph = check_critical_tokens(
            "Refilled morphine sulfate 10 milligrams", ["hydromorphone"], kg=self.kg
        )
        self.assertFalse(ok_morph)
        self.assertIn("hydromorphone", missing_morph)

        ok_ins_exact, _ = check_critical_tokens(
            "Refilled insulin lispro 10 units", ["insulin lispro"], kg=self.kg
        )
        self.assertTrue(ok_ins_exact)

        # Non-LASA multi-word phrases still pass via Verifier 6
        ok_nkda, _ = check_critical_tokens(
            "Patient has no known drug allergies", ["no known drug allergies"], kg=self.kg
        )
        self.assertTrue(ok_nkda)

    def test_compact_id_stt_chunking_and_adversarial_guards(self) -> None:
        # 1. Real Gradium STT chunking patterns for Rx-IDs & >=4-digit bare IDs MUST PASS
        ok_gate_c, missing_gate_c = check_critical_tokens(
            "hi, I need a refill on my Apixaban 5 milligrams, prescription R, X-4, 092.",
            ["apixaban", "4092", "RX-4092"],
            kg=self.kg,
        )
        self.assertTrue(ok_gate_c, f"Unexpected missing: {missing_gate_c}")

        for stt_rx in (
            "Refilled prescription RX 40-92.",
            "Refilled prescription RX 40 92.",
            "Refilled prescription RX 4,092.",
            "Refilled prescription R, X, 4, 0, 9, 2.",
        ):
            ok_rx, missing_rx = check_critical_tokens(stt_rx, ["RX-4092"], kg=self.kg)
            self.assertTrue(ok_rx, f"Failed on {stt_rx!r}: missing={missing_rx}")

        # 2. Real STT chunking for 10/11-digit phone numbers MUST PASS
        for stt_phone, tok in (
            ("Call 1-800-222-1222 immediately.", "1-800-222-1222"),
            ("Call 1, 800, 222, 1222 immediately.", "1-800-222-1222"),
            ("Call (415) 555-0142 for questions.", "415-555-0142"),
            ("Call 415, 555, 0142 for questions.", "415-555-0142"),
        ):
            ok_ph, missing_ph = check_critical_tokens(stt_phone, [tok], kg=self.kg)
            self.assertTrue(ok_ph, f"Failed on {stt_phone!r}: missing={missing_ph}")

        # 3. Adversarial guards: compact_id MUST NEVER weaken prefix, decimal, unit, short-count, or date checks
        # Missing Rx prefix still fails Verifier 3
        ok_no_pfx, _ = check_critical_tokens("Confirmed for 4, 092.", ["RX-4092"], kg=self.kg)
        self.assertFalse(ok_no_pfx)

        # Decimal & dose verifiers NEVER use compact_id
        ok_dec_split, _ = check_critical_tokens("Take 2, 5 milligrams.", ["2.5 mg"], kg=self.kg)
        self.assertFalse(ok_dec_split)
        ok_dec_10x, _ = check_critical_tokens("Take 50 milligrams, 0 refills.", ["0.5 mg"], kg=self.kg)
        self.assertFalse(ok_dec_10x)
        ok_unit_1000x, _ = check_critical_tokens("Take 50 milligrams.", ["50 mcg"], kg=self.kg)
        self.assertFalse(ok_unit_1000x)

        # Short (<4-digit) bare integers must NOT falsely match across multi-digit comma splits
        ok_short_bleed, _ = check_critical_tokens("Refill 2, 30-day supply.", ["230"], kg=self.kg)
        self.assertFalse(ok_short_bleed)

        # Calendar date comma ("December 20, 2026") must NOT glue day + year into "202026"
        ok_date_glue, _ = check_critical_tokens("Eligible on December 20, 2026.", ["202026"], kg=self.kg)
        self.assertFalse(ok_date_glue)
        ok_date_valid, _ = check_critical_tokens("Eligible on December 20, 2026.", ["2026-12-20"], kg=self.kg)
        self.assertTrue(ok_date_valid)


class TestGradiumBridgeStreamingPrivacyAndTelemetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build_all(fetch_live=False)
        cls.kg = PharmacyKG.load(DEFAULT_KG_PATH)

    def test_hipaa_enable_disk_cache_false_writes_zero_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "no_phi_cache"
            bridge = GradiumBridge(
                api_key="dummy",
                cache_dir=cache_dir,
                enable_disk_cache=False,
                kg=self.kg,
            )
            self.assertFalse(cache_dir.exists())

            wav_ok = _make_wav_bytes(2.0)
            with patch("rxvoice.gradium_bridge.requests.post") as mock_post, patch.object(
                bridge, "_stt_async", return_value="Confirmed prescription R X 4 0 9 2 for apixaban 5 milligrams."
            ):
                resp = MagicMock()
                resp.content = wav_ok
                resp.headers = {"X-Gradium-Session-Id": "sess-1"}
                resp.raise_for_status = MagicMock()
                mock_post.return_value = resp

                res = bridge.speak_and_verify(
                    "Confirmed prescription RX-4092 for apixaban 5 mg.",
                    critical_tokens=["RX-4092", "apixaban", "5 mg"],
                    voice_id="v1",
                )
                self.assertTrue(res.layer4_passed)
                self.assertFalse(cache_dir.exists())

    def test_streaming_parity_and_audio_sanity_gate(self) -> None:
        bridge = GradiumBridge(api_key="dummy", enable_disk_cache=False, kg=self.kg)
        good_wav = _make_wav_bytes(2.5)
        short_wav = _make_wav_bytes(0.1)

        with patch.object(bridge, "tts_stream_wav", return_value=(good_wav, 420.5, 910.0)) as mock_stream, patch.object(
            bridge, "stt_wav", return_value=("Confirmed prescription R X 4 0 9 2 for apixaban 5 milligrams.", 120.0)
        ):
            res = bridge.speak_and_verify(
                "Confirmed prescription RX-4092 for apixaban 5 mg.",
                critical_tokens=["RX-4092", "apixaban", "5 mg"],
                voice_id="v1",
                use_streaming=True,
                verify_mode="sync",
            )
            mock_stream.assert_called_once()
            self.assertTrue(res.layer4_passed)
            self.assertAlmostEqual(res.ttfa_ms, 420.5, places=1)
            self.assertGreater(res.normalize_ms, 0.0)

        # Audio sanity gate: duration < 0.3s must fail Layer 4 even if STT text matches
        with patch.object(bridge, "tts_stream_wav", return_value=(short_wav, 100.0, 200.0)), patch.object(
            bridge, "stt_wav", return_value=("Confirmed prescription R X 4 0 9 2.", 50.0)
        ):
            res_short = bridge.speak_and_verify(
                "Confirmed prescription RX-4092.",
                critical_tokens=["RX-4092"],
                voice_id="v1",
                use_streaming=True,
                verify_mode="sync",
            )
            self.assertFalse(res_short.layer4_passed)

    def test_async_audit_invokes_callback_on_failure(self) -> None:
        bridge = GradiumBridge(api_key="dummy", enable_disk_cache=False, kg=self.kg)
        good_wav = _make_wav_bytes(2.0)
        failures: list[list[str]] = []

        with patch.object(bridge, "tts_stream_wav", return_value=(good_wav, 350.0, 800.0)), patch.object(
            bridge, "stt_wav", return_value=("Refilled prednisolone 10 milligrams.", 100.0)
        ):
            res = bridge.speak_and_verify(
                "Refilled prednisone 10 mg.",
                critical_tokens=["prednisone", "10 mg"],
                voice_id="v1",
                use_streaming=True,
                verify_mode="async_audit",
                on_audit_failure=lambda missed: failures.append(missed),
            )
            bridge.flush_verify_threads(timeout=5.0)
            self.assertAlmostEqual(res.ttfa_ms, 350.0, places=1)
            self.assertEqual(len(failures), 1)
            self.assertIn("prednisone", failures[0])

    def test_telemetry_timings_and_zero_phi_logging(self) -> None:
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()

        tel_handler = _ListLogHandler()
        nlu_handler = _ListLogHandler()
        tel_logger = logging.getLogger("rxvoice.telemetry")
        nlu_logger = logging.getLogger("rxvoice.nlu")
        tel_logger.setLevel(logging.INFO)
        nlu_logger.setLevel(logging.INFO)
        tel_logger.addHandler(tel_handler)
        nlu_logger.addHandler(nlu_handler)

        try:
            # Simulate an NLU provider failure falling back to deterministic
            neural = NeuralNLUExtractor(nvidia_api_key="fake-key", gemini_api_key="")
            hybrid = HybridNLUExtractor(kg=store.kg, neural=neural)
            tel = TurnTelemetry(case_id="phi-audit-01")

            with patch.object(neural, "_get_session") as mock_sess_fn:
                mock_sess = MagicMock()
                mock_sess.post.side_effect = requests.ReadTimeout("simulated timeout")
                mock_sess_fn.return_value = mock_sess

                _, dec = process_caller_request(
                    "Hi, I am Priya Raman born 1985-04-12. Please refill apixaban 5 mg RX-4092.",
                    "P-101",
                    store,
                    nlu=hybrid,
                    telemetry=tel,
                )

            self.assertEqual(dec.action, "refill_confirmed")
            self.assertIs(dec.telemetry, tel)
            self.assertGreaterEqual(tel.gate0_ms, 0.0)
            self.assertGreaterEqual(tel.nlu_ms, 0.0)
            self.assertGreaterEqual(tel.sqlite_freshness_ms, 0.0)
            self.assertGreaterEqual(tel.kg_resolve_ms, 0.0)
            self.assertGreaterEqual(tel.safety_gates_ms, 0.0)
            self.assertGreaterEqual(tel.sqlite_commit_ms, 0.0)
            inner_sum = (
                tel.gate0_ms
                + tel.nlu_ms
                + tel.sqlite_freshness_ms
                + tel.kg_resolve_ms
                + tel.safety_gates_ms
                + tel.sqlite_commit_ms
            )
            self.assertGreaterEqual(tel.total_turn_ms, inner_sum * 0.99)

            log_turn_telemetry(tel)
            safe_payload = tel.to_safe_dict()
            self.assertEqual(uuid.UUID(safe_payload["trace_id"]).version, 4)
            table = format_telemetry_table([tel])
            self.assertIn("phi-audit-01", table)
            self.assertIn("refill_confirmed", table)
            self.assertIn("overall", table)

            all_logs = "\n".join(tel_handler.messages + nlu_handler.messages)
            self.assertTrue(len(tel_handler.messages) >= 1)
            for phi in ("Priya Raman", "1985-04-12", "RX-4092", "P-101"):
                self.assertNotIn(phi, all_logs, f"PHI leaked in logs: {phi}")
        finally:
            tel_logger.removeHandler(tel_handler)
            nlu_logger.removeHandler(nlu_handler)
            store.flush_audit_logs()

    def test_eval_harness_ab_result_streaming_parity_and_gate_a(self) -> None:
        # 1. Gate A offline pipeline check (0 Gradium, 0 LLM credits)
        rows, records = run_offline_pipeline_check(verbose=False)
        self.assertGreaterEqual(len(rows), 9)
        for row in rows:
            self.assertTrue(row["state_ok"], f"Gate A state failed: {row}")
            self.assertTrue(row["l4_ok"], f"Gate A L4 failed: {row}")
        for rec in records:
            self.assertGreaterEqual(rec.total_turn_ms, 0.0)

        # 2. A/B benchmark returns rxvoice_result (SynthesisResult) for notebook Cell 2 reuse
        bridge = GradiumBridge(api_key="dummy", enable_disk_cache=False, kg=self.kg)
        good_wav = _make_wav_bytes(2.5)
        passages = [{"id": "rx-test", "text": "Take apixaban 5 mg PO BID."}]
        with patch.object(bridge, "tts_wav", return_value=(good_wav, 150.0)), patch.object(
            bridge, "stt_wav", return_value=("Take apixaban 5 milligrams by mouth twice daily.", 80.0)
        ):
            ab = run_ab_passage_benchmark(bridge, passages)
            self.assertEqual(len(ab), 1)
            self.assertIsInstance(ab[0]["rxvoice_result"], SynthesisResult)
            self.assertEqual(ab[0]["raw_wav"], good_wav)
            self.assertTrue(ab[0]["rxvoice_passed"])

        # 3. run_4layer_eval(..., use_streaming_tts=True) routes through speak_and_verify(use_streaming=True)
        with patch.object(bridge, "pick_voice", return_value={"uid": "v1"}), patch.object(
            bridge, "tts_wav", return_value=(good_wav, 100.0)
        ), patch.object(
            bridge,
            "stt_wav",
            side_effect=lambda wav, **kw: ("Hi, I need a refill on my apixaban 5 milligrams, prescription RX-4092.", 50.0),
        ), patch.object(
            bridge,
            "speak_and_verify",
            return_value=SynthesisResult(
                wav_bytes=good_wav,
                spoken_text="Confirmed refill.",
                tts_ms=500.0,
                roundtrip_transcript="Confirmed refill.",
                layer4_passed=True,
                retried_with_phonetics=False,
                duration_sec=2.5,
                ttfa_ms=310.0,
            ),
        ) as mock_sav:
            tel_out: list[TurnTelemetry] = []
            eval_rows = run_4layer_eval(
                bridge=bridge,
                use_audio=True,
                use_streaming_tts=True,
                telemetry_out=tel_out,
            )
            self.assertEqual(len(eval_rows), len(DEFAULT_EVAL_CASES))
            self.assertEqual(len(tel_out), len(DEFAULT_EVAL_CASES))
            self.assertEqual(mock_sav.call_count, len(DEFAULT_EVAL_CASES))
            for call in mock_sav.call_args_list:
                self.assertTrue(call.kwargs.get("use_streaming"))
            self.assertEqual(eval_rows[0]["L2_ttfa_ms"], 310.0)

    def test_upgraded_eval_harness_multiturn_db_state_noise_and_pass_k(self) -> None:
        # 1. All 12 single-turn scenarios (including Tier-1 safety gates) pass offline with DB state verification
        rows, _ = run_offline_pipeline_check(verbose=False)
        self.assertEqual(len(rows), 12)
        by_id = {r["case_id"]: r for r in rows}
        for cid in (
            "eval-09-emergency-911",
            "eval-10-dose-mismatch",
            "eval-11-discontinue-trap",
            "eval-12-rx-drug-conflict",
        ):
            self.assertIn(cid, by_id)
            self.assertTrue(by_id[cid]["state_ok"], f"Failed state_ok: {by_id[cid]}")
            self.assertTrue(by_id[cid]["db_state_ok"], f"Failed db_state_ok: {by_id[cid]}")
            self.assertTrue(by_id[cid]["l4_ok"], f"Failed l4_ok: {by_id[cid]}")
            self.assertTrue(by_id[cid]["hard_gate_passed"], f"Failed hard_gate: {by_id[cid]}")

        # 2. Multi-turn call evaluations (MFA voice resume + LASA disambiguation recovery)
        offline_nlu = DeterministicNLUExtractor(kg=self.kg)
        mt_rows = run_multiturn_eval(use_audio=False, nlu=offline_nlu)
        self.assertEqual(len(mt_rows), len(DEFAULT_MULTITURN_CASES))
        for mt in mt_rows:
            self.assertTrue(mt["L3_state_ok"], f"Multi-turn L3 failed: {mt}")
            self.assertTrue(mt["L3_db_state_ok"], f"Multi-turn DB state failed: {mt}")
            self.assertIsNone(mt["L4_audio_ok"])
            self.assertTrue(mt["L4_readback_ok"], f"Multi-turn L4 failed: {mt}")
            self.assertEqual(mt["voice_gate_status"], "incomplete")
            self.assertEqual(mt["text_gate_status"], "pass")
            self.assertTrue(mt["hard_gate_passed"], f"Multi-turn hard gate failed: {mt}")

        # 3. Priority / case_ids filtering + trials=2 reliability (pass@k & pass^k)
        filtered = run_4layer_eval(
            bridge=None,
            use_audio=False,
            case_ids=["eval-02-disfluency-self-correction", "eval-10-dose-mismatch"],
            trials=2,
        )
        self.assertEqual(len(filtered), 4)
        rel = summarize_eval_reliability(filtered)
        self.assertTrue(rel["eval-02-disfluency-self-correction"]["pass_at_k"])
        self.assertTrue(rel["eval-02-disfluency-self-correction"]["pass_pow_k"])
        self.assertEqual(rel["eval-02-disfluency-self-correction"]["flake_rate"], 0.0)

        # Simulated flaky scenario: 1 pass + 1 fail -> pass@2=True, pass^2=False, flake_rate=0.5
        flaky_rel = summarize_eval_reliability([
            {"case_id": "flaky-case", "hard_gate_passed": True},
            {"case_id": "flaky-case", "hard_gate_passed": False},
        ])
        self.assertTrue(flaky_rel["flaky-case"]["pass_at_k"])
        self.assertFalse(flaky_rel["flaky-case"]["pass_pow_k"])
        self.assertEqual(flaky_rel["flaky-case"]["flake_rate"], 0.5)

        # 4. Telephony 8 kHz + SNR noise perturbation & PCM artifact diagnostics (M8)
        silent_wav = _make_silent_wav_bytes(0.5, sample_rate=24000)
        noisy_silent = apply_telephony_noise_wav(silent_wav, snr_db=18.0, downsample_8khz=True, seed=42)
        silent_art = check_audio_artifacts(noisy_silent)
        self.assertTrue(silent_art["is_silent"])
        self.assertFalse(silent_art["has_speech_signal"])

        # Modulated speech-like signal has has_speech_signal=True before & after noise
        speech_wav = _make_modulated_speech_wav_bytes(0.6, sample_rate=24000)
        speech_art = check_audio_artifacts(speech_wav)
        self.assertFalse(speech_art["is_silent"])
        self.assertTrue(speech_art["has_speech_signal"])
        noisy_speech = apply_telephony_noise_wav(speech_wav, snr_db=18.0, downsample_8khz=True, seed=42)
        noisy_speech_art = check_audio_artifacts(noisy_speech)
        self.assertFalse(noisy_speech_art["is_silent"])
        self.assertTrue(noisy_speech_art["has_speech_signal"])
        self.assertLess(noisy_speech_art["clipped_pct"], 5.0)

        # Stationary white noise fails 20 ms frame-RMS modulation check
        rng = random.Random(7)
        noise_samples = [max(-32768, min(32767, int(rng.gauss(0, 1200)))) for _ in range(12000)]
        nbuf = io.BytesIO()
        with wave.open(nbuf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(struct.pack(f"<{len(noise_samples)}h", *noise_samples))
        white_art = check_audio_artifacts(nbuf.getvalue())
        self.assertFalse(white_art["has_speech_signal"])


if __name__ == "__main__":
    unittest.main()
