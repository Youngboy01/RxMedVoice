"""
tests/test_nlu_extractor.py
Comprehensive offline unit tests for rxvoice/nlu_extractor.py (0 live API calls).
Covers:
- NVIDIA NIM primary payload, headers, timeout, keep-alive pooling, zero-PHI contract
- NIM -> Gemini failover (HTTP 429, Timeout, 5xx, invalid JSON, circuit OPEN)
- Gemini -> Deterministic failover & offline no-key mode
- Thread-safe 3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED/OPEN)
- Zero-PHI structured logging via rxvoice.nlu
- Deterministic post-validator hallucination blocking & LASA verbatim preservation
- Hardened deterministic NLU bug fixes (Bugs #2, #3, #8, #9, #11a)
"""

import json
import logging
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.knowledge_graph import PharmacyKG
from rxvoice.nlu_extractor import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DeterministicNLUExtractor,
    HybridNLUExtractor,
    NLUFrame,
    NeuralNLUExtractor,
    StrengthSpec,
    _ProviderCircuitBreaker,
    clean_disfluencies,
    detect_intent,
    extract_requested_strength,
    extract_rx_id,
    post_validate_nlu_frame,
    resolve_drugs,
)


def _mock_openai_response(frame_dict: dict, status_code: int = 200, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(frame_dict),
                }
            }
        ]
    }
    return resp


def _mock_error_response(status_code: int, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = {"error": {"message": f"HTTP {status_code}"}}
    return resp


class _ManualClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ListLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class TestDeterministicBugFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = PharmacyKG.load()
        cls.det = DeterministicNLUExtractor(kg=cls.kg)

    def test_bug2_extract_requested_strength(self):
        self.assertEqual(
            extract_requested_strength("Please refill my apixaban 2.5 mg"),
            StrengthSpec(2.5, "mg"),
        )
        self.assertEqual(
            extract_requested_strength("Refill metformin 500 milligrams please"),
            StrengthSpec(500.0, "mg"),
        )
        self.assertEqual(
            extract_requested_strength("I need .5 mg tablets"),
            StrengthSpec(0.5, "mg"),
        )
        self.assertEqual(
            extract_requested_strength("levothyroxine 25 micrograms"),
            StrengthSpec(25.0, "mcg"),
        )
        self.assertEqual(
            extract_requested_strength("potassium chloride 10 mEq"),
            StrengthSpec(10.0, "meq"),
        )
        self.assertEqual(
            extract_requested_strength("vitamin d 1000 IU"),
            StrengthSpec(1000.0, "iu"),
        )
        self.assertEqual(
            extract_requested_strength("hydrocortisone 0.1% cream"),
            StrengthSpec(0.1, "%"),
        )
        self.assertEqual(
            extract_requested_strength("refill apixaban5mg"),
            StrengthSpec(5.0, "mg"),
        )
        # Non-dose text must not false-match "g" in "good"
        self.assertIsNone(extract_requested_strength("I have 5 good reasons"))

        frame = self.det.extract("Please refill my apixaban 2.5 mg")
        self.assertEqual(frame.requested_strength, StrengthSpec(2.5, "mg"))
        self.assertEqual(frame.intent, "refill")
        self.assertEqual(frame.source, "deterministic")

    def test_bug3_no_bare_rx_id_refill_and_explicit_intents(self):
        # Bare rx_id must NEVER default to "refill"
        self.assertEqual(detect_intent("RX-4092"), "unknown")
        self.assertEqual(detect_intent("prescription RX-4092"), "unknown")

        # Discontinue / stop
        for phrase in (
            "My doctor discontinued prescription RX-4092",
            "Please stop RX-4092",
            "I no longer take RX-4092",
            "My doctor took me off lisinopril",
        ):
            self.assertEqual(detect_intent(phrase), "discontinue_or_stop", msg=phrase)
            self.assertNotEqual(detect_intent(phrase), "refill")

        # Transfer
        self.assertEqual(detect_intent("Transfer RX-4092 to Walgreens"), "transfer")
        self.assertEqual(detect_intent("Please transfer my prescription to CVS"), "transfer")

        # Complaint
        self.assertEqual(detect_intent("Complain about RX-4092"), "complaint")
        self.assertEqual(detect_intent("You gave me the wrong pills in RX-4092"), "complaint")
        self.assertEqual(detect_intent("My bottle had missing pills"), "complaint")

        # Handoff (must not collide with prescription transfer)
        frame_handoff = self.det.extract("Transfer me to a pharmacist please")
        self.assertEqual(frame_handoff.intent, "handoff")
        self.assertTrue(frame_handoff.handoff_requested)

        # Interaction query vs dosage_info
        frame_ddi = self.det.extract("Can I take apixaban with ibuprofen?")
        self.assertEqual(frame_ddi.intent, "interaction_query")
        self.assertEqual(frame_ddi.target_drugs, ["apixaban"])
        self.assertEqual(frame_ddi.co_drugs_asked, ["ibuprofen"])

        self.assertEqual(detect_intent("Should I take metformin with food?"), "dosage_info")

    def test_bug8_clean_disfluencies_preserves_negation_and_drugs(self):
        cleaned_make_it = clean_disfluencies("I will not make it to pick up my apixaban today")
        self.assertIn("I will not", cleaned_make_it)
        self.assertIn("apixaban", cleaned_make_it.lower())

        cleaned_actually = clean_disfluencies("My apixaban, actually, is making me feel dizzy")
        self.assertIn("apixaban", cleaned_actually.lower())
        self.assertIn("dizzy", cleaned_actually.lower())

        # True self-repairs must still work
        self.assertEqual(
            clean_disfluencies("uh, hydralazine? wait no, hydroxyzine").lower(),
            "hydroxyzine",
        )
        repaired_make_it = clean_disfluencies("refill metformin, no, make it apixaban").lower()
        self.assertIn("apixaban", repaired_make_it)
        self.assertNotIn("metformin", repaired_make_it)

        repaired_actually = clean_disfluencies("refill metformin, actually, refill apixaban").lower()
        self.assertEqual(repaired_actually, "refill apixaban")

    def test_bug9_compound_spoken_rx_ids(self):
        self.assertEqual(extract_rx_id("Refill my prescription RX forty ninety-two"), "RX-4092")
        self.assertEqual(extract_rx_id("Check RX sixty-two oh two"), "RX-6202")
        self.assertEqual(extract_rx_id("Refill RX fifteen twenty-three"), "RX-1523")
        # Real Gradium STT comma-spaced prefixes & digit groups
        self.assertEqual(
            extract_rx_id("yeah. can I get a refill for my blood thinner? prescription R, X dash 4092, please."),
            "RX-4092",
        )
        self.assertEqual(extract_rx_id("prescription R, X-4, 092."), "RX-4092")
        self.assertEqual(extract_rx_id("Please refill my hydralacine. prescription R, X-5, 101."), "RX-5101")
        self.assertEqual(extract_rx_id("Check MED-7, 319 please."), "MED-7319")
        self.assertEqual(
            extract_rx_id("prescription R, X-4, 092.", patient_rx_ids=["RX-4092"]),
            "RX-4092",
        )
        self.assertEqual(extract_rx_id("prescription our ex four oh nine two"), "RX-4092")

    def test_bug11a_resolve_drugs_no_english_phrase_fusion(self):
        frame = self.det.extract("I want to meet for mint tea")
        self.assertEqual(frame.target_drugs, [])

        # Real ASR syllable splits still resolve
        best, all_drugs = resolve_drugs(
            "refill my a pix a ban please",
            self.kg.all_known_drugs(),
            brand_to_generic=self.kg.brand_to_drug,
        )
        self.assertEqual(best, "apixaban")
        self.assertIn("apixaban", all_drugs)


class TestCircuitBreaker(unittest.TestCase):
    def test_immediate_429_trip_with_retry_after_and_half_open_recovery(self):
        clock = _ManualClock(100.0)
        cb = _ProviderCircuitBreaker(failure_threshold=3, default_cooldown_sec=30.0, clock=clock)

        self.assertEqual(cb.allow_request(), (True, "CLOSED"))
        # Single HTTP 429 trips OPEN immediately respecting Retry-After=12s
        state = cb.record_failure(http_status=429, retry_after_sec=12.0)
        self.assertEqual(state, "OPEN")
        self.assertEqual(cb.allow_request(), (False, "OPEN"))

        clock.advance(11.9)
        self.assertEqual(cb.allow_request(), (False, "OPEN"))

        # After 12s -> HALF_OPEN allows exactly 1 probe
        clock.advance(0.2)
        self.assertEqual(cb.allow_request(), (True, "HALF_OPEN"))
        # Concurrent 2nd request blocked while probe is in flight
        self.assertEqual(cb.allow_request(), (False, "HALF_OPEN"))

        # Probe succeeds -> resets to CLOSED
        self.assertEqual(cb.record_success(), "CLOSED")
        self.assertEqual(cb.allow_request(), (True, "CLOSED"))

    def test_three_consecutive_failures_trip_open_and_failed_probe_reopens(self):
        clock = _ManualClock(500.0)
        cb = _ProviderCircuitBreaker(failure_threshold=3, default_cooldown_sec=30.0, clock=clock)

        # Failures 1 & 2 stay CLOSED
        self.assertEqual(cb.record_failure(http_status=503), "CLOSED")
        self.assertEqual(cb.record_failure(http_status=None), "CLOSED")
        self.assertEqual(cb.allow_request(), (True, "CLOSED"))

        # 3rd consecutive failure trips OPEN for 30s
        self.assertEqual(cb.record_failure(http_status=500), "OPEN")
        self.assertEqual(cb.allow_request(), (False, "OPEN"))

        # Cooldown expires -> HALF_OPEN probe fails -> re-trips OPEN for another 30s
        clock.advance(30.1)
        self.assertEqual(cb.allow_request(), (True, "HALF_OPEN"))
        self.assertEqual(cb.record_failure(http_status=502), "OPEN")
        self.assertEqual(cb.allow_request(), (False, "OPEN"))

        clock.advance(29.0)
        self.assertEqual(cb.allow_request(), (False, "OPEN"))
        clock.advance(1.5)
        self.assertEqual(cb.allow_request(), (True, "HALF_OPEN"))


class TestNeuralCascadeAndLogging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = PharmacyKG.load()

    def setUp(self):
        self.logger = logging.getLogger("rxvoice.nlu")
        self.handler = _ListLogHandler()
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.DEBUG)

    def tearDown(self):
        self.logger.removeHandler(self.handler)

    def _valid_frame_payload(self, **overrides) -> dict:
        base = {
            "cleaned_text": "Refill my apixaban 2.5 mg RX-4092",
            "intent": "refill",
            "emergency_signal": False,
            "handoff_requested": False,
            "rx_id": "RX-4092",
            "target_drugs": ["apixaban"],
            "negated_drugs": [],
            "co_drugs_asked": [],
            "requested_strength": {"value": 2.5, "unit": "mg"},
            "layman_symptom_or_class": None,
            "confidence": 0.96,
        }
        base.update(overrides)
        return base

    @patch("requests.Session.post")
    def test_gemini_primary_success_payload_and_zero_phi(self, mock_post):
        mock_post.return_value = _mock_openai_response(self._valid_frame_payload())
        neural = NeuralNLUExtractor(
            nvidia_api_key="nv-test-key",
            gemini_api_key="gm-test-key",
        )
        hybrid = HybridNLUExtractor(kg=self.kg, neural=neural)

        frame = hybrid.extract(
            "Refill my apixaban 2.5 mg RX-4092",
            prior_intent="status",
            patient_rx_ids=["RX-4092"],
        )

        self.assertEqual(frame.source, "gemini")
        self.assertEqual(frame.intent, "refill")
        self.assertEqual(frame.rx_id, "RX-4092")
        self.assertEqual(frame.target_drugs, ["apixaban"])
        self.assertEqual(frame.requested_strength, StrengthSpec(2.5, "mg"))
        self.assertEqual(mock_post.call_count, 1)

        args, kwargs = mock_post.call_args
        self.assertIn("generativelanguage.googleapis.com/v1beta/openai/chat/completions", args[0])
        self.assertEqual(kwargs["timeout"], (0.4, 1.8))
        payload = kwargs["json"]
        self.assertEqual(payload["model"], DEFAULT_GEMINI_MODEL)
        self.assertEqual(payload["max_tokens"], 384)
        self.assertEqual(payload["reasoning_effort"], "minimal")
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertIs(payload["response_format"]["json_schema"]["strict"], True)

        # Verify zero PHI: only raw_transcript and optional prior_intent sent
        user_msg = payload["messages"][1]["content"]
        self.assertEqual(user_msg, "Transcript: Refill my apixaban 2.5 mg RX-4092\nPrior intent: status")
        self.assertNotIn("patient_id", user_msg)
        self.assertNotIn("dob", user_msg.lower())
        self.assertNotIn("allerg", user_msg.lower())

    @patch("requests.Session.post")
    def test_gemini_429_failover_to_nim_and_circuit_bypass(self, mock_post):
        clock = _ManualClock(200.0)
        nim_ok = _mock_openai_response(self._valid_frame_payload())
        mock_post.side_effect = [
            _mock_error_response(429, headers={"Retry-After": "45"}),
            nim_ok,
            nim_ok,
        ]
        neural = NeuralNLUExtractor(
            nvidia_api_key="nv-test-key",
            gemini_api_key="gm-test-key",
            clock=clock,
        )
        hybrid = HybridNLUExtractor(kg=self.kg, neural=neural)

        # Turn 1: Gemini 429 -> immediately trips Gemini OPEN -> cascades to NVIDIA NIM
        frame1 = hybrid.extract("Refill my apixaban 2.5 mg RX-4092")
        self.assertEqual(frame1.source, "nvidia_nim")
        self.assertEqual(mock_post.call_count, 2)

        # Verify NVIDIA NIM fallback payload
        nim_args, nim_kwargs = mock_post.call_args_list[1]
        self.assertIn("integrate.api.nvidia.com/v1/chat/completions", nim_args[0])
        self.assertEqual(nim_kwargs["json"]["model"], DEFAULT_NVIDIA_MODEL)
        self.assertEqual(nim_kwargs["json"]["max_tokens"], 384)
        self.assertIs(nim_kwargs["json"]["stream"], False)
        self.assertEqual(nim_kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(nim_kwargs["timeout"], (0.4, 1.8))

        # Turn 2: Gemini circuit is OPEN -> Gemini skipped (0 HTTP calls to Gemini), NIM still tried
        frame2 = hybrid.extract("Refill my apixaban 2.5 mg RX-4092")
        self.assertEqual(frame2.source, "nvidia_nim")
        self.assertEqual(mock_post.call_count, 3)

        # Verify zero-PHI structured warning logs emitted for both 429 and circuit_open
        self.assertEqual(len(self.handler.records), 2)
        rec1, rec2 = self.handler.records
        self.assertEqual(rec1.levelno, logging.WARNING)
        self.assertEqual(rec1.provider, "gemini")
        self.assertEqual(rec1.model, DEFAULT_GEMINI_MODEL)
        self.assertEqual(rec1.error_type, "rate_limited")
        self.assertEqual(rec1.http_status, 429)
        self.assertEqual(rec1.circuit_state, "OPEN")
        self.assertEqual(rec1.fallback_to, "nvidia_nim")

        self.assertEqual(rec2.error_type, "circuit_open")
        self.assertEqual(rec2.circuit_state, "OPEN")
        self.assertEqual(rec2.fallback_to, "nvidia_nim")

        # Zero PHI in formatted log messages
        for rec in self.handler.records:
            msg = rec.getMessage()
            self.assertNotIn("RX-4092", msg)
            self.assertNotIn("apixaban", msg)

    @patch("requests.Session.post")
    def test_gemini_timeout_failover_to_nim_then_deterministic(self, mock_post):
        mock_post.side_effect = [
            requests.Timeout("Gemini timed out"),
            requests.Timeout("NIM timed out"),
        ]
        neural = NeuralNLUExtractor(
            nvidia_api_key="nv-test-key",
            gemini_api_key="gm-test-key",
        )
        hybrid = HybridNLUExtractor(kg=self.kg, neural=neural)

        frame = hybrid.extract("Please refill my apixaban 2.5 mg RX forty ninety-two")
        self.assertEqual(frame.source, "deterministic")
        self.assertEqual(frame.intent, "refill")
        self.assertEqual(frame.rx_id, "RX-4092")
        self.assertEqual(frame.requested_strength, StrengthSpec(2.5, "mg"))
        self.assertEqual(mock_post.call_count, 2)

        # Verify both failures logged with zero PHI
        self.assertEqual(len(self.handler.records), 2)
        self.assertEqual(self.handler.records[0].provider, "gemini")
        self.assertEqual(self.handler.records[0].error_type, "timeout")
        self.assertEqual(self.handler.records[0].fallback_to, "nvidia_nim")
        self.assertEqual(self.handler.records[1].provider, "nvidia_nim")
        self.assertEqual(self.handler.records[1].error_type, "timeout")
        self.assertEqual(self.handler.records[1].fallback_to, "deterministic")

    @patch("requests.Session.post")
    def test_offline_no_keys_makes_zero_http_calls(self, mock_post):
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
            hybrid = HybridNLUExtractor(kg=self.kg)
            frame = hybrid.extract("Transfer RX-4092 to Walgreens")
        mock_post.assert_not_called()
        self.assertEqual(frame.source, "deterministic")
        self.assertEqual(frame.intent, "transfer")
        self.assertEqual(frame.rx_id, "RX-4092")

    @patch("requests.Session.post")
    def test_invalid_json_falls_back_cleanly(self, mock_post):
        bad_resp = MagicMock()
        bad_resp.status_code = 200
        bad_resp.headers = {}
        bad_resp.json.return_value = {"choices": [{"message": {"content": "NOT JSON {{"}}]}
        mock_post.side_effect = [
            bad_resp,
            _mock_openai_response(self._valid_frame_payload()),
        ]
        neural = NeuralNLUExtractor(
            nvidia_api_key="nv-test-key",
            gemini_api_key="gm-test-key",
        )
        hybrid = HybridNLUExtractor(kg=self.kg, neural=neural)
        frame = hybrid.extract("Refill my apixaban 2.5 mg RX-4092")
        self.assertEqual(frame.source, "nvidia_nim")
        self.assertEqual(self.handler.records[0].error_type, "invalid_json")

    def test_per_thread_session_keep_alive_isolation(self):
        neural = NeuralNLUExtractor(nvidia_api_key="nv-test-key", gemini_api_key="")
        s_main_1 = neural._get_session()
        s_main_2 = neural._get_session()
        self.assertIs(s_main_1, s_main_2)

        worker_sessions: list[requests.Session] = []

        def _worker():
            worker_sessions.append(neural._get_session())

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        self.assertEqual(len(worker_sessions), 1)
        self.assertIsNot(s_main_1, worker_sessions[0])


class TestPostValidatorHallucinationBlocking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = PharmacyKG.load()

    def test_strips_hallucinated_rx_id_and_fills_missed_rx_id(self):
        # Hallucinated RX-9999 when caller never said it -> stripped to None
        hallucinated = NLUFrame(
            cleaned_text="Refill my apixaban",
            intent="refill",
            rx_id="RX-9999",
            target_drugs=["apixaban"],
            source="nvidia_nim",
        )
        validated = post_validate_nlu_frame(hallucinated, "Refill my apixaban", kg=self.kg)
        self.assertIsNone(validated.rx_id)

        # Missed RX-4092 when caller said "RX forty ninety-two" -> filled
        missed = NLUFrame(
            cleaned_text="Refill RX forty ninety-two",
            intent="refill",
            rx_id=None,
            target_drugs=[],
            source="nvidia_nim",
        )
        validated2 = post_validate_nlu_frame(missed, "Refill RX forty ninety-two", kg=self.kg)
        self.assertEqual(validated2.rx_id, "RX-4092")

    def test_restores_dropped_or_corrupted_decimal_strength(self):
        corrupted = NLUFrame(
            cleaned_text="Refill my apixaban 2.5 mg",
            intent="refill",
            target_drugs=["apixaban"],
            requested_strength=StrengthSpec(25.0, "mg"),  # LLM dropped decimal
            source="nvidia_nim",
        )
        validated = post_validate_nlu_frame(corrupted, "Refill my apixaban 2.5 mg", kg=self.kg)
        self.assertEqual(validated.requested_strength, StrengthSpec(2.5, "mg"))

        dropped = NLUFrame(
            cleaned_text="Refill metformin 500 milligrams",
            intent="refill",
            target_drugs=["metformin"],
            requested_strength=None,
            source="gemini",
        )
        validated2 = post_validate_nlu_frame(dropped, "Refill metformin 500 milligrams", kg=self.kg)
        self.assertEqual(validated2.requested_strength, StrengthSpec(500.0, "mg"))

    def test_blocks_hallucinated_drugs_and_preserves_lasa_verbatim(self):
        # Hallucinated drug "warfarin" not in transcript -> dropped
        hallucinated = NLUFrame(
            cleaned_text="Refill my apixaban",
            intent="refill",
            target_drugs=["apixaban", "warfarin"],
            source="nvidia_nim",
        )
        validated = post_validate_nlu_frame(hallucinated, "Refill my apixaban", kg=self.kg)
        self.assertEqual(validated.target_drugs, ["apixaban"])

        # LASA auto-correction: caller said "prednisolone", LLM rewrote to "prednisone" -> restored!
        lasa_rewritten = NLUFrame(
            cleaned_text="Refill my prednisone",
            intent="refill",
            target_drugs=["prednisone"],
            source="nvidia_nim",
        )
        validated_lasa = post_validate_nlu_frame(
            lasa_rewritten, "Please refill my prednisolone", kg=self.kg
        )
        self.assertEqual(validated_lasa.target_drugs, ["prednisolone"])

    def test_enum_clamping_and_emergency_signal_preservation(self):
        raw = NLUFrame(
            cleaned_text="",
            intent="approve_immediately",  # Invalid enum -> coerced to "unknown"
            emergency_signal=True,
            confidence=1.7,
            source="nvidia_nim",
        )
        validated = post_validate_nlu_frame(
            raw, "It feels like an elephant is sitting on my chest", kg=self.kg
        )
        self.assertEqual(validated.intent, "unknown")
        self.assertTrue(validated.emergency_signal)
        self.assertEqual(validated.confidence, 1.0)
        self.assertTrue(validated.cleaned_text)

    def test_layman_context_guard_and_dose_digit_rx_id_grounding(self):
        # Allergy declaration must NOT ground a hallucinated antihistamine via layman "allergy"
        allergy_halluc = NLUFrame(
            cleaned_text="Refill my prescription, I have a penicillin allergy",
            intent="refill",
            target_drugs=["hydroxyzine"],
            source="nvidia_nim",
        )
        v_allergy = post_validate_nlu_frame(
            allergy_halluc, "Refill my prescription, I have a penicillin allergy", kg=self.kg
        )
        self.assertEqual(v_allergy.target_drugs, [])

        # Genuine allergy medicine request SHOULD still ground via layman guard
        allergy_valid = NLUFrame(
            cleaned_text="Refill my allergy medicine",
            intent="refill",
            target_drugs=["hydroxyzine"],
            source="nvidia_nim",
        )
        v_valid = post_validate_nlu_frame(
            allergy_valid, "Refill my allergy medicine", kg=self.kg
        )
        self.assertEqual(v_valid.target_drugs, ["hydroxyzine"])

        # Pain symptom declaration must NOT ground an NSAID via layman "pain"
        pain_halluc = NLUFrame(
            cleaned_text="I have chest pain",
            intent="refill",
            target_drugs=["ibuprofen"],
            source="nvidia_nim",
        )
        v_pain = post_validate_nlu_frame(pain_halluc, "I have chest pain", kg=self.kg)
        self.assertEqual(v_pain.target_drugs, [])

        # Hallucinated RX-ID matching dosage digits ("500 mg") must be stripped
        dose_rx = NLUFrame(
            cleaned_text="Refill my metformin 500 mg",
            intent="refill",
            rx_id="RX-500",
            target_drugs=["metformin"],
            source="nvidia_nim",
        )
        v_dose_rx = post_validate_nlu_frame(
            dose_rx, "Refill my metformin 500 mg", kg=self.kg
        )
        self.assertIsNone(v_dose_rx.rx_id)

        # Partial digit substring ("RX-409" inside "4092") must be stripped
        partial_rx = NLUFrame(
            cleaned_text="Refill prescription 4092",
            intent="refill",
            rx_id="RX-409",
            source="nvidia_nim",
        )
        v_partial = post_validate_nlu_frame(
            partial_rx, "Refill prescription 4092", kg=self.kg
        )
        self.assertIsNone(v_partial.rx_id)

        # Real RX-ID alongside dosage digits must be preserved
        real_rx = NLUFrame(
            cleaned_text="Refill my metformin 500 mg, RX-5002",
            intent="refill",
            rx_id="RX-5002",
            target_drugs=["metformin"],
            source="nvidia_nim",
        )
        v_real = post_validate_nlu_frame(
            real_rx, "Refill my metformin 500 mg, RX-5002", kg=self.kg
        )
        self.assertEqual(v_real.rx_id, "RX-5002")


if __name__ == "__main__":
    unittest.main()
