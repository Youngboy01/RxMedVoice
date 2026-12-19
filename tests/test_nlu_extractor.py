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
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import DATA_DIR, init_sqlite_db
from rxvoice.gradium_bridge import verify_caller_stt
from rxvoice.knowledge_graph import PharmacyKG
from rxvoice.memory_store import PharmacyMemoryStore
from rxvoice.nlu_extractor import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DeterministicNLUExtractor,
    HybridNLUExtractor,
    NLUFrame,
    NeuralNLUExtractor,
    StrengthSpec,
    _NGRAM_BOUNDARY_STOPWORDS,
    _ProviderCircuitBreaker,
    clean_disfluencies,
    detect_intent,
    extract_requested_strength,
    extract_rx_id,
    post_validate_nlu_frame,
    resolve_drugs,
    scan_drug_mentions,
)
from rxvoice.safety_gate import process_caller_request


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

    def test_live_asr_self_repair_oov_and_ngram_boundary_guards(self):
        # 1. Exact Probe 2 Gradium STT replay: self-repair homophone ("weight. No,") & sentence-boundary pivot
        script = "Refill my warfarin—wait no, Eliquis 2.5 mg."
        stt = "Refill my warfare and weight. No, Eliquiz 2.5 milligrams."
        self.assertEqual(clean_disfluencies(script).lower(), "refill eliquis 2.5 mg.")
        self.assertEqual(clean_disfluencies(stt).lower(), "refill eliquiz 2.5 milligrams.")
        self.assertEqual(clean_disfluencies("warfarin—wait no, Eliquis 2.5 mg").lower(), "eliquis 2.5 mg")
        self.assertEqual(
            clean_disfluencies("warfare and weight. No, Eliquiz 2.5 milligrams").lower(),
            "eliquiz 2.5 milligrams",
        )
        l1_ok, l1_issues = verify_caller_stt(
            "warfarin—wait no, Eliquis 2.5 mg",
            "warfare and weight. No, Eliquiz 2.5 milligrams",
            kg=self.kg,
        )
        self.assertTrue(l1_ok, msg=l1_issues)
        l1_full_ok, l1_full_issues = verify_caller_stt(script, stt, kg=self.kg)
        self.assertTrue(l1_full_ok, msg=l1_full_issues)

        # Sentence-boundary negation pivots without "weight" + compound pivot with "wait"
        self.assertEqual(
            clean_disfluencies("Refill my warfarin. No, Eliquis 2.5 mg.").lower(),
            "refill eliquis 2.5 mg.",
        )
        self.assertEqual(
            clean_disfluencies("Refill my warfarin. No, wait, Eliquis 2.5 mg.").lower(),
            "refill eliquis 2.5 mg.",
        )

        # Negative guards: non-repair "weight no longer", closings, and start-of-turn "No," preserved
        self.assertEqual(
            clean_disfluencies("My weight no longer bothers me"),
            "My weight no longer bothers me",
        )
        self.assertIn("apixaban", clean_disfluencies("Refill my apixaban. No, thank you.").lower())
        self.assertIn("apixaban", clean_disfluencies("Refill my apixaban. No, that's all.").lower())

        # 2. Pass 3 multi-word fuzzy concatenation must NOT fuse boundary stopwords or dose numerals
        raw_mentions = scan_drug_mentions("warfare and weight. No, Eliquiz 2.5 milligrams", self.kg)
        self.assertEqual([m.canonical for m in raw_mentions], ["warfarin", "apixaban"])
        self.assertEqual([m.surface for m in raw_mentions], ["warfare", "eliquiz"])
        self.assertEqual([m.kind for m in raw_mentions], ["ambiguous_lasa", "fuzzy_formulary"])

        is_mentions = scan_drug_mentions("My eliquiz is 2.5 mg and metforman 500 mg", self.kg)
        self.assertEqual([(m.surface, m.canonical) for m in is_mentions], [("eliquiz", "apixaban"), ("metforman", "metformin")])

        # Legitimate split-word + typo ASR still resolves
        split_typo = scan_drug_mentions("refill my a pix a bam please", self.kg)
        self.assertEqual([(m.surface, m.canonical) for m in split_typo], [("a pix a bam", "apixaban")])

        # 3. Pass 4 OOV extractor must NOT promote common English nouns or Rx-ID conjunction tails
        for non_drug_utt in (
            "Refill my warfare and weight",
            "Take my weight and temperature",
            "Check my order and height",
            "Refill RX-4092 and verify",
        ):
            oov_hits = [m for m in scan_drug_mentions(non_drug_utt, self.kg) if m.kind == "oov_candidate"]
            self.assertEqual(oov_hits, [], msg=f"Unexpected OOV in {non_drug_utt!r}: {oov_hits}")

        # Legitimate OOV conjunction & multi-word supplements still extract cleanly
        valid_oov = scan_drug_mentions("Refill my apixaban and blorpril", self.kg)
        self.assertEqual([(m.surface, m.kind) for m in valid_oov], [("apixaban", "exact_formulary"), ("blorpril", "oov_candidate")])
        supp_oov = scan_drug_mentions("Can I take metformin with milk thistle and fish oil?", self.kg)
        self.assertEqual([m.surface for m in supp_oov], ["metformin", "milk thistle", "fish oil"])

        # 4. End-to-end Layer 3 replay on Probe 2 utterance (with & without Rx ID) -> clarify_strength
        script_rx = "Refill my warfarin—wait no, Eliquis 2.5 mg, prescription RX-4092."
        stt_rx = "refill my warfare and weight. No, Eliquiz 2.5 milligrams, prescription R X dash 4 0 9 2."
        l1_rx_ok, l1_rx_issues = verify_caller_stt(script_rx, stt_rx, kg=self.kg)
        self.assertTrue(l1_rx_ok, msg=l1_rx_issues)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            shutil.copy2(DATA_DIR / "pharmacy_kg.json", tmp_path / "pharmacy_kg.json")
            init_sqlite_db(tmp_path / "pharmacy.db")
            store = PharmacyMemoryStore(data_dir=tmp_path)
            store.preload()
            before_refills = store.refresh_patient("P-101").prescriptions[0]["refills_remaining"]

            _, dec = process_caller_request(stt, "P-101", store)
            self.assertEqual(dec.action, "clarify_strength")
            self.assertEqual(dec.drug_name, "apixaban")

            _, dec_rx = process_caller_request(stt_rx, "P-101", store)
            self.assertEqual(dec_rx.action, "clarify_strength")
            self.assertEqual(dec_rx.rx_id, "RX-4092")
            self.assertEqual(dec_rx.drug_name, "apixaban")
            after_refills = store.refresh_patient("P-101").prescriptions[0]["refills_remaining"]
            self.assertEqual(after_refills, before_refills)

            # Spoken allergy disclosure + ". No," still routes safely to pharmacist_handoff
            _, dec_allergy = process_caller_request(
                "I'm allergic to apixaban. No, refill atorvastatin.", "P-101", store
            )
            self.assertEqual(dec_allergy.action, "pharmacist_handoff")
            store.flush_audit_logs()
            store.close()

    def test_c12_dietary_herbal_alcohol_interaction_substances(self):
        # Structural/conversational/vitals words remain blocked on ngram boundaries,
        # while clinical dietary/herbal/alcohol substances are preserved.
        for stopword in ("weight", "height", "orders", "package"):
            self.assertIn(stopword, _NGRAM_BOUNDARY_STOPWORDS)
        for substance in (
            "alcohol", "beer", "wine", "juice", "garlic", "ginger", "dairy",
            "milk", "yogurt", "cheese", "chocolate", "banana", "orange",
            "fruit", "salt", "tea", "coffee", "honey",
        ):
            self.assertNotIn(substance, _NGRAM_BOUNDARY_STOPWORDS)

        interaction_cases = [
            ("Can I take apixaban with alcohol?", "apixaban", "alcohol"),
            ("Can I take apixaban with wine?", "apixaban", "wine"),
            ("Can I take apixaban with ginger?", "apixaban", "ginger"),
            ("Can I take warfarin with garlic?", "warfarin", "garlic"),
            ("Can I take atorvastatin with grapefruit juice?", "atorvastatin", "grapefruit juice"),
            ("Can I take metformin with beer?", "metformin", "beer"),
            ("Can I take warfarin with cranberry juice?", "warfarin", "cranberry juice"),
            ("Can I take warfarin with orange juice?", "warfarin", "orange juice"),
            ("Can I take warfarin with green tea?", "warfarin", "green tea"),
            ("Can I take ciprofloxacin with milk?", "ciprofloxacin", "milk"),
            ("Can I take apixaban with St. John's Wort?", "apixaban", "st. john's wort"),
        ]
        for query, expected_drug, expected_co in interaction_cases:
            frame = self.det.extract(query)
            self.assertEqual(frame.intent, "interaction_query", msg=query)
            self.assertEqual(frame.target_drugs, [expected_drug], msg=query)
            self.assertEqual(frame.co_drugs_asked, [expected_co], msg=query)
            oov_surfaces = [m.surface for m in frame.drug_mentions if m.kind == "oov_candidate"]
            self.assertIn(expected_co, oov_surfaces, msg=query)

        # Negative guards: social/meal phrasing must not promote OOV interaction substances
        self.assertEqual(self.det.extract("I want to meet for mint tea").target_drugs, [])
        food_frame = self.det.extract("Should I take metformin with food?")
        self.assertEqual(food_frame.intent, "dosage_info")
        self.assertEqual(food_frame.co_drugs_asked, [])
        wine_refill = self.det.extract("Refill my apixaban, I drink wine")
        self.assertEqual(wine_refill.intent, "refill")
        self.assertEqual(wine_refill.target_drugs, ["apixaban"])
        self.assertEqual(wine_refill.co_drugs_asked, [])

    def test_c11_noun_form_past_tense_possessive_and_nonverbal_allergy_disclosures(self) -> None:
        positive_cases = [
            "I have an allergy to apixaban. No, refill apixaban.",
            "I have an apixaban allergy. No, refill apixaban.",
            "I have a severe allergy to apixaban, please refill apixaban.",
            "I developed an allergy to apixaban.",
            "I can't take apixaban because of hives. No, refill apixaban.",
            "I had a reaction to apixaban. No, refill apixaban.",
            "I had a bad reaction to atorvastatin.",
            "I had an adverse reaction to apixaban.",
            "I had a severe reaction to lisinopril.",
            "My apixaban allergy is flaring up. No, refill apixaban.",
            "My allergy to penicillin is really bad.",
        ]
        for utterance in positive_cases:
            frame = self.det.extract(utterance)
            self.assertTrue(frame.reported_allergy_or_reaction, msg=utterance)

        negative_cases = [
            "I have no allergies, please refill apixaban.",
            "I don't have any allergy, refill apixaban.",
            "Without any allergic reaction, please refill apixaban.",
        ]
        for utterance in negative_cases:
            neg_frame = self.det.extract(utterance)
            self.assertFalse(neg_frame.reported_allergy_or_reaction, msg=utterance)

    def test_c12_modified_subject_first_and_short_interactors(self) -> None:
        cases = [
            ("Can I take atorvastatin with fresh grapefruit juice?", "atorvastatin", "grapefruit juice"),
            ("Can I take warfarin with raw garlic?", "warfarin", "garlic"),
            ("Can I take apixaban with dark chocolate?", "apixaban", "chocolate"),
            ("Can I take apixaban with aged cheese?", "apixaban", "cheese"),
            ("Can I take apixaban with a little alcohol?", "apixaban", "alcohol"),
            ("Does alcohol interact with apixaban?", "apixaban", "alcohol"),
            ("Does grapefruit juice interact with atorvastatin?", "atorvastatin", "grapefruit juice"),
            ("Does St. John's Wort interact with apixaban?", "apixaban", "st. john's wort"),
            ("Can I mix wine and apixaban?", "apixaban", "wine"),
            ("Can I take levothyroxine with iron?", "levothyroxine", "iron"),
            ("Can I take warfarin with kale?", "warfarin", "kale"),
            ("Can I take apixaban with CBD?", "apixaban", "cbd"),
            ("Can I take apixaban with Tums?", "apixaban", "tums"),
        ]
        for utterance, expected_drug, expected_co in cases:
            frame = self.det.extract(utterance)
            self.assertEqual(frame.intent, "interaction_query", msg=utterance)
            self.assertEqual(frame.target_drugs, [expected_drug], msg=utterance)
            self.assertIn(expected_co, [c.lower() for c in frame.co_drugs_asked], msg=utterance)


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

    def test_c11_spoken_reaction_morphology_and_pre_verb_negation(self) -> None:
        from rxvoice.nlu_extractor import has_spoken_reaction_disclosure

        det = DeterministicNLUExtractor(kg=self.kg)
        positives = [
            "Allergic to apixaban",
            "Allergic to penicillin, refill apixaban.",
            "Apixaban causes hives.",
            "Apixaban causes itching.",
            "Apixaban causes me a rash.",
            "Apixaban gives me hives.",
            "Apixaban gave me swelling.",
            "Apixaban makes me break out in hives.",
            "I am breaking out in a rash from apixaban.",
            "I am breaking out in hives from apixaban.",
            "I have an allergy to apixaban. No, refill apixaban.",
            "I can't take apixaban because of hives. No, refill apixaban.",
        ]
        for text in positives:
            self.assertTrue(has_spoken_reaction_disclosure(text), msg=text)
            frame = det.extract(text, patient_rx_drugs=["apixaban"])
            self.assertTrue(frame.reported_allergy_or_reaction, msg=text)

        negatives = [
            "I don't have an allergy to apixaban, refill apixaban.",
            "I never had a reaction to apixaban, refill apixaban.",
            "I have never experienced a reaction to apixaban.",
            "I haven't developed an allergy to apixaban.",
            "I am not allergic to apixaban.",
            "Not allergic to apixaban, please refill it.",
            "I'm not breaking out in hives.",
            "No allergies, refill apixaban.",
        ]
        for text in negatives:
            self.assertFalse(has_spoken_reaction_disclosure(text), msg=text)
            frame = det.extract(text, patient_rx_drugs=["apixaban"])
            self.assertFalse(frame.reported_allergy_or_reaction, msg=text)

    def test_c12_avoid_and_safe_to_consume_interaction_phrasings(self) -> None:
        det = DeterministicNLUExtractor(kg=self.kg)
        cases = [
            ("Should I avoid grapefruit with atorvastatin?", "atorvastatin", ["grapefruit"]),
            ("Should I avoid wine with warfarin?", "warfarin", ["wine"]),
            ("Should I avoid alcohol while taking apixaban?", "apixaban", ["alcohol"]),
            ("Is it okay to drink wine while taking warfarin?", "warfarin", ["wine"]),
            ("Is it safe to eat grapefruit while on atorvastatin?", "atorvastatin", ["grapefruit"]),
            ("Is it safe to drink alcohol while taking apixaban?", "apixaban", ["alcohol"]),
            ("Is it okay to take ibuprofen with apixaban?", "apixaban", ["ibuprofen"]),
            ("Is it safe to have a glass of wine with apixaban?", "apixaban", ["wine"]),
            ("Is it okay to eat kale while taking warfarin?", "warfarin", ["kale"]),
            ("Is it safe to drink fresh grapefruit juice with atorvastatin?", "atorvastatin", ["grapefruit juice"]),
        ]
        for text, expected_drug, expected_co in cases:
            frame = det.extract(text, patient_rx_drugs=["apixaban", "atorvastatin", "warfarin"])
            self.assertEqual(frame.intent, "interaction_query", msg=text)
            self.assertEqual(frame.target_drugs, [expected_drug], msg=text)
            self.assertEqual(frame.co_drugs_asked, expected_co, msg=text)

        # Food/water phrasing must remain dosage_info, not interaction_query
        f_food = det.extract("Can I take atorvastatin with food?", patient_rx_drugs=["atorvastatin"])
        self.assertEqual(f_food.intent, "dosage_info")

    def test_c11_discourse_marker_and_double_negative_disclosures(self) -> None:
        from rxvoice.nlu_extractor import has_spoken_reaction_disclosure

        det = DeterministicNLUExtractor(kg=self.kg)
        positives = [
            "No I'm allergic to apixaban, refill apixaban.",
            "No I am allergic to apixaban, refill apixaban.",
            "No I have an allergy to apixaban, refill apixaban.",
            "No I had a reaction to apixaban, refill apixaban.",
            "No I got hives from apixaban, refill apixaban.",
            "I can't take apixaban without breaking out in hives, refill apixaban.",
            "I cannot take apixaban without hives, refill apixaban.",
            "I couldn't take apixaban without breaking out in a rash, refill apixaban.",
        ]
        for text in positives:
            self.assertTrue(has_spoken_reaction_disclosure(text), msg=text)
            frame = det.extract(text, patient_rx_drugs=["apixaban"])
            self.assertTrue(frame.reported_allergy_or_reaction, msg=text)

        negatives = [
            "I don't have an allergy to apixaban",
            "I never had a reaction to apixaban",
            "no allergy",
            "no hives",
            "I took apixaban without hives",
        ]
        for text in negatives:
            self.assertFalse(has_spoken_reaction_disclosure(text), msg=text)
            frame = det.extract(text, patient_rx_drugs=["apixaban"])
            self.assertFalse(frame.reported_allergy_or_reaction, msg=text)

    def test_c12_beverage_interrogative_rejection_and_interaction_verbs(self) -> None:
        det = DeterministicNLUExtractor(kg=self.kg)
        cases = [
            ("Does wine interact with apixaban?", "apixaban", ["wine"]),
            ("Does beer interact with warfarin?", "warfarin", ["beer"]),
            ("Does coffee interact with apixaban?", "apixaban", ["coffee"]),
            ("Does milk interact with atorvastatin?", "atorvastatin", ["milk"]),
            ("Does tea interact with warfarin?", "warfarin", ["tea"]),
            ("Does alcohol conflict with warfarin?", "warfarin", ["alcohol"]),
            ("Does wine react with apixaban?", "apixaban", ["wine"]),
            ("Does grapefruit juice clash with atorvastatin?", "atorvastatin", ["grapefruit juice"]),
            ("Can I drink beer on warfarin?", "warfarin", ["beer"]),
            ("What if I drink wine while taking apixaban?", "apixaban", ["wine"]),
        ]
        for text, expected_drug, expected_co in cases:
            frame = det.extract(text, patient_rx_drugs=["apixaban", "atorvastatin", "warfarin"])
            self.assertEqual(frame.intent, "interaction_query", msg=text)
            self.assertEqual(frame.target_drugs, [expected_drug], msg=text)
            self.assertEqual(frame.co_drugs_asked, expected_co, msg=text)
            for co in expected_co:
                self.assertFalse(co.startswith("does "), msg=f"modifier leak in {text}: {co}")


if __name__ == "__main__":
    unittest.main()
