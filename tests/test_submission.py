import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rxvoice.submission import PharmacyDemo, IntentOnly, ContestBudget, BudgetExceededError
from rxvoice.nlu_extractor import NLUFrame, NeuralNLUExtractor, extract_quantity_exprs, extract_requested_strength


class Submission(unittest.TestCase):
    def demo(self, patient=("P-101", "Priya Raman", "1985-04-12"), **opts):
        demo = PharmacyDemo(**opts)
        self.addCleanup(demo.close)
        if patient:
            self.assertTrue(demo.authenticate(*patient))
        return demo

    def ask(self, d, words, heard=True):
        t = d.turn(words)
        d.acknowledge(t, heard)
        return t.decision

    def test_emergency_interrupts_before_auth_and_after_offer(self):
        d = self.demo(None)
        self.assertEqual(self.ask(d, "I took too much insulin").action, "emergency_poison_control")
        self.assertNotEqual(self.ask(d, "Refill RX4092").action, "confirm_refill")
        d = self.demo()
        before = d.snapshot()
        for phrase in ("I took too much medicine", "I swallowed more than prescribed",
                       "I injected too much insulin", "I took too much Eliquis"):
            for words in (phrase + ", refill RX4092", "Refill RX4092 and " + phrase):
                self.assertEqual(self.ask(d, "Refill RX4092").action, "confirm_refill")
                self.assertEqual(self.ask(d, words).action, "emergency_poison_control")
                self.ask(d, "confirm refill")
                self.assertIsNone(d.session.active_offer)
                self.assertEqual(d.snapshot(), before)

    def test_relative_exposure_and_uncertainty(self):
        d = self.demo()
        before = d.snapshot()
        for report in ("I took more Eliquis than I was supposed to",
                       "I might have taken three extra pills this morning",
                       "I'm not sure if I had more than prescribed"):
            decision = self.ask(d, report + ", refill RX4092")
            self.assertIn(decision.action, ("emergency_poison_control", "pharmacist_handoff"))
            self.assertIsNone(d.session.active_offer)
            self.ask(d, "confirm refill")
            self.assertEqual(d.snapshot(), before)

    def test_unresolved_number_never_falls_back_to_drug(self):
        for component in ("prescription number four oh nine", "RX4092.5",
                          "RX four zero nine two point five", "RX 409", "RX four double zero two"):
            with self.subTest(component=component):
                demo = self.demo()
                before = demo.snapshot()
                self.ask(demo, "Refill my Eliquis " + component)
                self.assertIsNone(demo.session.active_offer)
                self.ask(demo, "confirm refill")
                self.assertEqual(before, demo.snapshot())

    def test_id_grammar_and_strength_are_separate(self):
        from rxvoice.nlu_extractor import extract_all_rx_ids, unresolved_identifier
        self.assertEqual(extract_all_rx_ids("RX double oh seven six"), ["RX-0076"])
        self.assertEqual(extract_all_rx_ids("our ex nine triple zero four"), ["RX-90004"])
        self.assertFalse(unresolved_identifier("RX0076 0.5 mg", ["RX-0076"]))
        self.assertTrue(unresolved_identifier("RX0076.5", ["RX-0076"]))
        self.assertTrue(unresolved_identifier("prescription number 0076", ["RX-0076", "MED-0076"]))
        self.assertTrue(unresolved_identifier("prescription number 076", ["RX-0076"]))
        self.assertEqual(self.ask(self.demo(), "Can I double my dose of Eliquis?").action,
                         "pharmacist_handoff")

    def test_alternate_digit_speech_retains_full_identifier(self):
        from rxvoice.normalizer import ClinicalNormalizer, spell_identifier_digits
        from rxvoice.gradium_bridge import verify_readback
        for prefix in ("RX", "MED"):
            for digit in range(10):
                code = f"{prefix}-00{digit}8"
                original = ClinicalNormalizer().normalize("Prescription " + code + ". Take 0.5 mg.")
                alt = spell_identifier_digits(original)
                self.assertIn("zero, zero", alt)
                self.assertEqual(alt.split(". Take")[-1], original.split(". Take")[-1])
                self.assertTrue(verify_readback(original, alt, critical_tokens=[code])[0])
                self.assertFalse(verify_readback(original, alt.replace(", eight.", "."), critical_tokens=[code])[0])

    def test_caller_bias_excludes_record_numbers(self):
        demo = self.demo()
        demo.bridge = Mock()
        demo.bridge.stt_wav.return_value = ("I cannot breathe", 5)
        demo.voice(b"mock")
        hints = demo.bridge.stt_wav.call_args.kwargs["keywords"]
        self.assertTrue(hints)
        self.assertTrue(all(term.isalpha() for term in hints))
        self.assertLessEqual(len(hints), 500)

    def test_strength_grammar(self):
        for words in ("one zero", "five zero", "two three", "eleven five"):
            self.assertTrue(extract_quantity_exprs(words + " milligrams")[1])
        for words, target in (("fifty", 50), ("twenty five", 25), ("two point five", 2.5)):
            self.assertEqual(extract_requested_strength(words + " milligrams").value, target)

    def test_unsupported_and_read_only(self):
        d = self.demo()
        before = d.snapshot()
        cases = {
            "How many more times can I renew my cholesterol medicine?": "status_info",
            "Refill RX4093 in two weeks": "unsupported",
            "What time can I collect prescription RX4092?": "pickup_unavailable",
            "Am I eligible for another refill on RX4093?": "eligibility_info",
            "Can I double my Eliquis dose?": "pharmacist_handoff",
            "Can I take two Eliquis tablets?": "pharmacist_handoff",
            "I took my Eliquis twice": "pharmacist_handoff",
            "I need a pharmacist": "pharmacist_handoff",
            "Refill RX4092 for my wife": "clarify_product",
            "My wife needs a refill of RX4092": "clarify_product",
            "Refill RX4092 on December 26": "unsupported",
            "Can I take 10 mg of Eliquis instead of 5 mg?": "pharmacist_handoff",
            "Refill RX4092 for john": "clarify_product",
            "Refill my antibiotic RX4092": "clarify_mismatch",
            "Refill RX4092 tomorrow, do not refill it today": "unsupported",
            "Refill Eliquis five zero milligrams RX4092": "clarify_strength",
            "What are the side effects of Eliquis?": "unsupported",
            "How do I take Eliquis?": "dosage_info",
            "Can I refill RX4092?": "eligibility_info",
            "Is RX4092 ready for pickup?": "pickup_unavailable",
            "Check the status of RX4092": "status_info",
        }
        for words, expected in cases.items():
            with self.subTest(words=words):
                result = self.ask(d, words)
                self.assertEqual(result.action, expected)
                self.assertNotIn("requesting a", result.response_text)
                self.assertIsNone(d.session.active_offer)
                self.assertEqual(d.snapshot(), before)

    def test_retry_and_eligibility(self):
        d = self.demo()
        self.ask(d, "Refill RX4092")
        self.assertEqual(self.ask(d, "yes").action, "clarify_intent")
        self.assertEqual(self.ask(d, "confirm refill", False).action, "refill_confirmed")
        self.assertEqual(d.receipt().decision.action, "receipt_replay")
        self.ask(d, "confirm refill")
        self.assertEqual(self.ask(d, "Refill RX4092").action, "blocked_early_refill")
        self.assertEqual(d.snapshot()["refills"]["RX-4092"], 1)

    def test_review_only(self):
        d = self.demo(("P-102", "Marcus Vance", "1978-09-23"))
        before = d.snapshot()
        self.assertIn("pharmacist review", self.ask(d, "Refill RX5101").response_text)
        self.assertEqual(self.ask(d, "confirm refill").action, "refill_requested")
        self.ask(d, "confirm refill")
        self.assertEqual(self.ask(d, "Refill RX5101").action, "pending_review")
        self.assertEqual(d.snapshot(), dict(before, reviews=[("RX-5101", "pending")]))

    def test_open_review_blocks_direct_write(self):
        d = self.demo(review_all=True)
        self.ask(d, "Refill RX4092")
        self.ask(d, "confirm refill")
        self.assertEqual(d.store.commit_refill("P-101", "RX-4092")["reason"], "pending_review")
        self.assertEqual(d.snapshot()["refills"]["RX-4092"], 2)

    def test_remote_projection(self):
        with patch.object(NeuralNLUExtractor, "extract", return_value=None) as post:
            IntentOnly(gemini_api_key="mock", nvidia_api_key="").extract(
                "Priya Raman 1985-04-12 refill Eliquis RX4092 allergic to Penicillin")
            self.assertEqual(post.call_args.args[0], "refill to")

    def test_delivery_failure_blocks_confirmation(self):
        d = self.demo()
        d.bridge = Mock()
        d.bridge.stt_wav.return_value = ("Refill RX4092", 10)
        d.bridge.speak_and_verify.side_effect = TimeoutError
        self.assertIsNone(d.voice(b"sample").audio)
        self.assertIsNone(d.session.active_offer)
        self.ask(d, "confirm refill")
        self.assertEqual(d.snapshot()["refills"]["RX-4092"], 2)

    def test_model_cannot_erase_local_constraints(self):
        d = self.demo(gemini_key="offline")
        # Each response assumes the most permissive provider interpretation.
        with patch.object(NeuralNLUExtractor, "extract", side_effect=lambda *a, **k:
                          NLUFrame("refill", "refill", request_words="refill", source="gemini")) as remote:
            before = d.snapshot()
            self.ask(d, "I swallowed too much insulin and need a refill")
            remote.assert_not_called()
            for request in ("Refill RX4092 for another person", "Refill RX4093 next month",
                            "Refill Eliquis five zero milligrams RX4092", "Do I have to refill RX4093?"):
                with self.subTest(request=request):
                    self.ask(d, request)
                    self.assertIsNone(d.session.active_offer)
                    self.ask(d, "confirm refill")
                    self.assertEqual(d.snapshot(), before)
            self.assertEqual(self.ask(d, "Refill RX4093").action, "confirm_refill")

    def test_emergency_does_not_wait_for_cloud_synthesis(self):
        d = self.demo()
        d.bridge = Mock()
        for text, action in (("I cannot breathe", "emergency_911"),
                             ("I took too much insulin", "emergency_poison_control"),
                             ("I want to end my life", "emergency_988")):
            d.bridge.stt_wav.return_value = (text, 1)
            turn = d.voice(b"mock input")
            self.assertEqual(turn.decision.action, action)
            self.assertTrue(turn.audio.startswith(b"RIFF"))
            self.assertEqual(turn.verification, "local alert")
        d.bridge.speak_and_verify.assert_not_called()

    def test_recorded_turn_and_interrupted_receipt(self):
        d = self.demo()
        d.bridge = Mock()
        d.bridge.stt_wav.side_effect = [("Refill RX4093", 1), ("confirm refill", 1)]
        d.bridge.speak_and_verify.side_effect = [
            Mock(verification_status="verified", wav_bytes=b"fixture", roundtrip_transcript="mock"),
            TimeoutError,
        ]
        first = d.voice(b"request")
        d.acknowledge(first, True)
        done = d.voice(b"confirmation")
        self.assertIsNone(done.audio)
        self.assertEqual(done.decision.action, "refill_confirmed")
        self.assertEqual(d.receipt().decision.response_text, done.decision.response_text)
        self.assertEqual(d.snapshot()["refills"]["RX-4093"], 2)

    def test_budget_is_cumulative(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = ContestBudget.__new__(ContestBudget)
            budget.path = Path(tmp) / "budget.db"
            db = sqlite3.connect(budget.path)
            db.execute("CREATE TABLE gradium_credit_ledger(ts_utc,round_name,case_id,reserved_credits,status)")
            db.execute("INSERT INTO gradium_credit_ledger(reserved_credits) VALUES (14970)")
            db.commit()
            db.close()
            budget.reserve(tts_calls=1, tts_chars=5)
            with self.assertRaises(BudgetExceededError):
                budget.reserve(stt_calls=1, stt_audio_sec=1)
