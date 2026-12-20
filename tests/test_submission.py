import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rxvoice.submission import PharmacyDemo, IntentOnly, ContestBudget, BudgetExceededError
from rxvoice.nlu_extractor import NeuralNLUExtractor, extract_quantity_exprs, extract_requested_strength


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

    def test_strength_grammar(self):
        for words in ("one zero", "five zero", "two three", "eleven five"):
            self.assertTrue(extract_quantity_exprs(words + " milligrams")[1])
        for words, target in (("fifty", 50), ("twenty five", 25), ("two point five", 2.5)):
            self.assertEqual(extract_requested_strength(words + " milligrams").value, target)

    def test_unsupported_and_read_only(self):
        d = self.demo()
        before = d.snapshot()
        cases = {
            "Can I double my Eliquis dose?": "pharmacist_handoff",
            "Can I take two Eliquis tablets?": "pharmacist_handoff",
            "I took my Eliquis twice": "pharmacist_handoff",
            "I need a pharmacist": "pharmacist_handoff",
            "Refill RX4092 for my wife": "clarify_product",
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
