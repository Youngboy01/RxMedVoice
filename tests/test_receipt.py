"""Read-only recovery from interrupted confirmation and post-commit speech."""
from contextlib import closing
import sqlite3
import time
import unittest
from unittest.mock import patch

from test_safety_gates import _IsolatedStoreMixin
from rxvoice.nlu_extractor import DeterministicNLUExtractor
from rxvoice.safety_gate import (
    CallSession, PharmacyVoiceGateway, process_caller_request,
    record_delivery, recover_receipt,
)


class ReceiptTests(_IsolatedStoreMixin, unittest.TestCase):
    def setUp(self):
        tmp, self.store = self._make_store()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(time.sleep, .15)
        self.session = CallSession(authenticated=True, bound_patient_id="P-101")
        self.nlu = DeterministicNLUExtractor(kg=self.store.kg)

    def turn(self, text="", key=None, patient="P-101"):
        return process_caller_request(
            text, patient, self.store, session=self.session, nlu=self.nlu,
            require_confirmation=True, dtmf_digit=key,
        )[1]

    def committed(self):
        self.assertEqual(self.turn("Refill RX4092").action, "confirm_refill")
        done = self.turn(key="1")
        self.assertEqual(done.action, "refill_confirmed")
        self.assertTrue(record_delivery(self.session, done, False))
        return done

    def test_replay_never_submits(self):
        done = self.committed()
        expected = done.response_text
        done.response_text = "corrupted after dispatch"
        with patch.object(self.store, "commit_refill", side_effect=AssertionError):
            for replay in (self.turn(key="1"), self.turn("confirm refill"),
                           recover_receipt(self.session, "P-101", self.store)):
                self.assertEqual(replay.action, "receipt_replay")
                self.assertEqual(replay.response_text, expected)
                self.assertEqual(replay.receipt_id, done.receipt_id)
                self.assertIsNone(self.session.active_offer)
        self.assertTrue(record_delivery(self.session, replay, True))
        self.assertFalse(record_delivery(self.session, done, False))
        self.assertIsNone(recover_receipt(self.session, "P-101", self.store))
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 1)
        with closing(sqlite3.connect(self.store.db_path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM refill_audit_log WHERE action='REFILL_CONFIRMED' AND rx_id='RX-4092'").fetchone()[0], 1)

    def test_precommit_interruption_revokes_offer(self):
        initial = self.turn("Refill RX4092")
        self.assertTrue(record_delivery(self.session, initial, False))
        self.assertIsNone(self.session.active_offer)
        self.turn(key="1")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)
        new = self.turn("Refill RX4092")
        self.assertFalse(record_delivery(self.session, initial, False))
        self.assertEqual(self.session.active_offer.offer_id, new.offer_id)

    def test_identity_change_wipes_snapshot(self):
        done = self.committed()
        self.turn(key="1", patient="P-102")
        self.assertIsNone(recover_receipt(self.session, "P-101", self.store))
        self.assertFalse(record_delivery(self.session, done, True))

    def test_restarted_call_cannot_replay(self):
        self.committed()
        self.session.incarnation_id = "new-incarnation"
        self.assertIsNone(recover_receipt(self.session, "P-101", self.store))

    def test_expired_receipt_cannot_replay(self):
        self.committed()
        self.session._receipt.deadline = 0
        self.assertIsNone(recover_receipt(self.session, "P-101", self.store))

    def test_emergency_preempts_receipt(self):
        self.committed()
        self.assertEqual(self.turn("I cannot breathe").action, "emergency_911")
        self.assertIsNone(recover_receipt(self.session, "P-101", self.store))

    def test_supervised_submission_and_revocation(self):
        gateway = PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York")
        call = CallSession()
        def turn(text="", key=None):
            return gateway.handle_turn(text, "P-101", session=call, dtmf_digit=key)[1]
        self.assertEqual(turn("Refill apixaban RX-4092").action, "auth_required")
        self.assertEqual(turn("My name is Priya Raman, birthday April 12, 1985").action, "confirm_refill")
        done = turn(key="1")
        self.assertEqual(done.action, "refill_requested")
        record_delivery(call, done, False)
        replay = turn(key="1")
        self.assertEqual(replay.action, "receipt_replay")
        self.assertIn("pharmacist review", replay.response_text)
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)
        self.store.revoke_call(call.call_id)
        self.assertIsNone(recover_receipt(call, "P-101", self.store))

