import time
import unittest
from test_safety_gates import _IsolatedStoreMixin
from rxvoice.nlu_extractor import DeterministicNLUExtractor,extract_all_rx_ids
from rxvoice.safety_gate import CallSession,process_caller_request

class PrototypeChecks(_IsolatedStoreMixin,unittest.TestCase):
    def setUp(self):
        tmp,self.store=self._make_store()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(time.sleep,.15)
        self.session=CallSession(authenticated=True,bound_patient_id='P-101')
        self.nlu=DeterministicNLUExtractor(kg=self.store.kg)

    def turn(self,s,key=None):
        return process_caller_request(s,'P-101',self.store,session=self.session,
            nlu=self.nlu,require_confirmation=True,dtmf_digit=key)[1]

    def test_cancel_prevents_replay(self):
        before=self._get_refills(self.store,'RX-4092')
        self.assertEqual(self.turn('Refill Eliquis 5 mg RX-4092').action,'confirm_refill')
        self.assertEqual(self.turn('cancel','1').action,'cancelled')
        self.assertIsNone(self.session.active_offer)
        self.turn('','1')
        self.assertEqual(self._get_refills(self.store,'RX-4092'),before)

    def test_scalar_edit(self):
        f=self.nlu.extract('Refill Eliquis RX-4092, five milligrams, sorry, two point five milligrams')
        self.assertEqual(f.rx_id,'RX-4092')
        self.assertEqual(f.target_drugs,['apixaban'])
        self.assertEqual(f.requested_strength.value,2.5)

    def test_numeric_boundary(self):
        for suffix in [' 5 mg',', two point five milligrams',', 2.5 mg']:
            self.assertEqual(extract_all_rx_ids('RX-4092'+suffix),['RX-4092'])
        self.assertEqual(extract_all_rx_ids('RX-40922'),['RX-40922'])

    def test_read_only(self):
        before=self._get_refills(self.store,'RX-4092')
        self.assertEqual(self.turn('Can I pick up my Eliquis early?').action,'eligibility_info')
        self.assertIsNone(self.session.active_offer)
        self.turn('','1')
        self.assertEqual(self._get_refills(self.store,'RX-4092'),before)

    def test_keypad_after_two_ids(self):
        first=self.turn('Refill RX-4092 or RX-4093')
        self.assertEqual(first.action,'clarify_product')
        second=self.turn('','4092')
        self.assertEqual(second.action,'confirm_refill')
        self.assertEqual(second.rx_id,'RX-4092')
        self.assertEqual(self.turn('cancel','1').action,'cancelled')
        self.assertIsNone(self.session.active_offer)

    def test_question_timeout(self):
        self.turn('Refill RX-4092 or RX-4093')
        self.session.clarification_until=0
        self.turn('','4092')
        self.assertIsNone(self.session.active_offer)

    def test_question_cancel(self):
        self.turn('Refill RX-4092 or RX-4093')
        self.turn('cancel')
        self.turn('','4092')
        self.assertIsNone(self.session.active_offer)

    def test_inquiry_followup(self):
        before=self._get_refills(self.store,'RX-4092')
        self.assertEqual(self.turn('Can I pick up my medication early?').action,'clarify_product')
        self.assertEqual(self.turn('','4092').action,'eligibility_info')
        self.assertIsNone(self.session.active_offer)
        self.assertEqual(self._get_refills(self.store,'RX-4092'),before)

    def test_adjacent_prescription_tokens(self):
        for identifier in ("RX4092","RX4093"):
            frame=self.nlu.extract("Refill prescription "+identifier+".")
            self.assertEqual(frame.target_drugs,[])
            self.assertEqual(frame.rx_id,"RX-"+identifier[2:])
        f=self.nlu.extract("atorvastatin 20 milligrams, prescription RX4093.")
        self.assertEqual(f.target_drugs,["atorvastatin"])
        self.assertIn("zorbexin",self.nlu.extract("Refill prescription RX4092 and take a zorbexin").target_drugs)

    def test_repeat_key_after_success(self):
        self.assertEqual(self.turn("Refill RX4092").action, "confirm_refill")
        self.assertEqual(self.turn("", "1").action, "refill_confirmed")
        self.assertEqual(self.turn("", "1").action, "clarify_intent")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 1)

    def test_unnamed_exclusion_is_not_a_second_target(self):
        from rxvoice.semantic import unpack
        items = [dict(name="example", dose="", role="target"),
                 dict(name="", dose="", role="excluded")]
        self.assertEqual(unpack(dict(items=items, form="none"))["form"], "none")
        items[1]["role"] = "target"
        self.assertEqual(unpack(dict(items=items, form="none"))["form"], "additional")
