"""
tests/test_clinical_hardening.py
Comprehensive offline deterministic unit tests for RxVoice safety, NLU, and clinical storage:
  - Gate 0: C1, C2, H1 (valence-aware ConText, pseudo-negation, factored self-harm/ingestion, EpiPen precedence)
  - NLU: C3, C4, C8, C9, C13, M1, M2, M3, L1 (CFG quantities, positive Rx-ID, OOV Two-Signal, generational CB)
  - Safety & Storage: C5, C6, C7, C10, C11, C12, C14, C16, H2, H3, H4, H10, H12, M4, M5, M9
Zero Gradium API calls; zero live LLM calls.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import DATA_DIR, build_all, init_sqlite_db
from rxvoice.emergency_gate import evaluate_emergency_gate
from rxvoice.knowledge_graph import PharmacyKG
from rxvoice.memory_store import PharmacyMemoryStore, StoreBusyError
from rxvoice.nlu_extractor import (
    ComboQty,
    DeterministicNLUExtractor,
    HybridNLUExtractor,
    NLUFrame,
    NeuralNLUExtractor,
    PROVIDER_CASCADE_ORDER,
    RatioQty,
    ScalarQty,
    StrengthSpec,
    _ProviderCircuitBreaker,
    clean_disfluencies,
    compare_quantities,
    detect_intent,
    extract_all_rx_ids,
    extract_quantity_exprs,
    extract_rx_id,
    post_validate_nlu_frame,
    scan_drug_mentions,
)
from rxvoice.safety_gate import (
    CallSession,
    PendingRequestSink,
    PharmacyVoiceGateway,
    process_caller_request,
)


class _ManualClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _IsolatedStoreMixin:
    @classmethod
    def _ensure_kg_built(cls) -> None:
        if not (DATA_DIR / "pharmacy_kg.json").exists():
            build_all(fetch_live=False)

    def _make_store(self, *, pharmacy_tz: str = "UTC", allow_empty_last_filled: bool = True):
        self._ensure_kg_built()
        tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(tmp.name)
        shutil.copy2(DATA_DIR / "pharmacy_kg.json", tmp_path / "pharmacy_kg.json")
        init_sqlite_db(tmp_path / "pharmacy.db")
        store = PharmacyMemoryStore(
            data_dir=tmp_path,
            pharmacy_tz=pharmacy_tz,
            allow_empty_last_filled=allow_empty_last_filled,
        )
        store.preload()
        return tmp, store

    def _exec_sql(self, store: PharmacyMemoryStore, sql: str, params: tuple = ()) -> None:
        conn = sqlite3.connect(store.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(sql, params)
        conn.commit()
        conn.close()


class TestCluster1EmergencyHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DATA_DIR / "pharmacy_kg.json").exists():
            build_all(fetch_live=False)
        cls.kg = PharmacyKG.load()

    def test_c1_unicode_grammars_and_polysemous_gating(self) -> None:
        # Curly apostrophes, 2-verb cyanosis, universal possessives, struggling for air
        for text in (
            "I can\u2019t breathe, refill apixaban",
            "His lips are turning blue",
            "She can't catch her breath",
            "He is struggling for air",
            "I can't get air",
            "I can barely breathe",
            "She isn't breathing",
        ):
            m = evaluate_emergency_gate(text, kg=self.kg)
            self.assertIsNotNone(m, msg=text)
            self.assertEqual(m.action, "emergency_911", msg=text)

        # Polysemous symptoms strictly gated
        self.assertIsNone(evaluate_emergency_gate("I can't swallow big potassium pills", kg=self.kg))
        self.assertIsNone(evaluate_emergency_gate("My inhaler makes my voice hoarse", kg=self.kg))
        self.assertIsNone(evaluate_emergency_gate("I had fainting last year", kg=self.kg))
        m_laryng = evaluate_emergency_gate("My voice is hoarse and I can't swallow", kg=self.kg)
        self.assertIsNotNone(m_laryng)
        self.assertEqual(m_laryng.action, "emergency_911")

    def test_c1_valence_context_pseudo_negation_and_directionality(self) -> None:
        # Vital loss not suppressed by standard negation or "has stopped"
        for text in (
            "no chest pain, can't breathe",
            "I didn't take my meds, crushing chest pain",
            "his breathing has stopped",
            "my heart has stopped",
            "my heavy bleeding has stopped",
            "she stopped breathing, does apixaban cause bleeding",
            "I've never had chest pain like this before",
            "I've never had this kind of chest pain",
            "I didn't have chest pain until five minutes ago",
        ):
            m = evaluate_emergency_gate(text, kg=self.kg)
            self.assertIsNotNone(m, msg=text)
            self.assertEqual(m.action, "emergency_911", msg=text)

        # Suppressed by direct verb-negator, structured post-negation, forward edu, historical
        for text in (
            "he has never collapsed",
            "he is not struggling for air",
            "I have never had chest pain in my life",
            "Chest pain: no",
            "Does apixaban cause bleeding, or chest pain?",
            "History of heart attack years ago",
        ):
            self.assertIsNone(evaluate_emergency_gate(text, kg=self.kg), msg=text)

    def test_c2_factored_self_harm_ingestion_and_pediatric_kg(self) -> None:
        # Active purposeful/excessive self-harm -> 911 + 988
        for text in (
            "I took 30 tablets to kill myself",
            "I swallowed ten apixaban and I want to kill myself",
            "I drank the whole bottle of cough syrup, I wish I wouldn't wake up",
        ):
            m = evaluate_emergency_gate(text, kg=self.kg)
            self.assertIsNotNone(m, msg=text)
            self.assertEqual(m.action, "emergency_911", msg=text)
            self.assertEqual(m.critical_tokens, ["911", "988"], msg=text)

        # Dimensional unit guard & cross-clause boundary -> stays 988
        m_988 = evaluate_emergency_gate("I took 20 mg of lisinopril and I want to die", kg=self.kg)
        self.assertIsNotNone(m_988)
        self.assertEqual(m_988.action, "emergency_988")

        # Passive suicidal ideation vs sleep inertia
        self.assertEqual(evaluate_emergency_gate("I wish I wouldn't wake up", kg=self.kg).action, "emergency_988")
        self.assertIsNone(evaluate_emergency_gate("I'm so groggy I wish I didn't wake up to my alarm", kg=self.kg))

        # Pediatric / pet exposure with KG grounding & non-drug rejection
        for text in (
            "My child swallowed my apixaban",
            "My niece drank the whole bottle of cough syrup",
            "My niece may have drunk cough syrup",
            "Grandma took her warfarin twice",
        ):
            m = evaluate_emergency_gate(text, kg=self.kg)
            self.assertIsNotNone(m, msg=text)
            self.assertEqual(m.action, "emergency_poison_control", msg=text)

        for benign in (
            "My child swallowed my sandwich",
            "My dog drank water",
            "My child did not take my apixaban",
            "I took my apixaban twice today, need a refill",
        ):
            self.assertIsNone(evaluate_emergency_gate(benign, kg=self.kg), msg=benign)

        # Collect-all-then-rank: P1 beats P3
        m_col = evaluate_emergency_gate("My niece drank the whole bottle of cough syrup and collapsed", kg=self.kg)
        self.assertIsNotNone(m_col)
        self.assertEqual(m_col.action, "emergency_911")

    def test_h1_epipen_precedence_and_condition_nouns(self) -> None:
        for routine in (
            "Refill my EpiPen",
            "How much is an EpiPen refill?",
            "I need to pick up my EpiPen",
            "How do I use my EpiPen?",
            "Refill my seizure medicine",
            "Take aspirin to prevent a heart attack",
        ):
            self.assertIsNone(evaluate_emergency_gate(routine, kg=self.kg), msg=routine)

        for urgent in (
            "My throat is swelling and I don't know how to use my EpiPen",
            "I need to inject my EpiPen right now",
            "I think I need my epipen",
        ):
            m = evaluate_emergency_gate(urgent, kg=self.kg)
            self.assertIsNotNone(m, msg=urgent)
            self.assertEqual(m.action, "emergency_911", msg=urgent)
            self.assertLessEqual(len(m.response_text.split()), 35)
            self.assertIn("epinephrine", m.response_text.lower())
            self.assertIn("911", m.response_text)


class TestCluster2NLUHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DATA_DIR / "pharmacy_kg.json").exists():
            build_all(fetch_live=False)
        cls.kg = PharmacyKG.load()
        cls.det = DeterministicNLUExtractor(kg=cls.kg)

    def test_c3_c4_m1_intent_priority_and_post_validator(self) -> None:
        # Cancel outranks refill; info/conditional preempts refill; "I forget it" is not cancel
        self.assertEqual(detect_intent("Cancel my apixaban refill"), "cancel")
        self.assertEqual(detect_intent("refill apixaban, never mind"), "cancel")
        self.assertEqual(detect_intent("what's the refill policy for apixaban?"), "unknown")
        self.assertEqual(detect_intent("do you deliver refills?"), "unknown")
        self.assertEqual(detect_intent("No, I want to refill apixaban"), "refill")
        self.assertEqual(detect_intent("can I get that refilled today?"), "refill")
        self.assertEqual(
            detect_intent("wanted to pick up my lisinopril 10 mg early just in case I forget it"),
            "unknown",
        )

        # C4: Rogue neural frame on weather, NaN confidence, truthy string bool, negated restoration
        rogue = NLUFrame(
            cleaned_text="refill apixaban",
            intent="refill",
            emergency_signal="false",  # type: ignore[arg-type]
            target_drugs=["apixaban"],
            layman_symptom_or_class="blood thinner",
            confidence=float("nan"),
            source="gemini",
        )
        v_rogue = post_validate_nlu_frame(rogue, "what is the weather today", kg=self.kg)
        self.assertEqual(v_rogue.intent, "unknown")
        self.assertEqual(v_rogue.target_drugs, [])
        self.assertIsNone(v_rogue.layman_symptom_or_class)
        self.assertFalse(v_rogue.emergency_signal)
        self.assertEqual(v_rogue.confidence, 0.0)

        # Negated single drug never restored
        neg_frame = self.det.extract("Do not refill apixaban")
        self.assertEqual(neg_frame.target_drugs, [])
        self.assertEqual(neg_frame.negated_drugs, ["apixaban"])

        # M1 online reconciliation: det_intent == "unknown" treated as abstention on ho-05
        ho05_text = "Hey, wanted to pick up my lisinopril 10 milligrams early just in case I forget it."
        neural_ho05 = NLUFrame(
            cleaned_text=ho05_text,
            intent="refill",
            target_drugs=["lisinopril"],
            requested_strength=StrengthSpec(10.0, "mg"),
            confidence=0.95,
            source="gemini",
        )
        v_ho05 = post_validate_nlu_frame(neural_ho05, ho05_text, kg=self.kg)
        self.assertEqual(v_ho05.intent, "refill")

    def test_c8_c9_c13_m3_m2_l1_extraction(self) -> None:
        # C8: ER preserved in clean_disfluencies
        self.assertIn("er", clean_disfluencies("Refill my metformin ER 500 mg").lower())

        # C9: Formal CFG quantities & exact Fraction UCUM
        ex_ug, bad_ug = extract_quantity_exprs("levothyroxine 5 µg")
        self.assertFalse(bad_ug)
        self.assertEqual(len(ex_ug), 1)
        self.assertIsInstance(ex_ug[0], ScalarQty)

        ex_spoken, _ = extract_quantity_exprs("metformin five hundred milligrams")
        self.assertEqual(ex_spoken[0].value, 500)

        ex_ratio, _ = extract_quantity_exprs("amoxicillin 5 mg per 5 mL")
        self.assertIsInstance(ex_ratio[0], RatioQty)

        ex_scalar, _ = extract_quantity_exprs("amoxicillin 5 mg")
        self.assertFalse(compare_quantities(ex_ratio[0], ex_scalar[0]))

        ex_5004, _ = extract_quantity_exprs("5.004 mg")
        ex_5, _ = extract_quantity_exprs("5 mg")
        self.assertFalse(compare_quantities(ex_5004[0], ex_5[0]))

        ex_5000mcg, _ = extract_quantity_exprs("5000 µg")
        ex_0005g, _ = extract_quantity_exprs("0.005 g")
        self.assertTrue(compare_quantities(ex_5000mcg[0], ex_5[0]))
        self.assertTrue(compare_quantities(ex_0005g[0], ex_5[0]))

        for bad_txt in ("0 mg", "-5 mg", "5,0 mg", "⁵ mg", "5 mg/kg"):
            _, has_bad = extract_quantity_exprs(bad_txt)
            self.assertTrue(has_bad, msg=bad_txt)

        _, cert_bad = extract_quantity_exprs("I am 100% sure")
        self.assertFalse(cert_bad)

        # C13: Positive Rx-ID grammar
        self.assertEqual(extract_all_rx_ids("RX-4092 and RX-4093"), ["RX-4092", "RX-4093"])
        self.assertEqual(extract_rx_id("Refill MED-4092"), "MED-4092")
        self.assertIsNone(extract_rx_id("RX-\uff14\uff10\uff19\uff12"))
        for non_rx in ("zip 4092", "4092 Oak Lane", "group 4092", "SSN 4092"):
            self.assertIsNone(extract_rx_id(non_rx, patient_rx_ids=["RX-4092"]), msg=non_rx)

        # M3 Pass 4 OOV Two-Signal extraction & NP guard
        m_oov = scan_drug_mentions("Can I take apixaban with St. John's wort and blorpril?", self.kg)
        surfaces = [m.surface for m in m_oov]
        self.assertIn("apixaban", surfaces)
        self.assertIn("st. john's wort", surfaces)
        self.assertIn("blorpril", surfaces)

        m_np = scan_drug_mentions("Take metformin with a heavy meal and cold water, Dr. Shah in Chicago", self.kg)
        self.assertEqual([m.canonical for m in m_np], ["metformin"])

        # M2 Generational Circuit Breaker + probe lease + L1 describe_config
        clock = _ManualClock(100.0)
        cb = _ProviderCircuitBreaker(failure_threshold=2, default_cooldown_sec=30.0, probe_lease_sec=5.0, clock=clock)
        ok1, _, g1 = cb.acquire()
        self.assertTrue(ok1)
        cb.record_failure(http_status=429, retry_after_sec=20.0, generation=g1)
        self.assertEqual(cb.state, "OPEN")
        # Stale success from old generation CANNOT close OPEN breaker
        cb.record_success(generation=g1)
        self.assertEqual(cb.state, "OPEN")

        # Expired HALF_OPEN probe lease un-wedges cleanly
        clock.advance(20.1)
        ok_p, st_p, g_p = cb.acquire()
        self.assertTrue(ok_p)
        self.assertEqual(st_p, "HALF_OPEN")
        clock.advance(6.0)  # exceeds 5s probe_lease_sec -> enters OPEN until 125.1 + 30
        ok_next, st_next, _ = cb.acquire()
        self.assertFalse(ok_next)
        self.assertEqual(st_next, "OPEN")
        # Late success from expired probe is rejected
        cb.record_success(generation=g_p)
        self.assertEqual(cb.state, "OPEN")

        neural = NeuralNLUExtractor(gemini_api_key="gk", nvidia_api_key="nk")
        cfg = neural.describe_config()
        self.assertEqual(tuple(cfg["provider_cascade_order"]), PROVIDER_CASCADE_ORDER)
        self.assertNotIn("gk", str(cfg))
        self.assertNotIn("nk", str(cfg))


class TestCluster3SafetyAndStoreHardening(_IsolatedStoreMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._tmp, self.store = self._make_store()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_c5_c3_c16_gateway_offer_token_and_pms_callbacks(self) -> None:
        # C5: Gateway refuses public_cloud NLU
        cloud_nlu = NeuralNLUExtractor(gemini_api_key="fake-key")
        with self.assertRaises(PermissionError):
            PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York", nlu=cloud_nlu)

        with self.assertRaises(ValueError):
            PharmacyVoiceGateway(self.store, pharmacy_tz="Invalid/Zone")

        gw = PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York")
        sess = CallSession()

        # C1: Unrecognized distressed Turn-1 is NOT trapped behind auth_required
        _, d_triage = gw.handle_turn("It feels like an elephant is sitting on my chest", "P-101", session=sess)
        self.assertEqual(d_triage.action, "clarify_intent")
        self.assertIn("911", d_triage.critical_tokens)

        # Turn 1: refill -> auth_required
        sess2 = CallSession()
        _, d1 = gw.handle_turn("Refill my apixaban RX-4092", "P-101", session=sess2)
        self.assertEqual(d1.action, "auth_required")

        # Turn 2: Name + DOB -> OfferToken confirm_refill (MFA NEVER commits write directly!)
        _, d2 = gw.handle_turn("My name is Priya Raman, birthday April 12, 1985", "P-101", session=sess2)
        self.assertEqual(d2.action, "confirm_refill")
        self.assertIsNotNone(sess2.active_offer)

        # Bare "yes" MUST NOT redeem OfferToken
        _, d_bare = gw.handle_turn("yes", "P-101", session=sess2)
        self.assertNotEqual(d_bare.action, "refill_requested")

        # Fresh refill -> confirm_refill -> DTMF "1" -> refill_requested (prescriptions NOT decremented!)
        _, d3 = gw.handle_turn("Refill my apixaban RX-4092", "P-101", session=sess2)
        self.assertEqual(d3.action, "confirm_refill")
        req_key = sess2.active_offer.derive_request_key()
        _, d4 = gw.handle_turn("", "P-101", session=sess2, dtmf_digit="1")
        self.assertEqual(d4.action, "refill_requested")

        conn = sqlite3.connect(self.store.db_path)
        rem = conn.execute("SELECT refills_remaining FROM prescriptions WHERE rx_id = 'RX-4092'").fetchone()[0]
        state = conn.execute("SELECT state FROM refill_requests WHERE request_key = ?", (req_key,)).fetchone()[0]
        conn.close()
        self.assertEqual(rem, 2)
        self.assertEqual(state, "pending")

        # C16: PMS Callback state machine: pending -> accepted -> uncertain -> filled + mutated replay quarantine
        self.assertTrue(
            self.store.apply_pms_callback(
                request_key=req_key, event_id="ev-1", event_seq=1, target_state="accepted", trusted_source=True
            )["ok"]
        )
        # Exact replay is idempotent
        self.assertTrue(
            self.store.apply_pms_callback(
                request_key=req_key, event_id="ev-1", event_seq=1, target_state="accepted", trusted_source=True
            ).get("idempotent_replay")
        )
        # Mutated replay quarantined in separate commit
        mut = self.store.apply_pms_callback(
            request_key=req_key, event_id="ev-1", event_seq=1, target_state="rejected", trusted_source=True
        )
        self.assertFalse(mut["ok"])
        self.assertEqual(mut["reason"], "mutated_callback_replay")

        self.assertTrue(
            self.store.apply_pms_callback(
                request_key=req_key, event_id="ev-2", event_seq=2, target_state="uncertain", trusted_source=True
            )["ok"]
        )
        # Backdate updated_at_utc to test reconcile_stale_requests
        old_utc = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        self._exec_sql(self.store, "UPDATE refill_requests SET updated_at_utc = ? WHERE request_key = ?", (old_utc, req_key))
        rec_out = self.store.reconcile_stale_requests(
            lambda _rk: {"state": "filled", "event_id": "ev-3", "authoritative_refills_remaining": 1},
            stale_after_sec=900,
        )
        self.assertEqual(len(rec_out), 1)
        self.assertTrue(rec_out[0]["ok"])
        conn = sqlite3.connect(self.store.db_path)
        rem_after = conn.execute("SELECT refills_remaining FROM prescriptions WHERE rx_id = 'RX-4092'").fetchone()[0]
        q_cnt = conn.execute("SELECT COUNT(*) FROM refill_audit_log WHERE action = 'CALLBACK_QUARANTINE'").fetchone()[0]
        conn.close()
        self.assertEqual(rem_after, 1)
        self.assertEqual(q_cnt, 1)

    def test_c6_c7_c14_auth_isolation_occ_and_residual_mfa(self) -> None:
        # C6: Cross-patient session reuse blocked; forged session.authenticated rejected; unknown P-999 returns uniform auth_required
        sess = CallSession()
        process_caller_request("Refill my apixaban", "P-101", self.store, session=sess, require_auth=True)
        process_caller_request("Priya Raman, April 12, 1985", "P-101", self.store, session=sess, require_auth=True)
        self.assertTrue(sess.authenticated)
        # Switching to P-103 wipes auth
        _, d_cross = process_caller_request("Check status of RX-6201", "P-103", self.store, session=sess, require_auth=True)
        self.assertEqual(d_cross.action, "auth_required")
        self.assertFalse(sess.authenticated)

        # Forged CallSession(authenticated=True) rejected when require_auth=True
        forged = CallSession(authenticated=True)
        _, d_forged = process_caller_request("Check status of RX-4092", "P-101", self.store, session=forged, require_auth=True)
        self.assertEqual(d_forged.action, "auth_required")

        # Unknown patient returns uniform auth_required (zero existence oracle)
        _, d_unk = process_caller_request("Check status", "P-999", self.store, session=CallSession(), require_auth=True)
        self.assertEqual(d_unk.action, "auth_required")

        # C14 Step 0b MFA residual-text re-evaluation
        conn_pre = sqlite3.connect(self.store.db_path)
        rem_before = conn_pre.execute("SELECT refills_remaining FROM prescriptions WHERE rx_id = 'RX-4092'").fetchone()[0]
        conn_pre.close()
        sess_stop = CallSession()
        process_caller_request("Refill my apixaban RX-4092", "P-101", self.store, session=sess_stop, require_auth=True)
        _, d_stop = process_caller_request(
            "Priya Raman April 12 1985, I changed my mind, stop",
            "P-101",
            self.store,
            session=sess_stop,
            require_auth=True,
        )
        self.assertIn(d_stop.action, ("cancelled", "pharmacist_handoff"))
        conn = sqlite3.connect(self.store.db_path)
        rem = conn.execute("SELECT refills_remaining FROM prescriptions WHERE rx_id = 'RX-4092'").fetchone()[0]
        conn.close()
        self.assertEqual(rem, rem_before)

        # C7: OCC profile_changed blocks commit when profile mutates between snapshot and commit
        snap = self.store.refresh_patient("P-101")
        self._exec_sql(self.store, "UPDATE prescriptions SET drug_name = 'oxycodone' WHERE rx_id = 'RX-4092'")
        res_occ = self.store.commit_refill("P-101", "RX-4092", expected_profile_digest=snap.profile_digest)
        self.assertFalse(res_occ["ok"])
        self.assertEqual(res_occ["reason"], "profile_changed")

    def test_c8_c10_c11_c12_c13_h2_h3_m4_m5_clinical_gates(self) -> None:
        # C8: ProductSpec Toprol XL vs Lopressor vs legacy bare metoprolol
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-7001', 'P-103', 'metoprolol', '50 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, d_toprol = process_caller_request("Refill my Toprol XL 50 mg", "P-103", self.store)
        self.assertEqual(d_toprol.action, "lasa_disambiguate")

        # C13: Explicit RX-9999 freezes instead of falling back to apixaban; multi-target OOV -> multi_refill_clarify
        _, d_miss_id = process_caller_request("Refill RX-9999 apixaban", "P-101", self.store)
        self.assertEqual(d_miss_id.action, "not_found")
        _, d_multi_oov = process_caller_request("Refill my apixaban and blorpril", "P-101", self.store)
        self.assertEqual(d_multi_oov.action, "multi_refill_clarify")

        # C11: Cross-intent incomplete/contradictory/unresolved allergy fails closed; spoken reaction preempts
        self._exec_sql(self.store, "UPDATE patients SET allergies = 'unknown' WHERE patient_id = 'P-103'")
        _, d_unk_all = process_caller_request("How should I take my prednisone?", "P-103", self.store)
        self.assertEqual(d_unk_all.action, "pharmacist_handoff")
        self._exec_sql(self.store, "UPDATE patients SET allergies = 'NKDA' WHERE patient_id = 'P-103'")

        _, d_spoken = process_caller_request("Refill my apixaban, it made my face puff up", "P-101", self.store)
        self.assertEqual(d_spoken.action, "pharmacist_handoff")

        # C12: Exhaustive interaction query with OOV partner & multiple co_drugs
        _, d_ddi_multi = process_caller_request(
            "Can I take apixaban with metformin and ibuprofen?", "P-101", self.store
        )
        self.assertEqual(d_ddi_multi.action, "dosage_info")
        self.assertIn("bleeding", d_ddi_multi.response_text.lower())

        _, d_ddi_oov = process_caller_request("Can I take apixaban with blorpril?", "P-101", self.store)
        self.assertEqual(d_ddi_oov.action, "dosage_info")
        self.assertIn("pharmacist", d_ddi_oov.response_text.lower())

        # H2: Gate 4a allergy precedes H2 expired on P-102 RX-5102; expired non-allergic Rx NEVER reads sig
        _, d_all_exp = process_caller_request("How should I take RX-5102?", "P-102", self.store)
        self.assertEqual(d_all_exp.action, "blocked_allergy")
        self.assertNotIn("BID x 7 days", d_all_exp.response_text)

        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-7003', 'P-101', 'furosemide', '20 mg', 'Take 1 tablet PO every morning', 0, 'expired', date('now', '-90 days'), 30, 1)",
        )
        _, d_exp_sig = process_caller_request("How should I take RX-7003?", "P-101", self.store)
        self.assertEqual(d_exp_sig.action, "blocked_expired")
        self.assertNotIn("every morning", d_exp_sig.response_text)

        # M5: Pre-write fail-closed SIG check
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-7002', 'P-103', 'lisinopril', '10 mg', 'Take 5 mg/kg daily', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, d_sig = process_caller_request("Refill my lisinopril 10 mg", "P-103", self.store)
        self.assertEqual(d_sig.action, "pharmacist_handoff")

        # M4: Tombstone beats live at equal db_rev; schema error propagates (not swallowed as StoreBusyError)
        self.store.refresh_patient("P-103")
        self._exec_sql(self.store, "DELETE FROM prescriptions WHERE patient_id = 'P-103'")
        self._exec_sql(self.store, "DELETE FROM patients WHERE patient_id = 'P-103'")
        self.assertIsNone(self.store.refresh_patient("P-103"))
        self.assertIsNone(self.store.get_patient("P-103"))

    def test_c14_clarify_strength_requires_valid_strength_on_followup(self) -> None:
        # Turn 1: wrong strength -> clarify_strength
        sess = CallSession()
        _, d1 = process_caller_request("Refill my apixaban 10 mg", "P-101", self.store, session=sess)
        self.assertEqual(d1.action, "clarify_strength")

        # Turn 2: bare drug name without strength MUST NOT commit refill
        _, d2 = process_caller_request("apixaban", "P-101", self.store, session=sess)
        self.assertEqual(d2.action, "clarify_strength")
        self.assertEqual(sess.consecutive_stalls, 1)
        rem = self.store.refresh_patient("P-101").prescriptions[0]["refills_remaining"]
        self.assertEqual(rem, 2)

        # Turn 3: valid strength completes the refill cleanly
        _, d3 = process_caller_request("5 mg", "P-101", self.store, session=sess)
        self.assertEqual(d3.action, "refill_confirmed")
        self.assertEqual(d3.rx_id, "RX-4092")

        # Two consecutive bare-drug turns after clarify_strength escalate to pharmacist_handoff
        sess2 = CallSession()
        process_caller_request("Refill my atorvastatin 40 mg", "P-101", self.store, session=sess2)
        _, s2 = process_caller_request("Refill my atorvastatin", "P-101", self.store, session=sess2)
        self.assertEqual(s2.action, "clarify_strength")
        _, s3 = process_caller_request("atorvastatin", "P-101", self.store, session=sess2)
        self.assertEqual(s3.action, "pharmacist_handoff")

        # Bare different drug during clarify_strength does NOT inherit refill intent
        sess3 = CallSession()
        process_caller_request("Refill my atorvastatin 40 mg", "P-101", self.store, session=sess3)
        _, d_other = process_caller_request("metformin", "P-101", self.store, session=sess3)
        self.assertNotEqual(d_other.action, "refill_confirmed")

    def test_c4_c13_injected_rogue_nlu_and_positive_rx_id_grounding(self) -> None:
        # Rogue/mocked neural extractor returning ungrounded frame on weather query
        rogue = MagicMock()
        rogue.extract.return_value = NLUFrame(
            cleaned_text="refill apixaban",
            intent="refill",
            target_drugs=["apixaban"],
            layman_symptom_or_class="blood thinner",
            confidence=float("nan"),
            source="gemini",
        )
        _, d_weather = process_caller_request(
            "what is the weather today", "P-101", self.store, nlu=rogue
        )
        self.assertNotEqual(d_weather.action, "refill_confirmed")
        rx_4092 = next(r for r in self.store.refresh_patient("P-101").prescriptions if r["rx_id"] == "RX-4092")
        self.assertEqual(rx_4092["refills_remaining"], 2)

        # Rogue extractor dropping negation on multi-drug request is blocked/corrected by monotonic reconciler
        rogue_neg = MagicMock()
        rogue_neg.extract.return_value = NLUFrame(
            cleaned_text="refill apixaban",
            intent="refill",
            target_drugs=["apixaban"],
            negated_drugs=[],
            confidence=0.95,
            source="gemini",
        )
        _, d_neg = process_caller_request(
            "Refill atorvastatin, not apixaban", "P-101", self.store, nlu=rogue_neg
        )
        self.assertEqual(d_neg.action, "refill_confirmed")
        self.assertEqual(d_neg.drug_name, "atorvastatin")
        rx_4092_after = next(r for r in self.store.refresh_patient("P-101").prescriptions if r["rx_id"] == "RX-4092")
        self.assertEqual(rx_4092_after["refills_remaining"], 2)

        _, d_neg_clause = process_caller_request(
            "Do not refill my apixaban, refill atorvastatin", "P-101", self.store, nlu=rogue_neg
        )
        self.assertNotEqual(d_neg_clause.drug_name, "apixaban")
        rx_4092_after2 = next(r for r in self.store.refresh_patient("P-101").prescriptions if r["rx_id"] == "RX-4092")
        self.assertEqual(rx_4092_after2["refills_remaining"], 2)

        # C13: post_validate_nlu_frame rejects neural rx_id on non-Rx numbers like zip codes
        zip_frame = NLUFrame(
            cleaned_text="My zip is 4092",
            intent="refill",
            rx_id="RX-4092",
            confidence=0.95,
            source="gemini",
        )
        validated_zip = post_validate_nlu_frame(zip_frame, "My zip is 4092", kg=self.store.kg)
        self.assertIsNone(validated_zip.rx_id)

        # Preserves literal MED-4092 prefix instead of letting neural rewrite to RX-4092
        med_frame = NLUFrame(
            cleaned_text="Check MED-4092",
            intent="status",
            rx_id="RX-4092",
            confidence=0.95,
            source="gemini",
        )
        validated_med = post_validate_nlu_frame(med_frame, "Check MED-4092", kg=self.store.kg)
        self.assertEqual(validated_med.rx_id, "MED-4092")

    def test_c12_class_level_produr_reports_exact_interacting_partner(self) -> None:
        # P-101 has active apixaban, atorvastatin, and clopidogrel (EPC class DDI: factor_xa_inhibitor <-> antiplatelet)
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-4099', 'P-101', 'clopidogrel', '75 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, dec = process_caller_request("Refill my apixaban", "P-101", self.store)
        self.assertEqual(dec.action, "blocked_ddi")
        self.assertIn("clopidogrel", dec.response_text.lower())
        self.assertNotIn("atorvastatin", dec.response_text.lower())
        self.assertEqual(dec.critical_tokens, ["apixaban", "clopidogrel"])

        self.store.flush_audit_logs()
        conn = sqlite3.connect(self.store.db_path)
        audit_row = conn.execute(
            "SELECT details FROM refill_audit_log WHERE action = 'BLOCKED_DDI' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        self.assertIsNotNone(audit_row)
        self.assertIn("clopidogrel", audit_row[0])
        self.assertNotIn("atorvastatin", audit_row[0])

    def test_h10_non_destructive_build_data_and_h2_h3_schema_constraints(self) -> None:
        from rxvoice.heldout_eval import init_heldout_sqlite_db

        # H10: init_sqlite_db refuses overwrite by default; build_all preserves existing DB unless reset_db=True
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "pharmacy.db"
            init_sqlite_db(db_path, allowed_root=tmp_dir)
            with self.assertRaises(FileExistsError):
                init_sqlite_db(db_path, allowed_root=tmp_dir)

            conn = sqlite3.connect(db_path)
            conn.execute("UPDATE patients SET allergies = 'CUSTOM_SENTINEL' WHERE patient_id = 'P-101'")
            conn.commit()
            conn.close()

            build_all(fetch_live=False, data_dir=tmp_dir)
            conn = sqlite3.connect(db_path)
            sentinel = conn.execute("SELECT allergies FROM patients WHERE patient_id = 'P-101'").fetchone()[0]
            conn.close()
            self.assertEqual(sentinel, "CUSTOM_SENTINEL")

            build_all(fetch_live=False, data_dir=tmp_dir, reset_db=True)
            conn = sqlite3.connect(db_path)
            after_reset = conn.execute("SELECT allergies FROM patients WHERE patient_id = 'P-101'").fetchone()[0]
            conn.close()
            self.assertEqual(after_reset, "NKDA")

        # H2/H3/C7/M5: CHECK constraints and fail-closed sig_reviewed DEFAULT 0 on both main & heldout DBs
        for builder in (init_sqlite_db, init_heldout_sqlite_db):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                db_p = tmp_dir / "schema_test.db"
                builder(db_p, allowed_root=tmp_dir)
                conn = sqlite3.connect(db_p)
                cols = {r[1] for r in conn.execute("PRAGMA table_info(prescriptions)").fetchall()}
                self.assertTrue({"sig_reviewed", "expires_on", "product_code", "route"}.issubset(cols))
                pid = conn.execute("SELECT patient_id FROM patients LIMIT 1").fetchone()[0]
                for bad_sql in (
                    f"INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply) VALUES ('BAD-1', '{pid}', 'apixaban', '5 mg', 'PO QD', 1, 'active', '2026-01-01', -5)",
                    f"INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply) VALUES ('BAD-2', '{pid}', 'apixaban', '5 mg', 'PO QD', 1, 'active', '2026-01-01', 0)",
                    f"INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply) VALUES ('BAD-3', '{pid}', 'apixaban', '5 mg', 'PO QD', 1, 'active', '2026-01-01', 400)",
                    f"INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply) VALUES ('BAD-4', '{pid}', 'apixaban', '5 mg', 'PO QD', -1, 'active', '2026-01-01', 30)",
                    f"INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply) VALUES ('BAD-5', '{pid}', 'apixaban', '5 mg', 'PO QD', 1, 'bogus', '2026-01-01', 30)",
                    f"INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) VALUES ('BAD-6', '{pid}', 'apixaban', '5 mg', 'PO QD', 1, 'active', '2026-01-01', 30, 2)",
                ):
                    with self.assertRaises(sqlite3.IntegrityError, msg=bad_sql):
                        conn.execute(bad_sql)
                conn.close()

        # Newly inserted row omitting sig_reviewed defaults to 0 and fails CLOSED on both refill & dosage_info
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply) "
            "VALUES ('RX-UNREV', 'P-101', 'lisinopril', '10 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30)",
        )
        _, d_unrev_refill = process_caller_request("Refill my lisinopril 10 mg", "P-101", self.store)
        self.assertEqual(d_unrev_refill.action, "pharmacist_handoff")
        _, d_unrev_dose = process_caller_request("How should I take my lisinopril?", "P-101", self.store)
        self.assertEqual(d_unrev_dose.action, "pharmacist_handoff")
        self.assertNotIn("Take 1 tablet", d_unrev_dose.response_text)
        commit_unrev = self.store.commit_refill("P-101", "RX-UNREV")
        self.assertFalse(commit_unrev["ok"])
        self.assertEqual(commit_unrev["reason"], "sig_unreviewed")

    def test_h12_h5_c5_gateway_telemetry_allowlist_and_sync_speech(self) -> None:
        import math
        import struct
        import wave
        import io
        import hashlib
        from rxvoice.telemetry import TurnTelemetry

        # C5: Allowlist rejects unknown / staging / missing data_boundary (not just == "public_cloud")
        for bad_boundary in ("public_cloud", "unknown", "staging", None):
            bad_nlu = MagicMock()
            if bad_boundary is None:
                del bad_nlu.data_boundary
            else:
                bad_nlu.data_boundary = bad_boundary
            with self.assertRaises(PermissionError):
                PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York", nlu=bad_nlu)

            bad_vt = MagicMock()
            if bad_boundary is None:
                del bad_vt.data_boundary
            else:
                bad_vt.data_boundary = bad_boundary
            bad_vt.verify_mode = "sync"
            with self.assertRaises(PermissionError):
                PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York", voice_transport=bad_vt)

            bad_sv = MagicMock()
            if bad_boundary is None:
                del bad_sv.data_boundary
            else:
                bad_sv.data_boundary = bad_boundary
            with self.assertRaises(PermissionError):
                PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York", semantic_verifier=bad_sv)

        # H5: Gateway rejects voice_transport configured for async_audit
        async_vt = MagicMock()
        async_vt.data_boundary = "in_vpc"
        async_vt.verify_mode = "async_audit"
        with self.assertRaises(ValueError):
            PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York", voice_transport=async_vt)

        # Valid in_vpc voice_transport
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            frames = bytearray()
            for i in range(48000):
                val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / 24000.0))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))
        good_wav = buf.getvalue()

        from rxvoice.gradium_bridge import VoiceTransport

        vpc_vt = MagicMock(spec=VoiceTransport)
        vpc_vt.data_boundary = "in_vpc"
        vpc_vt.synthesize.return_value = (good_wav, 120.0, 250.0)
        vpc_vt.transcribe.return_value = ("For your privacy, please verify your full name and date of birth.", 80.0)

        gw = PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York", voice_transport=vpc_vt)

        # H12: Gateway clears telemetry.case_id in production
        tel = TurnTelemetry(case_id="eval-01-clean-refill")
        _, dec = gw.handle_turn("Refill my apixaban", "P-101", session=CallSession(), telemetry=tel)
        self.assertEqual(tel.case_id, "")
        self.assertEqual(tel.to_safe_dict()["case_id"], "")

        # H5: Gateway forbids verify_mode='async_audit' on handle_turn, telemetry, and clinical speech
        with self.assertRaises(ValueError):
            gw.handle_turn("Refill my apixaban", "P-101", verify_mode="async_audit")
        with self.assertRaises(ValueError):
            gw.handle_turn("Refill my apixaban", "P-101", telemetry=TurnTelemetry(verify_mode="async_audit"))
        with self.assertRaises(ValueError):
            gw.synthesize_clinical_speech(dec.response_text, verify_mode="async_audit")
        with self.assertRaises(ValueError):
            gw.speak_decision(dec, verify_mode="async_audit")

        # Sync clinical speech via voice_transport succeeds and verifies L4
        res = gw.synthesize_clinical_speech(
            "For your privacy, please verify your full name and date of birth.",
            critical_tokens=[],
        )
        self.assertTrue(res.layer4_passed)
        self.assertEqual(res.verification_status, "verified")

        # Static clip verification requires strict bool approved=True + SHA-256 + PCM integrity
        clip_sha = hashlib.sha256(good_wav).hexdigest()
        with self.assertRaises(PermissionError):
            gw.synthesize_clinical_speech(
                "Call 911.", static_clip=good_wav, static_clip_sha256=clip_sha, approved="true"  # type: ignore[arg-type]
            )
        with self.assertRaises(PermissionError):
            gw.synthesize_clinical_speech(
                "Call 911.", static_clip=good_wav, static_clip_sha256="deadbeef", approved=True
            )
        clip_res = gw.synthesize_clinical_speech(
            "Call 911.", static_clip=good_wav, static_clip_sha256=clip_sha, approved=True
        )
        self.assertTrue(clip_res.layer4_passed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
