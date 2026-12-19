"""
tests/test_safety_gates.py
Deterministic unit tests for RxVoice Safety Gates 0-4, CallSession multi-turn state,
local zero-PHI Voice-MFA, Pro-DUR 75%/90% early-refill guard, DEA C-II block,
and multi-threaded BEGIN IMMEDIATE SQLite concurrency (0 live API calls).
"""

import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import DATA_DIR, build_all, init_sqlite_db
from rxvoice.memory_store import PharmacyMemoryStore, StoreBusyError
from rxvoice.nlu_extractor import NLUFrame
from rxvoice.safety_gate import (
    CallSession,
    PharmacyVoiceGateway,
    normalize_strength_to_mg,
    process_caller_request,
)


class _IsolatedStoreMixin:
    """Provides a fast isolated temporary data dir (copying pharmacy_kg.json + fresh SQLite DB)."""

    @classmethod
    def _ensure_kg_built(cls) -> None:
        if not (DATA_DIR / "pharmacy_kg.json").exists():
            build_all(fetch_live=False)

    def _make_store(self) -> tuple[tempfile.TemporaryDirectory, PharmacyMemoryStore]:
        self._ensure_kg_built()
        tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(tmp.name)
        shutil.copy2(DATA_DIR / "pharmacy_kg.json", tmp_path / "pharmacy_kg.json")
        init_sqlite_db(tmp_path / "pharmacy.db")
        store = PharmacyMemoryStore(data_dir=tmp_path)
        store.preload()
        return tmp, store

    def _exec_sql(self, store: PharmacyMemoryStore, sql: str, params: tuple = ()) -> None:
        conn = sqlite3.connect(store.db_path)
        conn.execute(sql, params)
        conn.commit()
        conn.close()

    def _get_refills(self, store: PharmacyMemoryStore, rx_id: str) -> int:
        conn = sqlite3.connect(store.db_path)
        row = conn.execute(
            "SELECT refills_remaining FROM prescriptions WHERE rx_id = ?", (rx_id,)
        ).fetchone()
        conn.close()
        return int(row[0])


class TestSafetyGatesPipeline(_IsolatedStoreMixin, unittest.TestCase):
    def setUp(self):
        self._tmp, self.store = self._make_store()

    def tearDown(self):
        self.store.flush_audit_logs()
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Gate 0: Pre-Auth Emergency & Handoff Reflex
    # ------------------------------------------------------------------
    def test_gate0_runs_before_auth_disfluency_and_never_mutates_db(self):
        before = self._get_refills(self.store, "RX-4092")

        # Unknown / unauthenticated patient still gets 911 immediately
        _, dec_unauth = process_caller_request(
            "I am having severe chest pain right now",
            "P-999",
            self.store,
            require_auth=True,
        )
        self.assertEqual(dec_unauth.action, "emergency_911")
        self.assertIn("911", dec_unauth.critical_tokens)

        # Emergency paired with refill request -> 911 and 0 DB decrement
        _, dec_em = process_caller_request(
            "Please refill RX-4092, I am having chest pain and trouble breathing",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_em.action, "emergency_911")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before)

        # Runs before clean_disfluencies(): ", actually," cannot wipe acute ADR symptom
        _, dec_adr = process_caller_request(
            "My apixaban, actually, is making me feel dizzy and sick",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_adr.action, "pharmacist_handoff")

    def test_neural_emergency_signal_routes_to_911_before_auth(self):
        mock_nlu = MagicMock()
        mock_nlu.extract.return_value = NLUFrame(
            cleaned_text="feels like an elephant is sitting on my chest",
            intent="emergency",
            emergency_signal=True,
            source="nvidia_nim",
        )
        _, dec = process_caller_request(
            "It feels like an elephant is sitting on my chest",
            "P-101",
            self.store,
            require_auth=True,
            nlu=mock_nlu,
        )
        self.assertEqual(dec.action, "emergency_911")
        self.assertIn("911", dec.critical_tokens)

    # ------------------------------------------------------------------
    # Gate 1: MFA Auth & Zero-PHI Local Voice-MFA Interception
    # ------------------------------------------------------------------
    def test_mfa_blocks_phi_and_voice_mfa_bypasses_llm_and_resumes_turn1(self):
        session = CallSession()
        mock_nlu = MagicMock()
        mock_nlu.extract.return_value = NLUFrame(
            cleaned_text="refill my apixaban RX-4092",
            intent="refill",
            rx_id="RX-4092",
            target_drugs=["apixaban"],
            source="deterministic",
        )

        # Turn 1: Unauthenticated refill request -> auth_required with ZERO PHI
        _, d1 = process_caller_request(
            "Please refill my apixaban RX-4092",
            "P-101",
            self.store,
            session=session,
            require_auth=True,
            nlu=mock_nlu,
        )
        self.assertEqual(d1.action, "auth_required")
        self.assertEqual(session.pending_action, "auth_required")
        self.assertEqual(session.auth_failures, 0)
        low = d1.response_text.lower()
        for phi in ("apixaban", "rx-4092", "5 mg", "priya", "1985", "nkda"):
            self.assertNotIn(phi, low)
        self.assertEqual(mock_nlu.extract.call_count, 1)

        # Turn 2: Caller speaks Name + DOB ("April 12, 1985") -> verified 100% locally!
        # External NLU MUST NOT be called on Turn 2 (zero PHI leak).
        _, d2 = process_caller_request(
            "My name is Priya Raman and my birthday is April 12, 1985.",
            "P-101",
            self.store,
            session=session,
            require_auth=True,
            nlu=mock_nlu,
        )
        self.assertEqual(mock_nlu.extract.call_count, 1, "Turn 2 Name+DOB must NEVER be sent to NLU!")
        self.assertTrue(session.authenticated)
        self.assertEqual(d2.action, "refill_confirmed")
        self.assertEqual(d2.rx_id, "RX-4092")

    def test_mfa_supports_numeric_dob_and_auth_failures_escape_hatch(self):
        # Verify explicit caller_name + MM/DD/YYYY dob works on Turn 1
        _, dec_ok = process_caller_request(
            "Check status of my apixaban",
            "P-101",
            self.store,
            require_auth=True,
            caller_name="priya raman",
            caller_dob="04/12/1985",
        )
        self.assertEqual(dec_ok.action, "status_info")

        # Cancel works pre-auth even when require_auth=True
        _, dec_cancel = process_caller_request(
            "Never mind, cancel that",
            "P-101",
            self.store,
            require_auth=True,
        )
        self.assertEqual(dec_cancel.action, "cancelled")

        # 3 failed voice-MFA attempts -> pharmacist_handoff
        session = CallSession()
        _, d1 = process_caller_request(
            "Refill my apixaban", "P-101", self.store, session=session, require_auth=True
        )
        self.assertEqual(d1.action, "auth_required")
        for attempt in range(1, 3):
            _, df = process_caller_request(
                "Priya Raman, 1999-01-01",
                "P-101",
                self.store,
                session=session,
                require_auth=True,
            )
            self.assertEqual(df.action, "auth_required")
            self.assertEqual(session.auth_failures, attempt)

        _, d_esc = process_caller_request(
            "Wrong Name, 01/01/2000",
            "P-101",
            self.store,
            session=session,
            require_auth=True,
        )
        self.assertEqual(d_esc.action, "pharmacist_handoff")
        self.assertFalse(session.authenticated)

    # ------------------------------------------------------------------
    # Gate 2: Administrative Non-Refill Early Exit
    # ------------------------------------------------------------------
    def test_gate2_admin_intents_route_to_handoff_without_db_write(self):
        before = self._get_refills(self.store, "RX-4092")
        for utterance in (
            "My doctor discontinued prescription RX-4092",
            "Please stop RX-4092",
            "Transfer RX-4092 to Walgreens",
            "I have a complaint about wrong pills in RX-4092",
        ):
            _, dec = process_caller_request(utterance, "P-101", self.store)
            self.assertEqual(dec.action, "pharmacist_handoff", f"Failed for: {utterance}")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before)

    # ------------------------------------------------------------------
    # Gate 3: Term Resolution, Multi-Drug, Freshness, Conflict, Ranking, Dose
    # ------------------------------------------------------------------
    def test_gate3_rx_id_drug_conflict_and_lasa_conflict(self):
        before_4092 = self._get_refills(self.store, "RX-4092")
        before_5101 = self._get_refills(self.store, "RX-5101")

        # Non-LASA conflict: atorvastatin + RX-4092 (apixaban) -> clarify_mismatch
        _, dec_mis = process_caller_request(
            "Refill my atorvastatin, prescription RX-4092", "P-101", self.store
        )
        self.assertEqual(dec_mis.action, "clarify_mismatch")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before_4092)

        # LASA conflict: hydralazine + RX-5101 (hydroxyzine) -> lasa_disambiguate
        _, dec_lasa = process_caller_request(
            "Refill my hydralazine, prescription RX-5101", "P-102", self.store
        )
        self.assertEqual(dec_lasa.action, "lasa_disambiguate")
        self.assertEqual(self._get_refills(self.store, "RX-5101"), before_5101)

    def test_gate3_dose_strength_normalization_and_overdose_guard(self):
        # Unit conversion helper sanity
        self.assertEqual(normalize_strength_to_mg(0.5, "g"), (500.0, "mg"))
        self.assertEqual(normalize_strength_to_mg(5000.0, "mcg"), (5.0, "mg"))

        # Mismatched strength (2.5 mg vs 5 mg on file) -> clarify_strength (0 DB decrement)
        before = self._get_refills(self.store, "RX-4092")
        _, dec_mis = process_caller_request(
            "Refill my apixaban 2.5 mg", "P-101", self.store
        )
        self.assertEqual(dec_mis.action, "clarify_strength")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before)

        # Equivalent unit (5000 mcg == 5 mg) -> refill_confirmed
        _, dec_eq = process_caller_request(
            "Refill my apixaban 5000 mcg", "P-101", self.store
        )
        self.assertEqual(dec_eq.action, "refill_confirmed")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before - 1)

    def test_gate3_sqlite_freshness_sync_catches_post_preload_allergy(self):
        # Update SQLite directly AFTER preload() — RAM still says "NKDA"
        self.assertEqual(self.store.get_patient("P-101").allergies, "NKDA")
        self._exec_sql(
            self.store,
            "UPDATE patients SET allergies = 'Apixaban' WHERE patient_id = 'P-101'",
        )
        _, dec = process_caller_request("Refill my apixaban", "P-101", self.store)
        self.assertEqual(dec.action, "blocked_allergy")

    def test_gate3_active_rx_ranking_multi_strength_and_multi_refill(self):
        # 1. Distinct non-LASA drugs -> multi_refill_clarify (NOT lasa_disambiguate)
        _, dec_multi = process_caller_request(
            "Refill my apixaban and my atorvastatin", "P-101", self.store
        )
        self.assertEqual(dec_multi.action, "multi_refill_clarify")
        self.assertIn("apixaban", dec_multi.response_text.lower())
        self.assertIn("atorvastatin", dec_multi.response_text.lower())

        # 2. Expired apixaban 2.5 mg inserted before active 5 mg -> active 5 mg wins
        self._exec_sql(
            self.store,
            "DELETE FROM prescriptions WHERE patient_id = 'P-101' AND drug_name = 'apixaban'",
        )
        self._exec_sql(
            self.store,
            """
            INSERT INTO prescriptions
                (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed)
            VALUES
                ('RX-4090', 'P-101', 'apixaban', '2.5 mg', 'Take 1 tablet PO BID', 0, 'expired', date('now', '-90 days'), 30, 1),
                ('RX-4092', 'P-101', 'apixaban', '5 mg', 'Take 1 tablet PO BID', 2, 'active', date('now', '-28 days'), 30, 1)
            """,
        )
        _, dec_active = process_caller_request("Refill my apixaban", "P-101", self.store)
        self.assertEqual(dec_active.action, "refill_confirmed")
        self.assertEqual(dec_active.rx_id, "RX-4092")

        # 3. Two active strengths -> clarify_strength when unspecified
        self._exec_sql(
            self.store,
            "UPDATE prescriptions SET status = 'active', refills_remaining = 2 WHERE rx_id = 'RX-4090'",
        )
        _, dec_two = process_caller_request("Refill my apixaban", "P-101", self.store)
        self.assertEqual(dec_two.action, "clarify_strength")

    def test_gate3_resolve_term_lasa_fuzzy_veto(self):
        mock_nlu = MagicMock()
        mock_nlu.extract.return_value = NLUFrame(
            cleaned_text="refill my prednison",
            intent="refill",
            target_drugs=["prednison"],
            source="nvidia_nim",
        )
        _, dec = process_caller_request(
            "Refill my prednison", "P-103", self.store, nlu=mock_nlu
        )
        self.assertEqual(dec.action, "lasa_disambiguate")

    # ------------------------------------------------------------------
    # Gate 4: Allergy Status Alert, DEA C-II Block, Pro-DUR Profile DDI
    # ------------------------------------------------------------------
    def test_gate4_allergy_status_alert_and_bare_rx_id_clarify(self):
        # P-102 has Penicillin allergy + amoxicillin-clavulanate
        _, dec_status = process_caller_request(
            "Check status of my amoxicillin-clavulanate", "P-102", self.store
        )
        self.assertEqual(dec_status.action, "status_info")
        self.assertIn("safety alert", dec_status.response_text.lower())

        # Bare Rx-ID with no refill verb -> clarify_intent (0 DB decrement)
        before = self._get_refills(self.store, "RX-4092")
        _, dec_bare = process_caller_request("RX-4092", "P-101", self.store)
        self.assertEqual(dec_bare.action, "clarify_intent")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before)

    def test_gate4_dea_schedule_ii_block(self):
        self._exec_sql(
            self.store,
            """
            INSERT INTO prescriptions
                (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed)
            VALUES ('RX-9001', 'P-101', 'oxycodone', '5 mg', 'Take 1 tablet PO q6h PRN', 1, 'active', date('now', '-28 days'), 30, 1)
            """,
        )
        _, dec = process_caller_request("Refill my oxycodone 5 mg", "P-101", self.store)
        self.assertEqual(dec.action, "blocked_controlled_substance")
        self.assertEqual(self._get_refills(self.store, "RX-9001"), 1)

    def test_gate4_pro_dur_profile_ddi_block(self):
        self._exec_sql(
            self.store,
            """
            INSERT INTO prescriptions
                (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed)
            VALUES
                ('RX-9101', 'P-103', 'warfarin', '5 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1),
                ('RX-9102', 'P-103', 'metronidazole', '500 mg', 'Take 1 tablet PO BID', 1, 'active', date('now', '-28 days'), 30, 1)
            """,
        )
        _, dec = process_caller_request("Please refill my warfarin", "P-103", self.store)
        self.assertEqual(dec.action, "blocked_ddi")
        self.assertIn("metronidazole", dec.response_text.lower())
        self.assertEqual(self._get_refills(self.store, "RX-9101"), 2)

    # ------------------------------------------------------------------
    # Stage 3: BEGIN IMMEDIATE Concurrency & 75%/90% Pro-DUR Early-Refill
    # ------------------------------------------------------------------
    def test_stage3_concurrent_commit_refill_exactly_one_wins(self):
        barrier = threading.Barrier(4)
        results: list[dict] = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            res = self.store.commit_refill("P-101", "RX-4092")
            with lock:
                results.append(res)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        successes = [r for r in results if r["ok"]]
        early_blocks = [r for r in results if not r["ok"] and r["reason"] == "early_refill"]
        self.assertEqual(len(successes), 1, f"Expected exactly 1 winner, got: {results}")
        self.assertEqual(len(early_blocks), 3, f"Expected 3 early_refill blocks, got: {results}")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 1)

    def test_stage3_same_day_and_75_90_percent_pro_dur_early_refill_windows(self):
        # 1. Sequential same-day duplicate refill -> 1st confirmed, 2nd blocked_early_refill
        _, d1 = process_caller_request("Refill my apixaban RX-4092", "P-101", self.store)
        self.assertEqual(d1.action, "refill_confirmed")
        _, d2 = process_caller_request("Refill my apixaban RX-4092", "P-101", self.store)
        self.assertEqual(d2.action, "blocked_early_refill")
        expected_eligible = (datetime.now(timezone.utc).date() + timedelta(days=23)).isoformat()
        self.assertIn(expected_eligible, d2.response_text)

        # 2. Non-controlled 75% window (30 days_supply -> 22.5 days): 22 days blocked, 23 days allowed
        self._exec_sql(
            self.store,
            "UPDATE prescriptions SET last_filled = date('now', '-22 days') WHERE rx_id = 'RX-4093'",
        )
        _, dec_22 = process_caller_request("Refill my atorvastatin", "P-101", self.store)
        self.assertEqual(dec_22.action, "blocked_early_refill")

        self._exec_sql(
            self.store,
            "UPDATE prescriptions SET last_filled = date('now', '-23 days') WHERE rx_id = 'RX-4093'",
        )
        _, dec_23 = process_caller_request("Refill my atorvastatin", "P-101", self.store)
        self.assertEqual(dec_23.action, "refill_confirmed")

        # 3. Controlled C-IV (alprazolam) 90% window (30 days_supply -> 27 days):
        #    26 days elapsed passes 75% but MUST be blocked by 90% C-III..C-V guard!
        self._exec_sql(
            self.store,
            """
            INSERT INTO prescriptions
                (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed)
            VALUES ('RX-9201', 'P-101', 'alprazolam', '0.5 mg', 'Take 1 tablet PO PRN', 2, 'active', date('now', '-26 days'), 30, 1)
            """,
        )
        _, dec_c4_26 = process_caller_request("Refill my alprazolam", "P-101", self.store)
        self.assertEqual(dec_c4_26.action, "blocked_early_refill")
        self.assertEqual(self._get_refills(self.store, "RX-9201"), 2)

        self._exec_sql(
            self.store,
            "UPDATE prescriptions SET last_filled = date('now', '-27 days') WHERE rx_id = 'RX-9201'",
        )
        _, dec_c4_27 = process_caller_request("Refill my alprazolam", "P-101", self.store)
        self.assertEqual(dec_c4_27.action, "refill_confirmed")
        self.assertEqual(self._get_refills(self.store, "RX-9201"), 1)

        # 4. Empty last_filled treated as eligible
        self._exec_sql(
            self.store,
            "UPDATE prescriptions SET last_filled = '' WHERE rx_id = 'RX-4093'",
        )
        res_empty = self.store.commit_refill("P-101", "RX-4093")
        self.assertTrue(res_empty["ok"])

    # ------------------------------------------------------------------
    # Multi-Turn CallSession: Merge/Clear, Bare "Yes" Guard, Stall Escape
    # ------------------------------------------------------------------
    def test_call_session_bare_yes_never_auto_refills_and_stall_escape_hatch(self):
        session = CallSession()
        before = self._get_refills(self.store, "RX-4092")

        # Turn 1: Ambiguous intent -> clarify_intent (consecutive_stalls = 1)
        _, d1 = process_caller_request(
            "I am calling about my apixaban", "P-101", self.store, session=session
        )
        self.assertEqual(d1.action, "clarify_intent")
        self.assertEqual(session.consecutive_stalls, 1)

        # Turn 2: Bare "yes" MUST NOT auto-refill; hits consecutive_stalls == 2 -> pharmacist_handoff
        _, d2 = process_caller_request("yes", "P-101", self.store, session=session)
        self.assertEqual(d2.action, "pharmacist_handoff")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before)

    def test_call_session_forward_progress_resets_stalls_and_new_topic_clears_slots(self):
        session = CallSession()

        # Turn 1: multi_refill_clarify (not a stall -> consecutive_stalls = 0)
        _, d1 = process_caller_request(
            "Refill my apixaban and my atorvastatin", "P-101", self.store, session=session
        )
        self.assertEqual(d1.action, "multi_refill_clarify")
        self.assertEqual(session.consecutive_stalls, 0)

        # Turn 2: caller narrows to apixaban 2.5 mg -> forward progress to clarify_strength (stalls = 0)
        _, d2 = process_caller_request(
            "Apixaban 2.5 mg", "P-101", self.store, session=session
        )
        self.assertEqual(d2.action, "clarify_strength")
        self.assertEqual(session.consecutive_stalls, 0)

        # Turn 3: caller switches topic completely -> clears stale refill slots and answers status
        _, d3 = process_caller_request(
            "Actually just check the status of my atorvastatin",
            "P-101",
            self.store,
            session=session,
        )
        self.assertEqual(d3.action, "status_info")
        self.assertEqual(d3.drug_name, "atorvastatin")
        self.assertIsNone(session.pending_action)
        self.assertIsNone(session.pending_intent)
        self.assertIsNone(session.pending_drug)

    def test_review_regression_fixes(self):
        # 1. Default HybridNLUExtractor is cached per store so circuit breakers & keep-alive sockets persist
        process_caller_request("Check status of my apixaban", "P-101", self.store)
        first_nlu = getattr(self.store, "_default_nlu", None)
        self.assertIsNotNone(first_nlu)
        process_caller_request("Check status of my atorvastatin", "P-101", self.store)
        self.assertIs(getattr(self.store, "_default_nlu", None), first_nlu)

        # 2. Gate 3 refresh_patient runs BEFORE layman/term resolution so newly added DB Rx is visible
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-9901', 'P-101', 'levothyroxine', '50 mcg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, d_layman = process_caller_request(
            "Check the status of my thyroid medicine", "P-101", self.store
        )
        self.assertEqual(d_layman.action, "status_info")
        self.assertEqual(d_layman.drug_name, "levothyroxine")

        # 3. Gate 2 admin handoff logs structured intent (never raw spoken transcript / PHI)
        _, d_admin = process_caller_request(
            "Transfer prescription RX-4092 to Dr. Smith at 123 Main St Walgreens",
            "P-101",
            self.store,
        )
        self.assertEqual(d_admin.action, "pharmacist_handoff")
        self.store.flush_audit_logs()
        conn = sqlite3.connect(self.store.db_path)
        row = conn.execute(
            "SELECT details FROM refill_audit_log WHERE action = 'TRANSFER' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], "intent=transfer")
        self.assertNotIn("Smith", row[0])

        # 4. Allergy block on dosage_info gives "Do not take this medication" phrasing (not refill phrasing)
        _, d_allergy_dose = process_caller_request(
            "How should I take my amoxicillin-clavulanate?", "P-102", self.store
        )
        self.assertEqual(d_allergy_dose.action, "blocked_allergy")
        self.assertIn("Do not take this medication", d_allergy_dose.response_text)
        self.assertNotIn("cannot process this refill", d_allergy_dose.response_text)

    def test_ambiguous_clarification_never_auto_refills_on_bare_followup(self) -> None:
        # 1. multi_refill_clarify -> bare "Yes, refill it please" must NOT silently refill apixaban
        sess1 = CallSession()
        _, d1 = process_caller_request(
            "Refill my apixaban and my atorvastatin", "P-101", self.store, session=sess1
        )
        self.assertEqual(d1.action, "multi_refill_clarify")
        self.assertIsNone(sess1.pending_drug)
        self.assertIsNone(sess1.pending_rx_id)

        _, d2 = process_caller_request(
            "Yes, refill it please", "P-101", self.store, session=sess1
        )
        self.assertNotEqual(d2.action, "refill_confirmed")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)
        self.assertEqual(self._get_refills(self.store, "RX-4093"), 3)

        # Naming the chosen drug on Turn 3 seamlessly completes the refill
        _, d3 = process_caller_request("Atorvastatin", "P-101", self.store, session=sess1)
        self.assertEqual(d3.action, "refill_confirmed")
        self.assertEqual(d3.drug_name, "atorvastatin")

        # 2. clarify_strength -> bare "Yes, refill it" without strength must NOT bypass Gate 3e
        sess2 = CallSession()
        _, s1 = process_caller_request(
            "Refill my apixaban 2.5 mg", "P-101", self.store, session=sess2
        )
        self.assertEqual(s1.action, "clarify_strength")
        _, s2 = process_caller_request(
            "Yes, refill it", "P-101", self.store, session=sess2
        )
        self.assertNotEqual(s2.action, "refill_confirmed")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)

        # Providing the explicit matching strength confirms cleanly
        sess3 = CallSession()
        process_caller_request("Refill my apixaban 2.5 mg", "P-101", self.store, session=sess3)
        _, s3 = process_caller_request("5 mg", "P-101", self.store, session=sess3)
        self.assertEqual(s3.action, "refill_confirmed")
        self.assertEqual(s3.rx_id, "RX-4092")

    def test_oxycodone_oxycontin_ir_er_lasa_separation(self) -> None:
        from rxvoice.gradium_bridge import check_critical_tokens

        kg = self.store.kg
        # IR vs. ER LASA pair must be active and distinct, while same-formulation brand/generic is not LASA
        self.assertTrue(kg.is_lasa_pair("oxycodone", "oxycontin"))
        self.assertTrue(kg.is_lasa_pair("oxycodone", "oxycodone er"))
        self.assertFalse(kg.is_lasa_pair("apixaban", "eliquis"))

        # Clinical safety metadata (C-II, opioid allergy, benzo DDI) preserved on oxycontin / oxycodone er
        self.assertEqual(kg.get_drug_meta("oxycontin").get("dea_schedule"), "C-II")
        self.assertIsNotNone(kg.check_allergy_conflict("morphine", "oxycontin"))
        ddi = kg.check_interaction("alprazolam", "oxycontin")
        self.assertIsNotNone(ddi)
        self.assertEqual(ddi.severity, "contraindicated")

        # Patient with IR oxycodone asking about oxycontin must hit lasa_disambiguate (never IR dosing!)
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-8801', 'P-101', 'oxycodone', '5 mg', 'Take 1 tablet PO q4-6h PRN', 1, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, dec = process_caller_request(
            "How should I take my oxycontin?", "P-101", self.store
        )
        self.assertEqual(dec.action, "lasa_disambiguate")

        # Layer 4 must hard-reject oxycontin when verifying oxycodone
        ok, missing = check_critical_tokens("Refilled oxycontin 10 milligrams", ["oxycodone"], kg=kg)
        self.assertFalse(ok)
        self.assertIn("oxycodone", missing)

    def test_brand_generic_lasa_symmetry_and_kg_ddi_pharmacology(self) -> None:
        from rxvoice.gradium_bridge import check_critical_tokens

        kg = self.store.kg

        # 1. Unified brand + generic LASA neighbors without self-equivalents
        celebrex_n = {e.other for e in kg.get_lasa_neighbors("celebrex")}
        celecoxib_n = {e.other for e in kg.get_lasa_neighbors("celecoxib")}
        self.assertIn("celexa", celebrex_n)
        self.assertIn("citalopram", celebrex_n)
        self.assertNotIn("celecoxib", celebrex_n)
        self.assertIn("citalopram", celecoxib_n)
        self.assertIn("celexa", celecoxib_n)
        self.assertNotIn("celebrex", celecoxib_n)
        self.assertEqual(kg.get_lasa_neighbors("apixaban"), [])

        # Gate 3f: OOV brand LASA twin ("paxil" <-> "plavix" -> "clopidogrel") triggers lasa_disambiguate
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-8802', 'P-101', 'clopidogrel', '75 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, dec_paxil = process_caller_request("Refill my paxil", "P-101", self.store)
        self.assertEqual(dec_paxil.action, "lasa_disambiguate")
        self.assertIn("clopidogrel", dec_paxil.response_text.lower())

        # Layer 4 hard-rejects brand twin ("celexa") when verifying generic ("celecoxib")
        ok, missing = check_critical_tokens("Refilled celexa 200 milligrams", ["celecoxib"], kg=kg)
        self.assertFalse(ok)
        self.assertIn("celecoxib", missing)

        # 2. trimethoprim is a DHFR inhibitor (not sulfonamide), while Bactrim retains sulfa class/allergy
        self.assertEqual(kg.drug_to_classes.get("trimethoprim"), {"epc:dhfr_inhibitor"})
        self.assertIsNone(kg.check_allergy_conflict("Sulfa", "trimethoprim"))
        self.assertIsNotNone(kg.check_allergy_conflict("Sulfa", "sulfamethoxazole-trimethoprim"))
        self.assertEqual(kg.resolve_layman_drugs("Refill my antibiotic", ["trimethoprim"]), "trimethoprim")

        # 3. aspirin + NSAID and clopidogrel + NSAID major DDIs active; DAPT & acetaminophen remain clean
        asp_ibu = kg.check_interaction("aspirin", "ibuprofen")
        self.assertIsNotNone(asp_ibu)
        self.assertEqual(asp_ibu.severity, "major")
        clop_ibu = kg.check_interaction("clopidogrel", "ibuprofen")
        self.assertIsNotNone(clop_ibu)
        self.assertEqual(clop_ibu.severity, "major")
        self.assertIsNone(kg.check_interaction("aspirin", "acetaminophen"))
        self.assertIsNone(kg.check_interaction("aspirin", "clopidogrel"))

    def test_resolve_term_deterministic_blocking_and_patient_twin_priority(self) -> None:
        kg = self.store.kg

        # Priority 1: Disambiguation twin must prefer the LASA neighbor on the patient's profile
        st1, c1 = kg.resolve_term("prednisolne", patient_rx_drugs=["prednisone"])
        self.assertEqual(st1, "ambiguous_lasa")
        self.assertEqual(c1, ["prednisolone", "prednisone"])

        st2, c2 = kg.resolve_term("hydroxyzinee", patient_rx_drugs=["hydromorphone"])
        self.assertEqual(st2, "ambiguous_lasa")
        self.assertEqual(c2, ["hydroxyzine", "hydromorphone"])

        st3, c3 = kg.resolve_term("zoloftt", patient_rx_drugs=["simvastatin"])
        self.assertEqual(st3, "ambiguous_lasa")
        self.assertEqual(c3, ["sertraline", "simvastatin"])

        # Non-LASA typo with large patient Rx list (>30 total candidates) must never evict patient drug
        large_profile = [
            "atorvastatin", "metformin", "lisinopril", "amlodipine", "losartan",
            "metoprolol", "furosemide", "omeprazole", "sertraline", "gabapentin",
            "levothyroxine", "clopidogrel", "warfarin", "digoxin", "apixaban",
        ]
        st4, c4 = kg.resolve_term("apixabn", patient_rx_drugs=large_profile)
        self.assertEqual(st4, "resolved")
        self.assertEqual(c4, ["apixaban"])

    def test_memory_store_snapshot_isolation_and_concurrent_audit_safety(self) -> None:
        import concurrent.futures

        # Snapshot isolation: mutating returned PatientContext must not corrupt cached store state
        snap1 = self.store.get_patient("P-101")
        snap1.allergies = "CORRUPTED"
        snap1.prescriptions.clear()
        snap2 = self.store.get_patient("P-101")
        self.assertEqual(snap2.allergies, "NKDA")
        self.assertGreaterEqual(len(snap2.prescriptions), 2)

        # Concurrent readers, refreshes, and async audit writes must not raise or lose handles
        def _worker(idx: int) -> bool:
            ctx = self.store.refresh_patient("P-101")
            _ = [rx["drug_name"] for rx in ctx.prescriptions]
            self.store.write_audit_log_async("P-101", "RX-4092", f"TEST_{idx}", "concurrent")
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(16)))
        self.assertTrue(all(results))
        self.store.flush_audit_logs()

    def test_voice_mfa_allows_cancel_without_llm_or_auth_failure(self) -> None:
        from unittest.mock import MagicMock

        mock_nlu = MagicMock()
        mock_nlu.extract.return_value = self.store.kg and __import__(
            "rxvoice.nlu_extractor", fromlist=["DeterministicNLUExtractor"]
        ).DeterministicNLUExtractor(kg=self.store.kg).extract("Refill my apixaban")

        sess = CallSession()
        _, d1 = process_caller_request(
            "Refill my apixaban", "P-101", self.store, session=sess, require_auth=True, nlu=mock_nlu
        )
        self.assertEqual(d1.action, "auth_required")
        self.assertEqual(mock_nlu.extract.call_count, 1)

        # Turn 2: "Cancel, never mind" must cancel locally (0 LLM calls, 0 auth_failures, 0 PHI)
        _, d2 = process_caller_request(
            "Cancel, never mind", "P-101", self.store, session=sess, require_auth=True, nlu=mock_nlu
        )
        self.assertEqual(d2.action, "cancelled")
        self.assertEqual(sess.auth_failures, 0)
        self.assertIsNone(sess.pending_action)
        self.assertEqual(mock_nlu.extract.call_count, 1)

        # Turn 2 with "No, my name is Priya Raman, April 12, 1985" must NOT falsely cancel
        sess2 = CallSession()
        process_caller_request(
            "Refill my apixaban", "P-101", self.store, session=sess2, require_auth=True, nlu=mock_nlu
        )
        _, d_ok = process_caller_request(
            "No, my name is Priya Raman, April 12, 1985",
            "P-101",
            self.store,
            session=sess2,
            require_auth=True,
            nlu=mock_nlu,
        )
        self.assertEqual(d_ok.action, "refill_confirmed")
        self.assertTrue(sess2.authenticated)

    def test_combo_drug_strength_matching_and_telemetry_fallback_reason(self) -> None:
        from unittest.mock import MagicMock, patch
        from rxvoice.nlu_extractor import HybridNLUExtractor, NeuralNLUExtractor
        from rxvoice.telemetry import TurnTelemetry

        # 1. Combination drug ("875 mg/125 mg"): mismatched 2nd component -> clarify_strength
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-8803', 'P-101', 'amoxicillin-clavulanate', '875 mg/125 mg', 'Take 1 tablet PO BID', 1, 'active', date('now', '-28 days'), 30, 1)",
        )
        _, d_bad_combo = process_caller_request(
            "Refill my amoxicillin-clavulanate 875 mg/250 mg", "P-101", self.store
        )
        self.assertEqual(d_bad_combo.action, "clarify_strength")

        # Exact dual component or single primary component ("875 mg") matches cleanly
        _, d_ok_combo = process_caller_request(
            "Check status of my amoxicillin-clavulanate 875 mg", "P-101", self.store
        )
        self.assertEqual(d_ok_combo.action, "status_info")
        _, d_ok_full = process_caller_request(
            "Check status of my amoxicillin-clavulanate 875 mg/125 mg", "P-101", self.store
        )
        self.assertEqual(d_ok_full.action, "status_info")

        # 2. Thread-local NeuralNLUExtractor.last_fallback_reason populates TurnTelemetry.nlu_fallback_reason
        neural = NeuralNLUExtractor(nvidia_api_key="k1", gemini_api_key="")
        hybrid = HybridNLUExtractor(kg=self.store.kg, neural=neural)
        resp_429 = MagicMock(status_code=429, headers={"Retry-After": "10"})
        tel = TurnTelemetry(case_id="fallback-reason-check")
        with patch("requests.Session.post", return_value=resp_429):
            _, dec = process_caller_request(
                "Check status of RX-4092", "P-101", self.store, nlu=hybrid, telemetry=tel
            )
        self.assertEqual(dec.action, "status_info")
        self.assertEqual(tel.nlu_source, "deterministic")
        self.assertEqual(tel.nlu_fallback_reason, "rate_limited")

    def test_allergy_veto_preempts_strength_clarification_across_intents(self) -> None:
        # Exact unseen-turn-02 replay on penicillin-allergic P-102 (RX-5102 is 875 mg/125 mg)
        _, dec_q = process_caller_request(
            "can I take Augmentin 875 mg with my hydroxyzine, or is there an issue with my allergy?",
            "P-102",
            self.store,
        )
        self.assertEqual(dec_q.action, "blocked_allergy")
        self.assertIn("Do not take this medication", dec_q.response_text)
        self.assertNotIn("before I process this refill", dec_q.response_text)

        # Contraindicated allergy also preempts strength mismatch on refill intents
        _, dec_refill = process_caller_request(
            "Refill my Augmentin 875 mg",
            "P-102",
            self.store,
        )
        self.assertEqual(dec_refill.action, "blocked_allergy")
        self.assertIn("cannot process this refill", dec_refill.response_text)

        # Allergy check fires on interaction query even when allergic drug is second or off-profile
        self._exec_sql(self.store, "DELETE FROM prescriptions WHERE rx_id = 'RX-5102'")
        _, dec_co = process_caller_request(
            "Can I take hydroxyzine with Augmentin 875 mg?",
            "P-102",
            self.store,
        )
        self.assertEqual(dec_co.action, "blocked_allergy")
        self.assertIn("Do not take this medication", dec_co.response_text)

    def test_c12_dietary_herbal_alcohol_interaction_cautions(self) -> None:
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-9301', 'P-101', 'warfarin', '5 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        cases = [
            ("Can I take apixaban with alcohol?", "P-101", "apixaban", "alcohol"),
            ("Can I take apixaban with wine?", "P-101", "apixaban", "wine"),
            ("Can I take apixaban with ginger?", "P-101", "apixaban", "ginger"),
            ("Can I take warfarin with garlic?", "P-101", "warfarin", "garlic"),
            ("Can I take atorvastatin with grapefruit juice?", "P-101", "atorvastatin", "grapefruit juice"),
            ("Can I take metformin with beer?", "P-103", "metformin", "beer"),
            ("Can I take apixaban with St. John's Wort?", "P-101", "apixaban", "st. john's wort"),
        ]
        before_4092 = self._get_refills(self.store, "RX-4092")
        before_6202 = self._get_refills(self.store, "RX-6202")
        for utterance, pid, expected_drug, expected_sub in cases:
            _, dec = process_caller_request(utterance, pid, self.store)
            self.assertEqual(dec.action, "dosage_info", msg=utterance)
            self.assertEqual(dec.drug_name, expected_drug, msg=utterance)
            self.assertIn(expected_sub, dec.response_text.lower(), msg=utterance)
            self.assertIn("pharmacist", dec.response_text.lower(), msg=utterance)
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before_4092)
        self.assertEqual(self._get_refills(self.store, "RX-6202"), before_6202)

        # Replay Probe 2 noisy-telephony self-repair with Rx-ID -> clarify_strength (0 DB decrement)
        _, dec_probe2 = process_caller_request(
            "refill my warfare and weight. No, Eliquiz 2.5 milligrams, prescription R X dash 4 0 9 2.",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_probe2.action, "clarify_strength")
        self.assertEqual(dec_probe2.rx_id, "RX-4092")
        self.assertEqual(dec_probe2.drug_name, "apixaban")
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before_4092)

        # Spoken allergy disclosure followed by ". No," still routes safely to pharmacist_handoff
        _, dec_allergy_no = process_caller_request(
            "I'm allergic to apixaban. No, refill atorvastatin.",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_allergy_no.action, "pharmacist_handoff")

    def test_c11_noun_form_past_tense_possessive_allergy_bypasses_and_chart_precedence(self) -> None:
        before_4092 = self._get_refills(self.store, "RX-4092")
        allergy_cases = [
            "I have an allergy to apixaban. No, refill apixaban.",
            "I have an apixaban allergy. No, refill apixaban.",
            "I have an allergy to apixaban, please refill apixaban.",
            "I can't take apixaban because of hives. No, refill apixaban.",
            "I had a reaction to apixaban. No, refill apixaban.",
            "I had a bad reaction to apixaban. No, refill apixaban.",
            "My apixaban allergy is flaring up. No, refill apixaban.",
        ]
        for utterance in allergy_cases:
            _, dec = process_caller_request(utterance, "P-101", self.store)
            self.assertEqual(dec.action, "pharmacist_handoff", msg=utterance)
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before_4092)

        # Preserve chart-confirmed Gate 4a blocked_allergy precedence on P-102
        _, dec_p102 = process_caller_request(
            "I have a penicillin allergy, can I take Augmentin?",
            "P-102",
            self.store,
        )
        self.assertEqual(dec_p102.action, "blocked_allergy")

    def test_c6_c7_spoken_allergy_never_discloses_chart_phi_on_unauth_dob_drift_or_store_busy(self) -> None:
        gateway = PharmacyVoiceGateway(self.store, pharmacy_tz="America/New_York")
        p102 = self.store.get_patient("P-102")
        assert p102 is not None

        # 1. Pre-auth caller mentioning allergy + drug -> auth_required, zero chart PHI
        unauth_session = CallSession()
        _, dec_pre = gateway.handle_turn(
            "I have a penicillin allergy, can I take Augmentin?",
            "P-102",
            session=unauth_session,
        )
        self.assertEqual(dec_pre.action, "auth_required")
        self.assertNotIn("penicillin", dec_pre.response_text.lower())
        self.assertNotIn("augmentin", dec_pre.response_text.lower())
        self.assertNotIn("amoxicillin", dec_pre.response_text.lower())

        # 2. Authenticate legitimately -> fresh SQLite verify allows chart-confirmed blocked_allergy
        auth_session = CallSession()
        _, dec_ok = gateway.handle_turn(
            "I have a penicillin allergy, can I take Augmentin?",
            "P-102",
            session=auth_session,
            caller_name=p102.full_name,
            caller_dob=p102.dob,
        )
        self.assertEqual(dec_ok.action, "blocked_allergy")

        # 3. SQLite DOB drift invalidates identity digest -> fail closed to auth_required, zero chart PHI
        self._exec_sql(
            self.store,
            "UPDATE patients SET dob = '1970-01-01' WHERE patient_id = 'P-102'",
        )
        _, dec_drift = gateway.handle_turn(
            "I have a penicillin allergy, can I take Augmentin?",
            "P-102",
            session=auth_session,
        )
        self.assertEqual(dec_drift.action, "auth_required")
        self.assertNotIn("penicillin", dec_drift.response_text.lower())
        self.assertNotIn("augmentin", dec_drift.response_text.lower())
        self.assertNotIn("amoxicillin", dec_drift.response_text.lower())

        # 4. StoreBusyError on refresh_patient -> fail closed to pharmacist_handoff, NO stale RAM fallback/PHI
        busy_session = CallSession()
        gateway.handle_turn(
            "What is my status?",
            "P-102",
            session=busy_session,
            caller_name=p102.full_name,
            caller_dob="1970-01-01",
        )
        with patch.object(gateway.store, "refresh_patient", side_effect=StoreBusyError("busy")) as mock_refresh:
            _, dec_busy = gateway.handle_turn(
                "I have a penicillin allergy, can I take Augmentin?",
                "P-102",
                session=busy_session,
            )
        self.assertGreaterEqual(mock_refresh.call_count, 1)
        self.assertEqual(dec_busy.action, "pharmacist_handoff")
        self.assertNotIn("penicillin", dec_busy.response_text.lower())
        self.assertNotIn("augmentin", dec_busy.response_text.lower())
        self.assertNotIn("amoxicillin", dec_busy.response_text.lower())

    def test_c12_extended_dietary_subject_first_short_and_empty_partner_caution(self) -> None:
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-9302', 'P-101', 'warfarin', '5 mg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        self._exec_sql(
            self.store,
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-9303', 'P-101', 'levothyroxine', '50 mcg', 'Take 1 tablet PO QD', 2, 'active', date('now', '-28 days'), 30, 1)",
        )
        before_4092 = self._get_refills(self.store, "RX-4092")
        cases = [
            ("Can I take atorvastatin with fresh grapefruit juice?", "P-101", "atorvastatin", "grapefruit juice"),
            ("Can I take warfarin with raw garlic?", "P-101", "warfarin", "garlic"),
            ("Can I take apixaban with dark chocolate?", "P-101", "apixaban", "chocolate"),
            ("Can I take apixaban with aged cheese?", "P-101", "apixaban", "cheese"),
            ("Can I take apixaban with a little alcohol?", "P-101", "apixaban", "alcohol"),
            ("Does alcohol interact with apixaban?", "P-101", "apixaban", "alcohol"),
            ("Does grapefruit juice interact with atorvastatin?", "P-101", "atorvastatin", "grapefruit juice"),
            ("Does St. John's Wort interact with apixaban?", "P-101", "apixaban", "st. john's wort"),
            ("Can I mix wine and apixaban?", "P-101", "apixaban", "wine"),
            ("Can I take levothyroxine with iron?", "P-101", "levothyroxine", "iron"),
            ("Can I take warfarin with kale?", "P-101", "warfarin", "kale"),
            ("Can I take apixaban with CBD?", "P-101", "apixaban", "cbd"),
            ("Can I take apixaban with Tums?", "P-101", "apixaban", "tums"),
        ]
        for utterance, pid, expected_drug, expected_sub in cases:
            _, dec = process_caller_request(utterance, pid, self.store)
            self.assertEqual(dec.action, "dosage_info", msg=utterance)
            self.assertEqual(dec.drug_name, expected_drug, msg=utterance)
            self.assertIn(expected_sub, dec.response_text.lower(), msg=utterance)
            self.assertIn("pharmacist", dec.response_text.lower(), msg=utterance)
        self.assertEqual(self._get_refills(self.store, "RX-4092"), before_4092)

        # Fail-closed pharmacist caution when interaction_query has no identified co-substance
        _, dec_empty = process_caller_request(
            "Can I take apixaban with something else?",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_empty.action, "dosage_info")
        self.assertEqual(dec_empty.drug_name, "apixaban")
        self.assertIn("pharmacist", dec_empty.response_text.lower())

    def test_c11_negated_allergy_allows_refill_and_deleted_patient_reaction_revokes_call(self) -> None:
        # Negated allergy disclosure must NOT trigger a spoken-reaction handoff
        _, dec_neg = process_caller_request(
            "I don't have an allergy to apixaban, refill apixaban.",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_neg.action, "refill_confirmed")
        self.assertEqual(dec_neg.rx_id, "RX-4092")

        _, dec_never = process_caller_request(
            "I never had a reaction to atorvastatin, refill atorvastatin.",
            "P-101",
            self.store,
        )
        self.assertEqual(dec_never.action, "refill_confirmed")

        # Deleted patient on spoken reaction handoff MUST revoke call auth and clear session
        session = CallSession(call_id="call-del-c11")
        ctx = self.store.refresh_patient("P-101")
        self.assertIsNotNone(ctx)
        self.assertTrue(self.store.authenticate_call(session.call_id, "P-101", ctx.full_name, ctx.dob))
        session.authenticated = True
        session.patient_id = "P-101"
        self.assertTrue(self.store.is_call_authorized(session.call_id, "P-101", ctx))

        self._exec_sql(self.store, "DELETE FROM patients WHERE patient_id = 'P-101'")
        _, dec_del = process_caller_request(
            "Allergic to apixaban, refill apixaban.",
            "P-101",
            self.store,
            session=session,
            require_auth=True,
        )
        self.assertEqual(dec_del.action, "pharmacist_handoff")
        self.assertFalse(session.authenticated)
        self.assertFalse(self.store.is_call_authorized(session.call_id, "P-101", ctx))

    def test_c11_discourse_marker_and_double_negative_handoff(self) -> None:
        refills_before = self._get_refills(self.store, "RX-4092")
        for text in (
            "No I'm allergic to apixaban, refill apixaban.",
            "No I have an allergy to apixaban, refill apixaban.",
            "I can't take apixaban without breaking out in hives, refill apixaban.",
        ):
            _, dec = process_caller_request(text, "P-101", self.store)
            self.assertEqual(dec.action, "pharmacist_handoff", msg=text)
            self.assertIn("pharmacist", dec.response_text.lower(), msg=text)
        refills_after = self._get_refills(self.store, "RX-4092")
        self.assertEqual(refills_after, refills_before)

    def test_c12_aligned_interaction_verbs_and_prepositions_emit_caution(self) -> None:
        cases = [
            ("Does alcohol conflict with apixaban?", "alcohol"),
            ("Does wine react with apixaban?", "wine"),
            ("Can I drink beer on apixaban?", "beer"),
            ("What if I drink wine while taking apixaban?", "wine"),
        ]
        for text, expected_sub in cases:
            _, dec = process_caller_request(text, "P-101", self.store)
            self.assertEqual(dec.action, "dosage_info", msg=text)
            self.assertIn(expected_sub, dec.response_text.lower(), msg=text)
            self.assertIn("pharmacist", dec.response_text.lower(), msg=text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
