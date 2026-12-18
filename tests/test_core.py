"""
tests/test_core.py
Local unit tests for RxVoice deterministic pipeline (data, normalizer, memory, safety gate, eval).
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import build_all
from rxvoice.eval_harness import run_4layer_eval
from rxvoice.gradium_bridge import check_critical_tokens
from rxvoice.normalizer import ClinicalNormalizer


class TestRxVoiceCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        tmp_data = Path(cls._tmp_dir.name)
        tmp_kg = tmp_data / "pharmacy_kg.json"
        cls._data_patches = [
            patch("rxvoice.build_data.DATA_DIR", tmp_data),
            patch("rxvoice.memory_store.DATA_DIR", tmp_data),
            patch("rxvoice.knowledge_graph.DEFAULT_KG_PATH", tmp_kg),
            patch("rxvoice.normalizer.DEFAULT_KG_PATH", tmp_kg),
            patch("rxvoice.gradium_bridge.DEFAULT_KG_PATH", tmp_kg),
        ]
        for p in cls._data_patches:
            p.start()
        build_all(fetch_live=False, reset_db=True)

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls._data_patches):
            p.stop()
        cls._tmp_dir.cleanup()

    def test_normalizer_rx001_and_rx002(self):
        norm = ClinicalNormalizer()
        rx001 = (
            "Rx: Amoxicillin-clavulanate 875 mg/125 mg PO BID × 7 days. "
            "Metformin ER 500 mg qHS. Atorvastatin 20 mg nocte. Allergies: NKDA. "
            "Refills: 0. Dr. S. Okonkwo-Hernández, MBBS, MD. DEA # FO1234563."
        )
        out1 = norm.normalize(rx001)
        self.assertIn("Prescription:", out1)
        self.assertIn("875 milligrams and 125 milligrams", out1)
        self.assertIn("by mouth twice daily for 7 days", out1)
        self.assertIn("extended release", out1)
        self.assertIn("every night at bedtime", out1)
        self.assertIn("at night", out1)
        self.assertIn("no known drug allergies", out1)
        self.assertIn("D E A number F O 1 2 3 4 5 6 3", out1)

        rx002 = (
            "Take 1 tablet (5 mg) of apixaban twice daily. Do not take with ibuprofen 400 mg. "
            "Next INR check 12/12/2026 at 08:30. Pharmacy: Main St. Pharmacy, ph. (415) 555-0142."
        )
        out2 = norm.normalize(rx002)
        self.assertIn("5 milligrams", out2)
        self.assertIn("I N R", out2)
        self.assertIn("December 12, 2026 at 8:30 A M", out2)
        self.assertIn("Main Street Pharmacy", out2)
        self.assertIn("4 1 5, 5 5 5, 0 1 4 2", out2)

    def test_normalizer_decimal_and_phonetics(self):
        norm = ClinicalNormalizer()
        out = norm.normalize("Take apixaban 0.5 mg RX-4092", use_phonetics=True)
        self.assertIn("uh-pik-suh-ban", out)
        self.assertIn("zero point five milligrams", out)
        self.assertIn("R X, 4, 0, 9, 2", out)

    def test_critical_token_checker(self):
        ok, missing = check_critical_tokens(
            "Confirmed prescription R X 4 0 9 2 for apixaban 5 milligrams.",
            ["RX-4092", "apixaban", "5 mg"],
        )
        self.assertTrue(ok, f"Unexpected missing tokens: {missing}")

        ok2, missing2 = check_critical_tokens(
            "Confirmed prescription for aspirin 50 milligrams.",
            ["apixaban", "15 mg"],
        )
        self.assertFalse(ok2)
        self.assertEqual(len(missing2), 2)

        # Syllable-joined phonetic STT output (e.g. "uh pik suh ban" -> "apixaban")
        ok3, missing3 = check_critical_tokens(
            "Confirmed refill for uh pik suh ban 5 milligrams.",
            ["apixaban", "5 mg"],
        )
        self.assertTrue(ok3, f"Syllable-joined check failed: {missing3}")

        # Multi-number ratio tokens (e.g. "875 mg/125 mg" -> "875 milligrams and 125 milligrams")
        ok4, missing4 = check_critical_tokens(
            "Safety alert: penicillin allergy conflicts with amoxicillin clavulunate 875 milligrams and 125 milligrams.",
            ["penicillin", "amoxicillin-clavulanate", "875 mg/125 mg"],
        )
        self.assertTrue(ok4, f"Multi-number ratio check failed: {missing4}")

        # Spoken number words ("one" -> "1") and no substring false positives ("0" in "6202")
        ok5, missing5 = check_critical_tokens(
            "confirmed, I have refilled prescription RX4092 for Apixaban 5mg. You have one refills remaining.",
            ["RX-4092", "apixaban", "5 mg", "1"],
        )
        self.assertTrue(ok5, f"Spoken number word check failed: {missing5}")

        ok6, _ = check_critical_tokens("prescription RX6202 has two refills.", ["0"])
        self.assertFalse(ok6)

    def test_extract_rx_id_spoken_dash(self):
        from rxvoice.safety_gate import extract_rx_id

        self.assertEqual(extract_rx_id("prescription R X dash 4092 please"), "RX-4092")
        self.assertEqual(extract_rx_id("R X hyphen 5 1 0 1"), "RX-5101")
        self.assertEqual(extract_rx_id("prescription are X-4092 please"), "RX-4092")
        self.assertEqual(extract_rx_id("prescription our ex four oh nine two"), "RX-4092")
        self.assertEqual(
            extract_rx_id("refill number 4092 please", patient_rx_ids=["RX-4092", "RX-4105"]),
            "RX-4092",
        )
        # Arbitrary prefixes and 3-digit IDs
        self.assertEqual(extract_rx_id("please refill id-234"), "ID-234")
        self.assertEqual(extract_rx_id("check pid dash 9274"), "PID-9274")
        self.assertEqual(
            extract_rx_id("refill 234 please", patient_rx_ids=["id-234", "xyz-2937"]),
            "id-234",
        )
        # Dose numbers like 500 mg must not false-match an ID
        self.assertIsNone(extract_rx_id("metformin 500 mg refill", patient_rx_ids=["id-500"]))

    def test_layman_class_fallback(self):
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import process_caller_request

        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, decision = process_caller_request("I need a refill for my blood thinner please", "P-101", store)
        self.assertEqual(decision.action, "refill_confirmed")
        self.assertEqual(decision.drug_name, "apixaban")
        store.flush_audit_logs()

    def test_multi_drug_resolution_with_fuzzy(self):
        from rxvoice.safety_gate import resolve_drugs

        known = ["apixaban", "ibuprofen", "metformin"]
        best, all_drugs = resolve_drugs("Can I take a pix a ban with ibuprofen?", known)
        self.assertIn("ibuprofen", all_drugs)
        self.assertIn("apixaban", all_drugs)
        self.assertIsNotNone(best)

        # Clean LASA drug must not fuzzy-match its own twin from the same word span
        best_lasa, all_lasa = resolve_drugs("I meant prednisone 10 milligrams.", ["prednisone", "prednisolone"])
        self.assertEqual(best_lasa, "prednisone")
        self.assertEqual(all_lasa, ["prednisone"])

    def test_normalizer_rx_id_comma_pacing(self):
        norm = ClinicalNormalizer()
        out = norm.normalize("Check RX-6202, MED-7319, and ID-234.")
        self.assertIn("R X, 6, 2, 0, 2", out)
        self.assertIn("M E D, 7, 3, 1, 9", out)
        self.assertIn("I D, 2, 3, 4", out)

    def test_tougher_clinical_prescriptions(self):
        norm = ClinicalNormalizer()
        insulin = norm.normalize("Rx: Insulin glargine U-100 10 units SubQ AC.")
        self.assertIn("subcutaneous", insulin)
        self.assertIn("before meals", insulin)

        peds = norm.normalize("Digoxin 0.125 mg PO q12h. Vancomycin 500 mg IVPB q8h.")
        self.assertIn("zero point one two five milligrams", peds)
        self.assertIn("every 12 hours", peds)
        self.assertIn("intravenous piggyback", peds)
        self.assertIn("every 8 hours", peds)

        inhaler = norm.normalize("Albuterol MDI 2 puffs q6h PRN. Timolol 1 drop OU BID.")
        self.assertIn("metered dose inhaler", inhaler)
        self.assertIn("every 6 hours", inhaler)
        self.assertIn("as needed", inhaler)
        self.assertIn("both eyes", inhaler)
        self.assertIn("twice daily", inhaler)

    def test_gradium_bridge_cache_for_boosted_stt_and_stream_tts(self):
        import hashlib
        import tempfile
        from rxvoice.gradium_bridge import GradiumBridge

        with tempfile.TemporaryDirectory() as tmp:
            bridge = GradiumBridge(api_key="dummy", cache_dir=Path(tmp), enable_disk_cache=True)
            fake_wav = b"RIFF0000WAVEfmt "
            boost_sig = "|default|en|boost-123|2.0|apixaban,hydralazine"
            stt_key = hashlib.sha256(fake_wav + boost_sig.encode("utf-8")).hexdigest()[:32]
            (Path(tmp) / f"stt_{stt_key}.txt").write_text("refill apixaban", encoding="utf-8")

            text, stt_ms = bridge.stt_wav(
                fake_wav,
                keyword_boost_id="boost-123",
                keywords=["apixaban", "hydralazine"],
            )
            self.assertEqual(text, "refill apixaban")
            self.assertEqual(stt_ms, 0.0)

            tts_key = hashlib.sha256(b"stream|default|en|v1|0.0|wav|Hello").hexdigest()[:32]
            (Path(tmp) / f"tts_stream_{tts_key}.wav").write_bytes(fake_wav)
            wav_out, ttfa_ms, total_ms = bridge.tts_stream_wav("Hello", voice_id="v1")
            self.assertEqual(wav_out, fake_wav)
            self.assertEqual(ttfa_ms, 0.0)
            self.assertEqual(total_ms, 0.0)

    def test_hybrid_stt_keyword_builder(self):
        from rxvoice.memory_store import PharmacyMemoryStore

        store = PharmacyMemoryStore()
        store.preload()
        # P-102 has hydralazine; symmetric LASA must include hydroxyzine too
        words = store.build_stt_keywords(patient_id="P-102", max_variants=500)
        self.assertLessEqual(len(words), 500)
        self.assertIn("hydralazine", words)
        self.assertIn("Hydralazine", words)
        self.assertIn("hydroxyzine", words)
        self.assertIn("Hydroxyzine", words)
        # Tier 2 OTC fallback
        self.assertIn("ibuprofen", words)
        # Token splitting on hyphenated drugs
        self.assertIn("amoxicillin", words)
        self.assertIn("clavulanate", words)
        # Cap enforcement
        capped = store.build_stt_keywords(patient_id="P-101", max_variants=6)
        self.assertEqual(len(capped), 6)

    def test_4layer_eval_deterministic(self):
        rows = run_4layer_eval(bridge=None, use_audio=False)
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertTrue(row["L3_state_ok"], f"Failed state check: {row}")
            self.assertTrue(row["L3_db_state_ok"], f"Failed DB state check: {row}")
            self.assertTrue(row["L2_concise"], f"Too verbose: {row}")

    def test_judge_audit_fixes(self):
        import sqlite3
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import process_caller_request

        # 1. mEq and IU unit expansion in ClinicalNormalizer
        norm = ClinicalNormalizer()
        self.assertIn("20 milliequivalents", norm.normalize("Potassium chloride 20 mEq PO QD"))
        self.assertIn("1000 international units", norm.normalize("Vitamin D 1000 IU PO QD"))

        # 2. LASA drugs (metronidazole -> metformin twin on P-103)
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, lasa_dec = process_caller_request("Can I refill my metronidazole?", "P-103", store)
        self.assertEqual(lasa_dec.action, "lasa_disambiguate")

        # 3. Generalized direct & class allergy gate (persisted in SQLite for Gate 3b freshness sync)
        conn = sqlite3.connect(store.db_path)
        conn.execute("UPDATE patients SET allergies = 'Sulfa, Atorvastatin' WHERE patient_id = 'P-101'")
        conn.commit()
        conn.close()
        _, allergy_dec = process_caller_request("Please refill my atorvastatin.", "P-101", store)
        self.assertEqual(allergy_dec.action, "blocked_allergy")
        self.assertIn("atorvastatin", allergy_dec.response_text.lower())

        # 4. Singular/plural refill grammar ("1 refill remaining") + background audit log
        conn = sqlite3.connect(store.db_path)
        conn.execute("UPDATE patients SET allergies = 'NKDA' WHERE patient_id = 'P-101'")
        conn.commit()
        conn.close()
        _, refill_dec = process_caller_request("Please refill my apixaban RX-4092.", "P-101", store)
        self.assertEqual(refill_dec.action, "refill_confirmed")
        self.assertIn("1 refill remaining.", refill_dec.response_text)
        store.flush_audit_logs()
        conn = sqlite3.connect(store.db_path)
        audit_rows = conn.execute("SELECT rx_id, action FROM refill_audit_log WHERE rx_id = 'RX-4092'").fetchall()
        conn.close()
        self.assertGreaterEqual(len(audit_rows), 1)

    def test_critical_judge_fixes(self):
        import io
        import struct
        import wave
        from rxvoice.gradium_bridge import _patch_wav_header, wav_duration_seconds
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import process_caller_request

        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        before_refills = next(
            rx["refills_remaining"] for rx in store.get_patient("P-101").prescriptions if rx["rx_id"] == "RX-4092"
        )

        # 1. Negation / cancel must NOT refill
        _, cancel_dec = process_caller_request("Don't refill my apixaban", "P-101", store)
        self.assertEqual(cancel_dec.action, "cancelled")

        # 2. Ambiguous / unknown intent must NOT auto-refill
        _, clarify_dec = process_caller_request("I am calling about my apixaban", "P-101", store)
        self.assertEqual(clarify_dec.action, "clarify_intent")

        after_refills = next(
            rx["refills_remaining"] for rx in store.get_patient("P-101").prescriptions if rx["rx_id"] == "RX-4092"
        )
        self.assertEqual(after_refills, before_refills)

        # 3. Real multi-turn LASA: Turn 1 preserves intent="refill", Turn 2 consumes prior_intent
        r1, d1 = process_caller_request("Can you refill my prednisolone 10 mg?", "P-103", store)
        self.assertEqual(r1.intent, "refill")
        self.assertEqual(d1.action, "lasa_disambiguate")
        _, d2 = process_caller_request("Sorry, I meant prednisone 10 mg.", "P-103", store, prior_intent=r1.intent)
        self.assertEqual(d2.action, "refill_confirmed")
        store.flush_audit_logs()

        # 4. Streaming WAV header patching (0xFFFFFFFF placeholder -> exact duration)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00\x00" * 24000)  # 1.0s
        broken = bytearray(buf.getvalue())
        broken[4:8] = struct.pack("<I", 0xFFFFFFFF)
        data_pos = bytes(broken).find(b"data", 12)
        broken[data_pos + 4 : data_pos + 8] = struct.pack("<I", 0xFFFFFFFF)
        patched = _patch_wav_header(bytes(broken))
        self.assertAlmostEqual(wav_duration_seconds(patched), 1.0, places=2)

        stream_smoke = Path(__file__).resolve().parent.parent / "outputs" / "cache" / "stream_smoke" / "stream_test.wav"
        if stream_smoke.exists():
            dur = wav_duration_seconds(_patch_wav_header(stream_smoke.read_bytes()))
            self.assertGreater(dur, 5.0)
            self.assertLess(dur, 15.0)

    def test_negex_clause_scoped_intent_and_repair(self):
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import detect_intent, process_caller_request

        # 1. Epistemic pseudo-negation ("don't know") must not cancel
        self.assertEqual(detect_intent("I don't know my Rx number, please refill my apixaban"), "refill")
        # 2. Clinical pseudo-negation ("don't stop") must not cancel
        self.assertEqual(detect_intent("My doctor said don't stop my prednisone, can I refill it?"), "refill")
        # 3. Action-scoped polarity ("don't refill ... check status") -> status
        self.assertEqual(detect_intent("Actually don't refill my apixaban today, just check its status"), "status")
        # 4. Interrogative negation ("Should I not take...") -> interaction_query
        self.assertEqual(detect_intent("Should I not take ibuprofen with apixaban?"), "interaction_query")
        # 5. Double negation ("Wait, don't cancel my refill!") -> unknown (safe clarify_intent)
        self.assertEqual(detect_intent("Wait, don't cancel my refill!"), "unknown")
        # 6. Domain pseudo-negation ("no refills left ... check") -> status
        self.assertEqual(detect_intent("I have no refills left on metformin, can you check?"), "status")

        # 7. Contrastive drug negation ("Don't refill hydralazine, refill hydroxyzine")
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, dec1 = process_caller_request("Don't refill hydralazine, refill hydroxyzine 25 milligrams.", "P-102", store)
        self.assertEqual(dec1.action, "refill_confirmed")
        self.assertEqual(dec1.drug_name, "hydroxyzine")
        store.flush_audit_logs()

        # 8. Punctuation-tolerant Shriberg self-repair ("Wait, no. Sorry. Hydroxyzine")
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, dec2 = process_caller_request(
            "Hello, I need a refill on hydralazine? Wait, no. Sorry. Hydroxyzine 25 milligrams.",
            "P-102",
            store,
        )
        self.assertEqual(dec2.action, "refill_confirmed")
        self.assertEqual(dec2.drug_name, "hydroxyzine")
        store.flush_audit_logs()

    def test_disfluency_cleaning_upgrades(self):
        from rxvoice.safety_gate import clean_disfluencies

        # 1. Polite "sorry" idioms must NOT wipe out the real medication
        polite = clean_disfluencies("Can you refill my apixaban, sorry to bother you.")
        self.assertIn("apixaban", polite.lower())
        self.assertIn("refill", polite.lower())

        # 2. Partial-word cutoffs stripped; hyphenated drug names & Rx IDs preserved
        frag = clean_disfluencies("Refill my hydro- hydroxyzine and amoxicillin-clavulanate RX-4092.")
        self.assertNotIn("hydro-", frag.lower())
        self.assertIn("hydroxyzine", frag.lower())
        self.assertIn("amoxicillin-clavulanate", frag.lower())
        self.assertIn("RX-4092", frag)

        # 3. Rough-copy 1-3 word repetitions collapsed; digits preserved
        rep = clean_disfluencies("I need I need to to refill my apixaban, my apixaban 5 5 5.")
        self.assertEqual(rep.lower().count("i need"), 1)
        self.assertEqual(rep.lower().count("apixaban"), 1)
        self.assertIn("5 5 5", rep)

        # 4. Expanded edit markers & post-question "? no,"
        self.assertIn("hydroxyzine", clean_disfluencies("Refill hydralazine? no, hydroxyzine 25 mg.").lower())
        self.assertNotIn("hydralazine", clean_disfluencies("Refill hydralazine? no, hydroxyzine 25 mg.").lower())
        self.assertIn("atorvastatin", clean_disfluencies("Refill apixaban, scratch that, check atorvastatin.").lower())
        self.assertNotIn("apixaban", clean_disfluencies("Refill apixaban, scratch that, check atorvastatin.").lower())
        self.assertIn("prednisone", clean_disfluencies("Refill prednisolone, my bad, prednisone.").lower())
        self.assertNotIn("prednisolone", clean_disfluencies("Refill prednisolone, my bad, prednisone.").lower())

    def test_rxclass_epc_allergy_layman_and_fda_warning(self):
        from rxvoice.kg_builder import _clean_fda_warning
        from rxvoice.memory_store import PharmacyMemoryStore

        # 1. Sentence-bounded openFDA warning cleanup (never mid-word truncation)
        raw_fda = (
            "BOXED WARNING: Premature discontinuation of any oral anticoagulant increases the risk of thrombotic events. "
            "Spinal or epidural hematoma may occur in patients treated with apixaban."
        )
        cleaned = _clean_fda_warning(raw_fda)
        self.assertTrue(cleaned.endswith("."))
        self.assertLessEqual(len(cleaned.split()), 25)
        self.assertNotIn("BOXED WARNING", cleaned)

        # 2. Sulfa antibiotic allergy must NOT false-positive on sulfonylureas or sulfate salts
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        kg = store.kg
        self.assertIsNone(kg.check_allergy_conflict("Sulfa", "glipizide"))
        self.assertIsNone(kg.check_allergy_conflict("Sulfa", "glyburide"))
        self.assertIsNone(kg.check_allergy_conflict("Sulfa", "morphine sulfate"))
        self.assertIsNone(kg.check_allergy_conflict("Sulfa", "albuterol sulfate"))
        sulfa_hit = kg.check_allergy_conflict("Sulfa", "sulfamethoxazole")
        self.assertIsNotNone(sulfa_hit)
        self.assertEqual(sulfa_hit.matched_group, "sulfonamide_antibacterial")

        # 3. AllergyGroup matching works across penicillin-class drugs & combos
        amp_hit = kg.check_allergy_conflict("Penicillin", "ampicillin")
        self.assertIsNotNone(amp_hit)
        self.assertEqual(amp_hit.matched_group, "beta_lactam_penicillin")

        # 4. Layman lookup resolves patient cholesterol statin via PharmacyKG
        store.patients["P-103"].prescriptions.append(
            {"rx_id": "RX-9999", "patient_id": "P-103", "drug_name": "rosuvastatin", "strength": "10 mg"}
        )
        self.assertEqual(
            kg.resolve_layman_drugs(
                "Refill my cholesterol pill",
                [rx["drug_name"] for rx in store.get_patient("P-103").prescriptions],
            ),
            "rosuvastatin",
        )

    def test_poca_lasa_brand_and_asr_artifacts(self):
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import poca_similarity, process_caller_request, resolve_drugs

        # 1. Positive LASA controls (calibrated FDA POCA >= 0.65)
        self.assertGreaterEqual(poca_similarity("hydralazine", "hydroxyzine"), 0.70)
        self.assertGreaterEqual(poca_similarity("prednisone", "prednisolone"), 0.70)
        self.assertGreaterEqual(poca_similarity("dopamine", "dobutamine"), 0.65)

        # 2. Negative controls (USAN stem guard & unrelated drugs)
        self.assertLess(poca_similarity("atorvastatin", "rosuvastatin"), 0.70)
        self.assertLess(poca_similarity("apixaban", "ibuprofen"), 0.50)

        # 3. Stuck dosage units & 4-gram ASR splits
        known = ["apixaban", "atorvastatin", "ibuprofen"]
        self.assertEqual(resolve_drugs("Refill apixaban5mg please", known)[0], "apixaban")
        self.assertEqual(resolve_drugs("Refill a pix a ban please", known)[0], "apixaban")

        # 4. Brand-to-generic resolution ("Eliquis" -> "apixaban" on P-101)
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, brand_dec = process_caller_request("Please refill my Eliquis 5mg.", "P-101", store)
        self.assertEqual(brand_dec.action, "refill_confirmed")
        self.assertEqual(brand_dec.drug_name, "apixaban")
        store.flush_audit_logs()

        # 5. Dynamic Gate 3f POCA LASA tripwire ONLY for out-of-formulary drugs (dopamine vs dobutamine)
        import sqlite3
        self.assertIsNone(store.kg.canonicalize("dopamine"))
        conn = sqlite3.connect(store.db_path)
        conn.execute(
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-8888', 'P-103', 'dobutamine', '250 mg', 'IV', 1, 'active', date('now', '-28 days'), 30, 1)"
        )
        conn.commit()
        conn.close()
        with patch.object(store.kg, "all_known_drugs", return_value=store.kg.all_known_drugs() + ["dopamine"]):
            _, dyn_lasa = process_caller_request("Please refill my dopamine.", "P-103", store)
        self.assertEqual(dyn_lasa.action, "lasa_disambiguate")

    def test_openfda_medlineplus_cleaning_and_interactions(self):
        from unittest.mock import patch
        from rxvoice.kg_builder import _clean_fda_warning, _enrich_drug_live
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import process_caller_request

        # 1. Strip HTML, SPL cross-refs, regulatory boilerplate, TABLE/Store/Keep lines, and protect abbreviations
        raw_spl = (
            "<paragraph>17 INFORMATION FOR PATIENTS: Advise the patient to read the FDA-approved "
            "patient labeling (Medication Guide). TABLE 1 Dosing summary. Store at 25 C. "
            "Keep out of reach of children. Avoid taking e.g. ibuprofen 400 mg. or naproxen "
            "without talking to Dr. Smith (see Warnings and Precautions (5.1)) .</paragraph>"
        )
        cleaned = _clean_fda_warning(raw_spl)
        self.assertNotIn("Advise the patient", cleaned)
        self.assertNotIn("TABLE 1", cleaned)
        self.assertNotIn("Store at", cleaned)
        self.assertNotIn("Keep out of reach", cleaned)
        self.assertNotIn("(see Warnings", cleaned)
        self.assertNotIn("<paragraph>", cleaned)
        self.assertNotIn(" .", cleaned)
        self.assertIn("e.g. ibuprofen 400 mg. or naproxen", cleaned)
        self.assertTrue(cleaned.endswith("."))

        # 2. Never slice mid-clause; use semicolon clause or return "" when no clean sentence fits
        long_semicolon = (
            "Monitor renal function closely before starting therapy; avoid potassium supplements "
            "and salt substitutes while taking this medication."
        )
        self.assertEqual(_clean_fda_warning(long_semicolon, max_words=10), "Monitor renal function closely before starting therapy.")
        unbreakable_long = " ".join(["word"] * 50) + "."
        self.assertEqual(_clean_fda_warning(unbreakable_long, max_words=20), "")

        # 3. Mocked live metadata enrichment: combo-first query, OTC brand stopword filter, MedlinePlus summary
        seen_urls = []

        def fake_fetch(url, timeout=6):
            seen_urls.append(url)
            if "rxcui.json" in url:
                return {"idGroup": {"rxnormId": ["11289"]}}
            if "connect.medlineplus.gov" in url:
                return {
                    "feed": {
                        "entry": [
                            {"summary": {"value": "Warfarin is used to prevent blood clots from forming."}}
                        ]
                    }
                }
            if "api.fda.gov" in url:
                return {
                    "results": [
                        {
                            "openfda": {
                                "brand_name": ["Pain Relief Extra Strength", "Coumadin"],
                            },
                            "spl_medguide": ["Advise the patient to read the Medication Guide. Avoid aspirin."],
                        }
                    ]
                }
            return {}

        meta = {"rxcui": "", "warning": ""}
        brands = {}
        with patch("rxvoice.kg_builder._fetch_json", side_effect=fake_fetch):
            _enrich_drug_live("warfarin", meta, brands)

        self.assertEqual(meta["warning"], "Warfarin is used to prevent blood clots from forming.")
        self.assertIn("coumadin", brands)
        self.assertNotIn("pain relief extra strength", brands)
        fda_urls = [u for u in seen_urls if "api.fda.gov" in u]
        self.assertTrue(fda_urls and "HUMAN%20PRESCRIPTION%20DRUG" in fda_urls[0] and "sort=effective_time:desc" in fda_urls[0])

        # 4. Interaction-aware dosage_info response via PharmacyKG DDI edge
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, dos_dec = process_caller_request("How should I take my apixaban and can I take ibuprofen with it?", "P-101", store)
        self.assertEqual(dos_dec.action, "dosage_info")
        self.assertIn("ibuprofen", dos_dec.response_text.lower())
        self.assertIn("bleeding risk", dos_dec.response_text.lower())

    def test_audit_regression_fixes(self):
        import io
        import wave
        from unittest.mock import patch
        from rxvoice.gradium_bridge import GradiumBridge, check_critical_tokens
        from rxvoice.kg_builder import _clean_fda_warning
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import (
            clean_disfluencies,
            detect_intent,
            extract_rx_id,
            process_caller_request,
            resolve_drugs,
        )

        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()

        # 1. "Never mind" -> cancel, and multi-turn prior_intent="refill" + "Never mind, apixaban" -> cancelled
        self.assertEqual(detect_intent("Never mind"), "cancel")
        before_refills = next(
            rx["refills_remaining"] for rx in store.get_patient("P-101").prescriptions if rx["rx_id"] == "RX-4092"
        )
        _, nm_dec = process_caller_request("Never mind, apixaban", "P-101", store, prior_intent="refill")
        self.assertEqual(nm_dec.action, "cancelled")
        after_refills = next(
            rx["refills_remaining"] for rx in store.get_patient("P-101").prescriptions if rx["rx_id"] == "RX-4092"
        )
        self.assertEqual(after_refills, before_refills)

        # 2. Spoken Rx ID with repeated digits preserved by clean_disfluencies()
        cleaned_rx = clean_disfluencies("Refill R X dash four four zero nine")
        self.assertEqual(extract_rx_id(cleaned_rx), "RX-4409")

        # 3. Mid-sentence "actually" retains drug; contrastive "rather" doesn't copy negated prefix
        self.assertIn("apixaban", clean_disfluencies("Is apixaban actually safe to take with ibuprofen?").lower())
        _, rath_dec = process_caller_request(
            "I don't want to refill hydralazine, rather hydroxyzine 25 mg.", "P-102", store
        )
        self.assertEqual(rath_dec.action, "refill_confirmed")
        self.assertEqual(rath_dec.drug_name, "hydroxyzine")
        store.flush_audit_logs()

        # 4. Status vs dosage_info / refill precedence
        self.assertEqual(detect_intent("When should I take my levothyroxine?"), "dosage_info")
        self.assertEqual(
            detect_intent("My doctor told me to check my blood pressure, can I refill hydralazine?"),
            "refill",
        )

        # 5. Brand-aware _filter_negated_drugs, dosage_info negation, and naproxen DDI via PharmacyKG
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, brand_neg = process_caller_request("Don't refill Lipitor, refill Eliquis", "P-101", store)
        self.assertEqual(brand_neg.action, "refill_confirmed")
        self.assertEqual(brand_neg.drug_name, "apixaban")
        store.flush_audit_logs()

        _, neg_dos = process_caller_request("Can I take apixaban, or should I not take ibuprofen?", "P-101", store)
        self.assertEqual(neg_dos.action, "dosage_info")
        self.assertIn("bleeding risk", neg_dos.response_text.lower())

        _, nap_dos = process_caller_request("Can I take apixaban with naproxen?", "P-101", store)
        self.assertEqual(nap_dos.action, "dosage_info")
        self.assertIn("naproxen", nap_dos.response_text.lower())

        # 6. celecoxib & citalopram in PharmacyKG + phonetic lexicon; no brand/generic self-collision + LASA check
        lex = store.kg.get_phonetic_lexicon()
        self.assertIn("celecoxib", store.kg.drugs)
        self.assertIn("citalopram", store.kg.drugs)
        self.assertIn("celecoxib", lex)
        self.assertIn("citalopram", lex)
        known = store.kg.all_known_drugs()
        _, cel_drugs = resolve_drugs("Please refill my Celebrex", known, brand_to_generic=store.kg.brand_to_drug)
        self.assertEqual(cel_drugs, ["celecoxib"])
        import sqlite3
        conn = sqlite3.connect(store.db_path)
        conn.execute(
            "INSERT INTO prescriptions (rx_id, patient_id, drug_name, strength, sig, refills_remaining, status, last_filled, days_supply, sig_reviewed) "
            "VALUES ('RX-7777', 'P-103', 'citalopram', '20 mg', 'PO QD', 1, 'active', date('now', '-28 days'), 30, 1)"
        )
        conn.commit()
        conn.close()
        _, cel_lasa = process_caller_request("Please refill my Celebrex", "P-103", store)
        self.assertEqual(cel_lasa.action, "lasa_disambiguate")

        # 7. _clean_fda_warning() preserves leading dose prose & strips multi-paren cross-refs
        self.assertEqual(
            _clean_fda_warning("5 mg of apixaban is taken twice daily for stroke prevention."),
            "5 mg of apixaban is taken twice daily for stroke prevention.",
        )
        self.assertEqual(
            _clean_fda_warning("Avoid taking NSAIDs (see Dosage (2.1) and Warnings (5.1)) without consulting your doctor."),
            "Avoid taking NSAIDs without consulting your doctor.",
        )

        # 8. check_critical_tokens() comma-paced digits, spoken digits, decimal, date safety, multi-word, hyphenated drug
        self.assertTrue(check_critical_tokens("Confirmed for R X, 4, 0, 9, 2.", ["RX-4092"])[0])
        self.assertTrue(check_critical_tokens("Confirmed for R X four, zero, nine, two.", ["RX-4092"])[0])
        self.assertTrue(check_critical_tokens("Take zero point one two five milligrams.", ["0.125 mg"])[0])
        self.assertFalse(check_critical_tokens("December 12, 2026", ["122026"])[0])
        self.assertFalse(check_critical_tokens("I do not know.", ["no known drug allergies"])[0])
        self.assertTrue(check_critical_tokens("Amoxicillin clavulanate 875 mg.", ["amoxicillin-clavulanate"])[0])

        # 9. speak_and_verify(): targeted phonetic retry, numeric-only pacing retry, and no-downgrade guard
        import math
        import struct
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            samples = [int(6000 * math.sin(2.0 * math.pi * 440.0 * i / 24000.0)) for i in range(12000)]
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        dummy_wav = buf.getvalue()

        bridge = GradiumBridge(api_key="test-key")
        tts_calls = []
        stt_calls = []

        def fake_tts(text, voice_id=None, padding_bonus=0.0):
            tts_calls.append((text, padding_bonus))
            return dummy_wav + bytes([len(tts_calls)]), 10.0

        # (a) Targeted phonetic retry: only missed drug (apixaban) is respelled, ibuprofen stays natural
        stt_seq_a = iter(["ibuprofen only", "take uh pik suh ban with ibuprofen"])
        with patch.object(bridge, "tts_wav", side_effect=fake_tts), patch.object(
            bridge, "stt_wav", side_effect=lambda wav, **kw: (stt_calls.append(kw.get("keywords")) or next(stt_seq_a), 5.0)
        ):
            res_a = bridge.speak_and_verify("Take apixaban with ibuprofen.", critical_tokens=["apixaban", "ibuprofen"])
        self.assertTrue(res_a.layer4_passed)
        self.assertTrue(res_a.retried_with_phonetics)
        self.assertIn("uh-pik-suh-ban", res_a.spoken_text)
        self.assertIn("ibuprofen", res_a.spoken_text)
        self.assertNotIn("eye-byoo-pro-fen", res_a.spoken_text)
        self.assertIsNone(stt_calls[0])

        # (b) Numeric-only miss: retries with padding_bonus=0.8 and NO phonetic respelling
        tts_calls.clear()
        stt_seq_b = iter(["apixaban", "apixaban R X, 4, 0, 9, 2"])
        with patch.object(bridge, "tts_wav", side_effect=fake_tts), patch.object(
            bridge, "stt_wav", side_effect=lambda wav, **kw: (next(stt_seq_b), 5.0)
        ):
            res_b = bridge.speak_and_verify("apixaban RX-4092", critical_tokens=["apixaban", "RX-4092"])
        self.assertTrue(res_b.layer4_passed)
        self.assertFalse(res_b.retried_with_phonetics)
        self.assertEqual(tts_calls[1][1], 0.8)
        self.assertNotIn("uh-pik-suh-ban", res_b.spoken_text)

        # (c) No-downgrade guard: Pass 2 misses MORE tokens (2 vs 1), so Pass 1 audio is kept
        tts_calls.clear()
        stt_seq_c = iter(["ibuprofen only", "neither word"])
        with patch.object(bridge, "tts_wav", side_effect=fake_tts), patch.object(
            bridge, "stt_wav", side_effect=lambda wav, **kw: (next(stt_seq_c), 5.0)
        ):
            res_c = bridge.speak_and_verify("Take apixaban with ibuprofen.", critical_tokens=["apixaban", "ibuprofen"])
        self.assertFalse(res_c.layer4_passed)
        self.assertFalse(res_c.retried_with_phonetics)
        self.assertEqual(res_c.wav_bytes, dummy_wav + b"\x01")
        self.assertEqual(res_c.roundtrip_transcript, "ibuprofen only")

    def test_pharmacy_kg_counts_and_artifact_size(self):
        from rxvoice.knowledge_graph import DEFAULT_KG_PATH, PharmacyKG

        self.assertTrue(DEFAULT_KG_PATH.exists())
        self.assertLess(DEFAULT_KG_PATH.stat().st_size, 100_000, "pharmacy_kg.json must be < 100 KB")

        kg = PharmacyKG.load(DEFAULT_KG_PATH)
        self.assertGreaterEqual(len(kg.drugs), 70)
        self.assertGreaterEqual(len(kg.brands), 100)
        self.assertGreaterEqual(len(kg.pharm_classes), 30)
        self.assertGreaterEqual(len(kg.allergy_groups), 18)
        self.assertGreaterEqual(kg.raw_ddi_count, 50)
        self.assertGreaterEqual(kg.raw_lasa_count, 50)
        self.assertEqual(kg.get_drug_meta("oxycodone").get("dea_schedule"), "C-II")
        self.assertEqual(kg.get_drug_meta("morphine sulfate").get("dea_schedule"), "C-II")
        self.assertEqual(kg.get_drug_meta("alprazolam").get("dea_schedule"), "C-IV")
        self.assertEqual(kg.get_drug_meta("pregabalin").get("dea_schedule"), "C-V")
        self.assertEqual(kg.get_drug_meta("apixaban").get("dea_schedule"), "UNSCHEDULED")

    def test_pharmacy_kg_allergy_cross_reactivity_and_sulfa_safety(self):
        from rxvoice.knowledge_graph import PharmacyKG

        kg = PharmacyKG.load()

        # Penicillin / Amoxicillin cross-reactivity (including combination drug ingredient decomposition)
        c1 = kg.check_allergy_conflict("Amoxicillin", "ampicillin")
        self.assertIsNotNone(c1)
        self.assertEqual(c1.matched_group, "beta_lactam_penicillin")

        c2 = kg.check_allergy_conflict("Amoxicillin", "amoxicillin-clavulanate")
        self.assertIsNotNone(c2)
        self.assertEqual(c2.via_ingredient, "amoxicillin")

        c3 = kg.check_allergy_conflict("Penicillin", "amoxicillin-clavulanate")
        self.assertIsNotNone(c3)
        self.assertEqual(c3.matched_group, "beta_lactam_penicillin")
        self.assertEqual(c3.via_ingredient, "amoxicillin")

        # NSAID cross-reactivity
        c4 = kg.check_allergy_conflict("Ibuprofen", "celecoxib")
        self.assertIsNotNone(c4)
        self.assertEqual(c4.matched_group, "nsaid")

        # Sulfa antibacterial blocks sulfamethoxazole & Bactrim, NEVER sulfates or non-antibiotic sulfonamides
        self.assertIsNotNone(kg.check_allergy_conflict("Sulfa", "sulfamethoxazole"))
        self.assertIsNotNone(kg.check_allergy_conflict("Sulfa", "sulfamethoxazole-trimethoprim"))
        for safe_drug in (
            "morphine sulfate",
            "albuterol sulfate",
            "glipizide",
            "glyburide",
            "celecoxib",
            "furosemide",
            "hydrochlorothiazide",
        ):
            self.assertIsNone(
                kg.check_allergy_conflict("Sulfa", safe_drug),
                f"Sulfa allergy must NOT false-positive on {safe_drug}",
            )

    def test_pharmacy_kg_ddi_accuracy_and_fail_closed(self):
        from rxvoice.knowledge_graph import PharmacyKG
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import process_caller_request

        kg = PharmacyKG.load()

        # Verified DDI edges
        e1 = kg.check_interaction("apixaban", "ibuprofen")
        self.assertIsNotNone(e1)
        self.assertEqual(e1.severity, "major")

        e2 = kg.check_interaction("prednisone", "ibuprofen")
        self.assertIsNotNone(e2)
        self.assertEqual(e2.severity, "major")
        self.assertIn("ulcer", e2.guidance.lower())

        # Fail-closed invariant: apixaban + acetaminophen has NO DDI edge
        self.assertIsNone(kg.check_interaction("apixaban", "acetaminophen"))
        self.assertIsNone(kg.check_interaction("Eliquis", "Tylenol"))

        # End-to-end dosage_info fail-closed check (never recites unrelated NSAID warning)
        build_all(fetch_live=False, reset_db=True)
        store = PharmacyMemoryStore()
        store.preload()
        _, dec = process_caller_request("Can I take Tylenol with my apixaban?", "P-101", store)
        self.assertEqual(dec.action, "dosage_info")
        self.assertIn("do not have verified interaction data", dec.response_text.lower())
        self.assertIn("pharmacist", dec.response_text.lower())
        self.assertNotIn("nsaid", dec.response_text.lower())

    def test_pharmacy_kg_layman_context_guard_and_resolve_term(self):
        from rxvoice.knowledge_graph import PharmacyKG

        kg = PharmacyKG.load()
        p102_drugs = ["hydroxyzine", "amoxicillin-clavulanate"]

        # Layman context guard: declaring an allergy must NOT resolve hydroxyzine
        self.assertIsNone(
            kg.resolve_layman_drugs("Refill my prescription, I have a penicillin allergy", p102_drugs)
        )
        self.assertIsNone(
            kg.resolve_layman_drugs("I am allergic to penicillin", p102_drugs)
        )
        # Asking for allergy medication DOES resolve hydroxyzine
        self.assertEqual(
            kg.resolve_layman_drugs("Refill my allergy medicine", p102_drugs),
            "hydroxyzine",
        )
        self.assertEqual(
            kg.resolve_layman_drugs("I need a refill for my allergies", p102_drugs),
            "hydroxyzine",
        )

        # resolve_term: exact, whitespace-collapsed, typo resolution, and LASA fuzzy-veto
        self.assertEqual(kg.resolve_term("Eliquis"), ("resolved", ["apixaban"]))
        self.assertEqual(kg.resolve_term("a pix a ban"), ("resolved", ["apixaban"]))
        status_lasa, cands_lasa = kg.resolve_term("prednison")
        self.assertEqual(status_lasa, "ambiguous_lasa")
        self.assertIn("prednisone", cands_lasa)

    def test_pharmacy_kg_ddi_adapters_and_latency_sla(self):
        import tempfile
        import time
        from rxvoice.kg_builder import CompendiumDDIAdapter, DDInterAdapter
        from rxvoice.knowledge_graph import PharmacyKG

        kg = PharmacyKG.load()

        # CompendiumDDIAdapter raises explicit NotImplementedError
        with self.assertRaises(NotImplementedError):
            CompendiumDDIAdapter().load_edges(set(kg.drugs.keys()), set(kg.pharm_classes.keys()))

        # DDInterAdapter parses Major/Moderate rows and skips Minor / unknown / apixaban+acetaminophen
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "ddinter_downloads_code_A.csv"
            csv_path.write_text(
                "DDInterID_A,Drug_A,DDInterID_B,Drug_B,Level\n"
                "1,metformin,2,ciprofloxacin,Moderate\n"
                "3,apixaban,4,acetaminophen,Minor\n"
                "5,apixaban,6,acetaminophen,Major\n",
                encoding="utf-8",
            )
            edges = DDInterAdapter(Path(tmp), kg.brand_to_drug).load_edges(
                set(kg.drugs.keys()), set(kg.pharm_classes.keys())
            )
            self.assertEqual(len(edges), 1)
            self.assertEqual((edges[0]["a"], edges[0]["b"]), ("ciprofloxacin", "metformin"))
            self.assertEqual(edges[0]["source"], "DDInter")

        # Latency SLA: 1,000 combined KG queries must average < 1.0 ms per query
        t0 = time.perf_counter()
        for _ in range(1000):
            kg.canonicalize("Eliquis")
            kg.check_allergy_conflict("Penicillin", "amoxicillin-clavulanate")
            kg.check_interaction("apixaban", "ibuprofen")
            kg.get_lasa_neighbors("hydralazine")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / 1000.0
        self.assertLess(avg_ms, 1.0, f"Average combined KG query latency {avg_ms:.4f} ms exceeded 1.0 ms SLA")


if __name__ == "__main__":
    unittest.main(verbosity=2)
