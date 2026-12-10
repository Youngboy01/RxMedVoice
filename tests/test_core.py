"""
tests/test_core.py
Local unit tests for RxVoice deterministic pipeline (data, normalizer, memory, safety gate, eval).
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import build_all
from rxvoice.eval_harness import run_4layer_eval
from rxvoice.gradium_bridge import check_critical_tokens
from rxvoice.normalizer import ClinicalNormalizer


class TestRxVoiceCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_all(fetch_live=False)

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

        build_all(fetch_live=False)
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
            bridge = GradiumBridge(api_key="dummy", cache_dir=Path(tmp))
            fake_wav = b"RIFF0000WAVEfmt "
            boost_sig = "boost-123|2.0|apixaban,hydralazine"
            stt_key = hashlib.sha256(fake_wav + boost_sig.encode("utf-8")).hexdigest()[:16]
            (Path(tmp) / f"stt_{stt_key}.txt").write_text("refill apixaban", encoding="utf-8")

            text, stt_ms = bridge.stt_wav(
                fake_wav,
                keyword_boost_id="boost-123",
                keywords=["apixaban", "hydralazine"],
            )
            self.assertEqual(text, "refill apixaban")
            self.assertEqual(stt_ms, 0.0)

            tts_key = hashlib.sha256(b"stream|v1|0.0|Hello").hexdigest()[:16]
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
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertTrue(row["L3_state_ok"], f"Failed state check: {row}")
            self.assertTrue(row["L2_concise"], f"Too verbose: {row}")

    def test_judge_audit_fixes(self):
        import sqlite3
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import process_caller_request

        # 1. mEq and IU unit expansion in ClinicalNormalizer
        norm = ClinicalNormalizer()
        self.assertIn("20 milliequivalents", norm.normalize("Potassium chloride 20 mEq PO QD"))
        self.assertIn("1000 international units", norm.normalize("Vitamin D 1000 IU PO QD"))

        # 2. LASA drugs outside drugs_cache (metronidazole -> metformin twin on P-103)
        build_all(fetch_live=False)
        store = PharmacyMemoryStore()
        store.preload()
        _, lasa_dec = process_caller_request("Can I refill my metronidazole?", "P-103", store)
        self.assertEqual(lasa_dec.action, "lasa_disambiguate")

        # 3. Generalized direct & class allergy gate
        store.patients["P-101"].allergies = "Sulfa, Atorvastatin"
        _, allergy_dec = process_caller_request("Please refill my atorvastatin.", "P-101", store)
        self.assertEqual(allergy_dec.action, "blocked_allergy")
        self.assertIn("atorvastatin", allergy_dec.response_text.lower())

        # 4. Singular/plural refill grammar ("1 refill remaining") + background audit log
        store.patients["P-101"].allergies = "NKDA"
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

        build_all(fetch_live=False)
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
        # 4. Interrogative negation ("Should I not take...") -> dosage_info
        self.assertEqual(detect_intent("Should I not take ibuprofen with apixaban?"), "dosage_info")
        # 5. Double negation ("Wait, don't cancel my refill!") -> unknown (safe clarify_intent)
        self.assertEqual(detect_intent("Wait, don't cancel my refill!"), "unknown")
        # 6. Domain pseudo-negation ("no refills left ... check") -> status
        self.assertEqual(detect_intent("I have no refills left on metformin, can you check?"), "status")

        # 7. Contrastive drug negation ("Don't refill hydralazine, refill hydroxyzine")
        build_all(fetch_live=False)
        store = PharmacyMemoryStore()
        store.preload()
        _, dec1 = process_caller_request("Don't refill hydralazine, refill hydroxyzine 25 milligrams.", "P-102", store)
        self.assertEqual(dec1.action, "refill_confirmed")
        self.assertEqual(dec1.drug_name, "hydroxyzine")
        store.flush_audit_logs()

        # 8. Punctuation-tolerant Shriberg self-repair ("Wait, no. Sorry. Hydroxyzine")
        build_all(fetch_live=False)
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
        from rxvoice.build_data import _clean_fda_warning
        from rxvoice.memory_store import PharmacyMemoryStore
        from rxvoice.safety_gate import _find_conflicting_allergy, _resolve_layman_drug

        # 1. Sentence-bounded openFDA warning cleanup (never mid-word truncation)
        raw_fda = (
            "BOXED WARNING: Premature discontinuation of any oral anticoagulant increases the risk of thrombotic events. "
            "Spinal or epidural hematoma may occur in patients treated with apixaban."
        )
        cleaned = _clean_fda_warning(raw_fda)
        self.assertTrue(cleaned.endswith("."))
        self.assertLessEqual(len(cleaned.split()), 25)
        self.assertNotIn("BOXED WARNING", cleaned)

        # 2. Sulfa antibiotic allergy must NOT false-positive on sulfonylureas (glipizide/glyburide)
        self.assertIsNone(_find_conflicting_allergy("Sulfa", "glipizide", {"pharm_class_epc": ["Sulfonylurea [EPC]"]}))
        self.assertIsNone(_find_conflicting_allergy("Sulfa", "glyburide", {"pharm_class_epc": ["Sulfonylurea [EPC]"]}))
        self.assertEqual(
            _find_conflicting_allergy("Sulfa", "sulfamethoxazole", {"pharm_class_epc": ["Sulfonamide Antibacterial [EPC]"]}),
            "sulfa",
        )

        # 3. EPC-driven allergy matching works for novel drugs outside hardcoded lists
        self.assertEqual(
            _find_conflicting_allergy("Penicillin", "dicloxacillin", {"pharm_class_epc": ["Penicillin-class Antibacterial [EPC]"]}),
            "penicillin",
        )

        # 4. Consumer-to-EPC layman lookup works for novel drugs via pharm_class_epc
        build_all(fetch_live=False)
        store = PharmacyMemoryStore()
        store.preload()
        store.drugs_cache["rosuvastatin"] = {
            "name": "rosuvastatin",
            "rxcui": "301542",
            "warnings": "Take once daily.",
            "pharm_class_epc": ["HMG-CoA Reductase Inhibitor [EPC]"],
        }
        store.patients["P-103"].prescriptions.append(
            {"rx_id": "RX-9999", "patient_id": "P-103", "drug_name": "rosuvastatin", "strength": "10 mg"}
        )
        self.assertEqual(_resolve_layman_drug("Refill my cholesterol pill", store.get_patient("P-103"), store), "rosuvastatin")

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
        build_all(fetch_live=False)
        store = PharmacyMemoryStore()
        store.preload()
        _, brand_dec = process_caller_request("Please refill my Eliquis 5mg.", "P-101", store)
        self.assertEqual(brand_dec.action, "refill_confirmed")
        self.assertEqual(brand_dec.drug_name, "apixaban")
        store.flush_audit_logs()

        # 5. Dynamic Gate 2 POCA LASA tripwire for pair NOT in lasa_pairs.json (dopamine vs dobutamine)
        store.drugs_cache["dopamine"] = {"name": "dopamine", "rxcui": "3628", "warnings": "", "pharm_class_epc": [], "brand_names": []}
        store.drugs_cache["dobutamine"] = {"name": "dobutamine", "rxcui": "3616", "warnings": "", "pharm_class_epc": [], "brand_names": []}
        store.patients["P-103"].prescriptions.append(
            {"rx_id": "RX-8888", "patient_id": "P-103", "drug_name": "dobutamine", "strength": "250 mg", "sig": "IV", "refills_remaining": 1, "status": "active", "last_filled": "2026-11-01"}
        )
        _, dyn_lasa = process_caller_request("Please refill my dopamine.", "P-103", store)
        self.assertEqual(dyn_lasa.action, "lasa_disambiguate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
