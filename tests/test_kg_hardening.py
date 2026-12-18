"""
tests/test_kg_hardening.py
Offline deterministic unit tests for Knowledge Graph, ProductSpec, C8/C10/C11/C12/H9/M3/M9/L4, and tzdata.
"""

import copy
import json
import sys
import tempfile
import unittest
import zoneinfo
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.build_data import build_kg_artifact, init_sqlite_db
from rxvoice.kg_builder import (
    DDInterAdapter,
    _enrich_drug_live,
    build_kg,
    build_poca_lasa_edges,
)
from rxvoice.knowledge_graph import (
    DEFAULT_KG_PATH,
    VALID_DEA_SCHEDULES,
    PharmacyKG,
    _phonetic_key,
    poca_similarity,
    validate_kg_schema,
)


class TestClinicalKGHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._kg_path = Path(cls._tmp_dir.name) / "pharmacy_kg.json"
        build_kg(cls._kg_path, fetch_live=False)
        cls.kg = PharmacyKG.load(cls._kg_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_tzdata_zoneinfo_available(self) -> None:
        tz = zoneinfo.ZoneInfo("America/New_York")
        self.assertEqual(str(tz), "America/New_York")

    def test_c8_product_spec_and_progressive_salt_stripping(self) -> None:
        # Multi-word formulation brands canonicalize cleanly
        self.assertEqual(self.kg.canonicalize("Toprol XL"), "metoprolol")
        self.assertEqual(self.kg.canonicalize("Wellbutrin SR"), "bupropion")
        self.assertEqual(self.kg.canonicalize("Wellbutrin XL"), "bupropion")
        self.assertEqual(self.kg.canonicalize("Cardizem CD"), "diltiazem")
        self.assertEqual(self.kg.canonicalize("Cardizem LA"), "diltiazem")
        self.assertEqual(self.kg.canonicalize("Glucophage XR"), "metformin")

        # Progressive release -> salt stripping preserves KG salt-named drugs while stripping non-distinguishing salts
        self.assertEqual(self.kg.canonical_ingredient("morphine sulfate ER"), "morphine sulfate")
        self.assertEqual(self.kg.canonical_ingredient("oxycodone HCl"), "oxycodone")
        self.assertEqual(self.kg.canonical_ingredient("oxycodone ER"), "oxycodone")
        self.assertEqual(self.kg.canonical_ingredient("metoprolol succinate"), "metoprolol")
        self.assertEqual(self.kg.canonical_ingredient("metoprolol tartrate"), "metoprolol")
        self.assertIsNone(self.kg.canonical_ingredient("sulfate"))

        # ProductSpecIndex 4-case lattice
        toprol_spec = self.kg.parse_product_spec("Toprol XL")
        lopressor_spec = self.kg.parse_product_spec("Lopressor")
        bare_meto_spec = self.kg.parse_product_spec("metoprolol")
        succinate_spec = self.kg.parse_product_spec("metoprolol succinate")
        self.assertIsNotNone(toprol_spec)
        self.assertEqual(toprol_spec.salt, "succinate")
        self.assertEqual(toprol_spec.release_form, "ER")
        self.assertEqual(self.kg.compare_product_specs(toprol_spec, succinate_spec), "match")
        self.assertEqual(self.kg.compare_product_specs(toprol_spec, lopressor_spec), "conflict")
        self.assertEqual(self.kg.compare_product_specs(toprol_spec, bare_meto_spec), "ambiguous_salt")
        self.assertEqual(self.kg.compare_product_specs(bare_meto_spec, toprol_spec), "ambiguous_salt")

        # Contradictory brand + post-nominal modifier
        bad_combo = self.kg.parse_product_spec("Lopressor", post_window="ER")
        self.assertTrue(bad_combo.has_conflict)
        self.assertEqual(self.kg.compare_product_specs(bad_combo, lopressor_spec), "conflict")

        # Multi-release single-salt ingredient (bupropion)
        wb_xl = self.kg.parse_product_spec("Wellbutrin XL")
        wb_sr = self.kg.parse_product_spec("Wellbutrin SR")
        bare_bup = self.kg.parse_product_spec("bupropion")
        self.assertEqual(self.kg.compare_product_specs(wb_xl, wb_sr), "conflict")
        self.assertEqual(self.kg.compare_product_specs(wb_xl, bare_bup), "ambiguous_release")
        self.assertEqual(self.kg.compare_product_specs(bare_bup, wb_xl), "ambiguous_release")

        # Single-formulation drug remains compatible
        eliquis_spec = self.kg.parse_product_spec("Eliquis")
        apix_spec = self.kg.parse_product_spec("apixaban")
        self.assertEqual(self.kg.compare_product_specs(eliquis_spec, apix_spec), "match")

    def test_c10_closed_dea_schedule_and_fail_closed_lookup(self) -> None:
        for drug, meta in self.kg.drugs.items():
            self.assertIn(meta["dea_schedule"], VALID_DEA_SCHEDULES, f"Bad schedule on {drug}")
        self.assertEqual(self.kg.get_schedule_status("apixaban"), "UNSCHEDULED")
        self.assertEqual(self.kg.get_schedule_status("oxycodone"), "C-II")
        self.assertEqual(self.kg.get_schedule_status("oxycodone HCl"), "C-II")
        self.assertEqual(self.kg.get_schedule_status("morphine sulfate ER"), "C-II")
        self.assertEqual(self.kg.get_schedule_status("hydrocodone"), "C-II")
        self.assertEqual(self.kg.get_schedule_status("codeine"), "UNKNOWN")
        self.assertEqual(self.kg.get_schedule_status("blorpril"), "UNKNOWN")
        self.assertEqual(self.kg.get_schedule_status(""), "UNKNOWN")

    def test_c11_conservation_of_semantics_allergy_parser(self) -> None:
        # Annotated entries still detect conflicts
        self.assertEqual(self.kg.evaluate_allergy_profile("apixaban (rash)", "apixaban").status, "conflict")
        self.assertEqual(self.kg.evaluate_allergy_profile("Eliquis - anaphylaxis", "apixaban").status, "conflict")
        self.assertEqual(
            self.kg.evaluate_allergy_profile("Penicillin (rash, hives)", "amoxicillin-clavulanate").status,
            "conflict",
        )
        self.assertEqual(
            self.kg.evaluate_allergy_profile("Penicillin (rash, hives)", "lisinopril").status,
            "clear",
        )

        # Unbalanced brackets fail closed on non-conflicting drugs, still catch conflicts
        self.assertEqual(
            self.kg.evaluate_allergy_profile("Penicillin (severe", "lisinopril").status,
            "unresolved_allergen",
        )
        self.assertEqual(
            self.kg.evaluate_allergy_profile("Penicillin (severe", "amoxicillin").status,
            "conflict",
        )

        # Slash & dash conservation
        self.assertEqual(self.kg.evaluate_allergy_profile("Penicillin / Apixaban", "apixaban").status, "conflict")
        self.assertEqual(
            self.kg.evaluate_allergy_profile("Penicillin / blorpril", "lisinopril").status,
            "unresolved_allergen",
        )
        self.assertEqual(
            self.kg.evaluate_allergy_profile("acetaminophen-hydrocodone - rash", "oxycodone").status,
            "conflict",
        )
        self.assertEqual(
            self.kg.evaluate_allergy_profile("Morphine", "acetaminophen-hydrocodone").status,
            "conflict",
        )

        # Contradictory & incomplete profiles
        self.assertEqual(self.kg.evaluate_allergy_profile("", "apixaban").status, "incomplete_profile")
        self.assertEqual(self.kg.evaluate_allergy_profile("unknown", "apixaban").status, "incomplete_profile")
        self.assertEqual(self.kg.evaluate_allergy_profile("NKDA; apixaban", "apixaban").status, "conflict")
        self.assertEqual(
            self.kg.evaluate_allergy_profile("NKDA; apixaban", "lisinopril").status,
            "contradictory_profile",
        )
        self.assertEqual(
            self.kg.evaluate_allergy_profile("no apixaban allergy", "lisinopril").status,
            "contradictory_profile",
        )

        # Salt counter-ion guard & symmetric combo expansion
        self.assertEqual(self.kg.evaluate_allergy_profile("sulfate", "morphine sulfate").status, "unresolved_allergen")
        self.assertEqual(self.kg.evaluate_allergy_profile("Sulfa", "morphine sulfate").status, "clear")
        self.assertEqual(self.kg.evaluate_allergy_profile("Bactrim", "trimethoprim").status, "conflict")
        self.assertEqual(self.kg.evaluate_allergy_profile("Sulfamethoxazole/Trimethoprim", "trimethoprim").status, "conflict")
        self.assertEqual(self.kg.evaluate_allergy_profile("Norco", "acetaminophen").status, "conflict")
        self.assertEqual(self.kg.evaluate_allergy_profile("peanuts", "apixaban").status, "clear")

        # Warning-only LASA term in allergy field must fail closed (unresolved_allergen)
        self.assertEqual(
            self.kg.evaluate_allergy_profile("hydromorphone", "oxycodone").status,
            "unresolved_allergen",
        )

    def test_c12_and_h9_ddi_screening_accuracy_and_adapters(self) -> None:
        # C12 new anticoagulant & rifampin edges
        self.assertIsNotNone(self.kg.check_interaction("apixaban", "rifampin"))
        self.assertIsNotNone(self.kg.check_interaction("warfarin", "rifampin"))
        self.assertIsNotNone(self.kg.check_interaction("apixaban", "warfarin"))

        # H9 mechanistically accurate CYP3A4 statin rules
        self.assertIsNone(self.kg.check_interaction("pravastatin", "clarithromycin"))
        self.assertIsNone(self.kg.check_interaction("rosuvastatin", "clarithromycin"))
        sim_clar = self.kg.check_interaction("simvastatin", "clarithromycin")
        self.assertIsNotNone(sim_clar)
        self.assertEqual(sim_clar.severity, "contraindicated")
        ator_clar = self.kg.check_interaction("atorvastatin", "clarithromycin")
        self.assertIsNotNone(ator_clar)
        self.assertEqual(ator_clar.severity, "major")

        # Order-independent screen_interactions with duplicate ingredient + unmapped drug
        res1 = self.kg.screen_interactions(["apixaban", "metformin", "ibuprofen", "blorpril"])
        res2 = self.kg.screen_interactions(["blorpril", "ibuprofen", "metformin", "apixaban"])
        self.assertEqual(res1, res2)
        self.assertEqual(len(res1.severe_edges), 1)
        self.assertEqual(res1.unmapped_drugs, ("blorpril",))

        dup_res = self.kg.screen_interactions(["acetaminophen", "acetaminophen-hydrocodone"])
        self.assertEqual(len(dup_res.duplicate_ingredients), 1)
        self.assertEqual(dup_res.duplicate_ingredients[0].ingredient, "acetaminophen")

        # H9 dynamic sources (DDInter absent when no ddinter_dir provided)
        self.assertNotIn("DDInter", self.kg.sources)
        self.assertIn("ONC-DDI", self.kg.sources)
        self.assertIn("FDA-CURATED", self.kg.sources)

        # H9 fail-loud DDInterAdapter + severity merge & conflict tracking
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "ddinter_downloads_code_bad.csv"
            bad_csv.write_text("col1,col2\nx,y\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                DDInterAdapter(Path(tmp), self.kg.brand_to_drug).load_edges(
                    set(self.kg.drugs.keys()), set(self.kg.pharm_classes.keys())
                )

            bad_csv.unlink()
            good_csv = Path(tmp) / "ddinter_downloads_code_A.csv"
            good_csv.write_text(
                "DDInterID_A,Drug_A,DDInterID_B,Drug_B,Level\n"
                "1,allopurinol,2,amoxicillin,Major\n",
                encoding="utf-8",
            )
            merged_path = Path(tmp) / "merged_kg.json"
            build_kg(merged_path, fetch_live=False, ddinter_dir=Path(tmp))
            merged_kg = PharmacyKG.load(merged_path)
            self.assertIn("DDInter", merged_kg.sources)
            edge = merged_kg.check_interaction("allopurinol", "amoxicillin")
            self.assertIsNotNone(edge)
            # Curated was moderate, DDInter was Major -> merged to major, curated guidance preserved, conflict flagged
            self.assertEqual(edge.severity, "major")
            self.assertTrue(edge.has_source_conflict)
            self.assertEqual(edge.evidence_sources, ("FDA-CURATED", "DDInter"))
            self.assertEqual(edge.source, "FDA-CURATED")

    def test_m3_m9_l4_immutability_validation_and_blocking(self) -> None:
        # M9: warning_only_lasa_terms excluded from all_known_drugs and canonicalize
        self.assertIn("paxil", self.kg.warning_only_lasa_terms)
        self.assertNotIn("paxil", self.kg.all_known_drugs())
        self.assertIsNone(self.kg.canonicalize("paxil"))

        # M3: formulary-only precomputed STT boosts ignore ctx PHI
        class FakeCtx:
            prescriptions = [{"drug_name": "blorpril"}]
            allergies = "zzzyyyxxx"

        boosts = self.kg.get_stt_boost_terms(FakeCtx(), max_variants=500)
        self.assertLessEqual(len(boosts), 500)
        self.assertNotIn("blorpril", boosts)
        self.assertNotIn("zzzyyyxxx", boosts)

        # M3: POCA blocking parity against naive O(N^2)
        names = sorted(self.kg.drugs.keys())
        blocked_pairs = {(e["a"], e["b"]) for e in build_poca_lasa_edges(names, threshold=0.65)}
        naive_pairs = {
            (a, b)
            for i, a in enumerate(names)
            for b in names[i + 1 :]
            if poca_similarity(a, b) >= 0.65
        }
        self.assertEqual(blocked_pairs, naive_pairs)

        # L4: Deep-frozen containers & coverage summary
        self.assertIsInstance(self.kg.drugs, MappingProxyType)
        with self.assertRaises(TypeError):
            self.kg.drugs["apixaban"]["warning"] = "hacked"  # type: ignore[index]
        with self.assertRaises(AttributeError):
            self.kg._all_known_drugs_cache.append("dopamine")  # type: ignore[attr-defined]
        cov = self.kg.describe_coverage()
        self.assertEqual(cov["version_sha256"], self.kg.version_sha256)
        self.assertGreater(cov["phonetic_status_counts"]["unreviewed"], 0)

        # M9: validate_kg_schema rejects bad dea_schedule, incomplete combo, and overlapping warning_only term
        raw = json.loads(self._kg_path.read_text(encoding="utf-8"))
        bad_sched = copy.deepcopy(raw)
        bad_sched["nodes"]["drugs"]["apixaban"]["dea_schedule"] = None
        with self.assertRaises(ValueError):
            validate_kg_schema(bad_sched)

        bad_combo = copy.deepcopy(raw)
        bad_combo["edges"]["contains_ingredient"] = [
            pair for pair in bad_combo["edges"]["contains_ingredient"] if pair[0] != "acetaminophen-hydrocodone"
        ]
        with self.assertRaises(ValueError):
            validate_kg_schema(bad_combo)

        bad_warn = copy.deepcopy(raw)
        bad_warn["nodes"]["warning_only_lasa_terms"].append("apixaban")
        with self.assertRaises(ValueError):
            validate_kg_schema(bad_warn)

        # M9: _enrich_drug_live ignores single-ingredient fallback brands on combination drugs
        def fake_fetch(url, timeout=6):
            if "rxcui.json" in url:
                return {"idGroup": {"rxnormId": ["214182"]}}
            if "api.fda.gov" in url:
                if "acetaminophen-hydrocodone" in url:
                    return {}
                return {
                    "results": [
                        {
                            "openfda": {"brand_name": ["TylenolOnly"]},
                            "warnings": ["Avoid exceeding maximum daily acetaminophen dose."],
                        }
                    ]
                }
            return {}

        combo_meta = {"rxcui": "214182", "warning": ""}
        combo_brands = {}
        with patch("rxvoice.kg_builder._fetch_json", side_effect=fake_fetch):
            _enrich_drug_live("acetaminophen-hydrocodone", combo_meta, combo_brands)
        self.assertNotIn("tylenolonly", combo_brands)

    def test_build_data_non_destructive_and_containment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "pharmacy.db"
            init_sqlite_db(db_path, allow_overwrite=False, allowed_root=tmp_dir)
            with self.assertRaises(FileExistsError):
                init_sqlite_db(db_path, allow_overwrite=False, allowed_root=tmp_dir)
            # Non-destructive KG rebuild
            kg_dict = build_kg_artifact(data_dir=tmp_dir, fetch_live=False)
            self.assertIn("nodes", kg_dict)
            self.assertTrue((tmp_dir / "pharmacy_kg.json").exists())
            with self.assertRaises(ValueError):
                init_sqlite_db(Path(tmp_dir).parent / "escape.db", allowed_root=tmp_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)
