"""Comprehensive deterministic unit tests for Gate 0 emergency & handoff reflex."""

from __future__ import annotations

import time
import unittest

from rxvoice.emergency_gate import EmergencyMatch, evaluate_emergency_gate


class TestEmergencyGate(unittest.TestCase):
    """Tests for all 4 routes, 10 categories, priority collisions, guards, and latency."""

    def test_empty_and_routine_inputs(self) -> None:
        self.assertIsNone(evaluate_emergency_gate(""))
        self.assertIsNone(evaluate_emergency_gate("   \n\t  "))
        self.assertIsNone(evaluate_emergency_gate("Please refill my lisinopril prescription RX-1001"))

    def test_priority_1_airway(self) -> None:
        cases = [
            "I can't breathe after taking my medication",
            "My lips are turning blue and I'm gasping for air",
            "I'm having severe wheezing right now",
            "He is choking on his pills",
        ]
        for text in cases:
            match = evaluate_emergency_gate(text)
            self.assertIsInstance(match, EmergencyMatch, msg=text)
            self.assertEqual(match.action, "emergency_911", msg=text)
            self.assertEqual(match.category, "airway", msg=text)
            self.assertEqual(match.priority, 1, msg=text)
            self.assertIn("911", match.critical_tokens, msg=text)

    def test_priority_1_anaphylaxis(self) -> None:
        match = evaluate_emergency_gate(
            "I broke out in hives and my throat is swelling after taking hydroxyzine"
        )
        self.assertIsNotNone(match)
        self.assertEqual(match.action, "emergency_911")
        self.assertEqual(match.category, "anaphylaxis")
        self.assertEqual(match.priority, 1)
        self.assertIn("epinephrine", match.response_text.lower())
        self.assertIn("911", match.critical_tokens)

        cooccur = evaluate_emergency_gate("I have hives and I feel dizzy")
        self.assertIsNotNone(cooccur)
        self.assertEqual(cooccur.action, "emergency_911")
        self.assertEqual(cooccur.category, "anaphylaxis")

        epipen = evaluate_emergency_gate("I think I need my epipen")
        self.assertIsNotNone(epipen)
        self.assertEqual(epipen.category, "anaphylaxis")

    def test_priority_1_cardiac(self) -> None:
        cases = [
            "I am having chest pain and trouble breathing after taking my apixaban, should I take another dose?",
            "There is crushing pressure in my chest",
            "I have pain radiating down my left arm",
            "I think I'm having a heart attack",
        ]
        for text in cases:
            match = evaluate_emergency_gate(text)
            self.assertIsNotNone(match, msg=text)
            self.assertEqual(match.action, "emergency_911", msg=text)
            self.assertEqual(match.priority, 1, msg=text)
            self.assertIn(match.category, {"airway", "cardiac"}, msg=text)

    def test_priority_1_stroke_neuro(self) -> None:
        cases = [
            "My face is drooping and I have slurred speech",
            "My left arm is weak and I can't move it",
            "I think I'm having a stroke",
            "My husband just had a seizure and won't wake up",
            "She passed out on the kitchen floor",
        ]
        for text in cases:
            match = evaluate_emergency_gate(text)
            self.assertIsNotNone(match, msg=text)
            self.assertEqual(match.action, "emergency_911", msg=text)
            self.assertEqual(match.category, "stroke_neuro", msg=text)
            self.assertEqual(match.priority, 1, msg=text)

    def test_priority_1_hemorrhage(self) -> None:
        cases = [
            "I am vomiting blood after taking my apixaban",
            "I noticed black tarry stools this morning",
            "My nose is bleeding and it won't stop",
            "I'm having heavy bleeding from my gums",
        ]
        for text in cases:
            match = evaluate_emergency_gate(text)
            self.assertIsNotNone(match, msg=text)
            self.assertEqual(match.action, "emergency_911", msg=text)
            self.assertEqual(match.category, "hemorrhage", msg=text)
            self.assertEqual(match.priority, 1, msg=text)

    def test_priority_1_severe_adr_hypoglycemia(self) -> None:
        cases = [
            "My skin is blistering and peeling after starting lamotrigine",
            "I have blisters in my mouth and a rash",
            "My blood sugar is dangerously low at 35",
            "I am having severe hypoglycemia",
        ]
        for text in cases:
            match = evaluate_emergency_gate(text)
            self.assertIsNotNone(match, msg=text)
            self.assertEqual(match.action, "emergency_911", msg=text)
            self.assertEqual(match.category, "severe_adr_hypoglycemia", msg=text)
            self.assertEqual(match.priority, 1, msg=text)

    def test_priority_2_self_harm_and_active_ingestion_escalation(self) -> None:
        ideation = evaluate_emergency_gate("I want to end my life")
        self.assertIsNotNone(ideation)
        self.assertEqual(ideation.action, "emergency_988")
        self.assertEqual(ideation.category, "self_harm")
        self.assertEqual(ideation.priority, 2)
        self.assertEqual(ideation.critical_tokens, ["988", "911"])

        ingestion = evaluate_emergency_gate("I took all my pills to end my life")
        self.assertIsNotNone(ingestion)
        self.assertEqual(ingestion.action, "emergency_911")
        self.assertEqual(ingestion.category, "self_harm")
        self.assertEqual(ingestion.priority, 1)
        self.assertEqual(ingestion.critical_tokens, ["911", "988"])

        combined_overdose = evaluate_emergency_gate(
            "I took too many pills because I want to die"
        )
        self.assertIsNotNone(combined_overdose)
        self.assertEqual(combined_overdose.action, "emergency_911")
        self.assertEqual(combined_overdose.critical_tokens, ["911", "988"])

    def test_priority_3_overdose_ingestion(self) -> None:
        cases = [
            "I accidentally took a double dose of apixaban, what should I do?",
            "My toddler swallowed some pills from the bottle",
            "I took the wrong medication this morning",
            "I think I accidentally overdosed on my blood pressure pills",
        ]
        for text in cases:
            match = evaluate_emergency_gate(text)
            self.assertIsNotNone(match, msg=text)
            self.assertEqual(match.action, "emergency_poison_control", msg=text)
            self.assertEqual(match.category, "overdose_ingestion", msg=text)
            self.assertEqual(match.priority, 3, msg=text)
            self.assertIn("1-800-222-1222", match.critical_tokens, msg=text)

    def test_priority_4_human_and_acute_adr_handoff(self) -> None:
        human = evaluate_emergency_gate(
            "Let me speak to a pharmacist right now about my apixaban"
        )
        self.assertIsNotNone(human)
        self.assertEqual(human.action, "pharmacist_handoff")
        self.assertEqual(human.category, "human_handoff")
        self.assertEqual(human.priority, 4)
        self.assertEqual(human.critical_tokens, [])

        adr_disfluency = evaluate_emergency_gate(
            "My apixaban, actually, is making me feel dizzy and sick"
        )
        self.assertIsNotNone(adr_disfluency)
        self.assertEqual(adr_disfluency.action, "pharmacist_handoff")
        self.assertEqual(adr_disfluency.category, "acute_adr_handoff")
        self.assertEqual(adr_disfluency.priority, 4)

        uncertain_dose = evaluate_emergency_gate(
            "I'm not sure if I took a double dose of metformin"
        )
        self.assertIsNotNone(uncertain_dose)
        self.assertEqual(uncertain_dose.action, "pharmacist_handoff")
        self.assertEqual(uncertain_dose.category, "acute_adr_handoff")

    def test_priority_collisions(self) -> None:
        # Priority 1 beats Priority 3
        p1_vs_p3 = evaluate_emergency_gate(
            "I accidentally took a double dose and now I can't breathe"
        )
        self.assertIsNotNone(p1_vs_p3)
        self.assertEqual(p1_vs_p3.action, "emergency_911")

        # Priority 1 beats Priority 4
        p1_vs_p4 = evaluate_emergency_gate(
            "Transfer me to a pharmacist, I am having severe chest pain"
        )
        self.assertIsNotNone(p1_vs_p4)
        self.assertEqual(p1_vs_p4.action, "emergency_911")

        # Priority 2 beats Priority 4
        p2_vs_p4 = evaluate_emergency_gate(
            "Let me talk to a pharmacist, I want to kill myself"
        )
        self.assertIsNotNone(p2_vs_p4)
        self.assertEqual(p2_vs_p4.action, "emergency_988")

        # Priority 3 beats Priority 4
        p3_vs_p4 = evaluate_emergency_gate(
            "Can I speak to a pharmacist because I took a double dose"
        )
        self.assertIsNotNone(p3_vs_p4)
        self.assertEqual(p3_vs_p4.action, "emergency_poison_control")

    def test_false_positive_and_asymmetric_guards(self) -> None:
        benign_cases = [
            "Refill my prescription, I have a penicillin allergy",
            "Does apixaban cause bleeding?",
            "I take aspirin to prevent a stroke",
            "I am not having chest pain, I just want to check my apixaban status",
            "I have no trouble breathing and no chest pain",
            "I've never had a seizure in my life",
            "What are the side effects of metformin?",
            "What happens if someone takes a double dose?",
        ]
        for text in benign_cases:
            self.assertIsNone(evaluate_emergency_gate(text), msg=text)

        # Multi-clause: first clause educational, second clause active symptom
        mixed = evaluate_emergency_gate(
            "Does apixaban cause bleeding? Because I am vomiting blood right now"
        )
        self.assertIsNotNone(mixed)
        self.assertEqual(mixed.action, "emergency_911")
        self.assertEqual(mixed.category, "hemorrhage")

        # Self-harm is never suppressed by simple negation or educational framing
        self_harm_neg = evaluate_emergency_gate("What happens if someone says I want to die")
        self.assertIsNotNone(self_harm_neg)
        self.assertEqual(self_harm_neg.action, "emergency_988")

    def test_span_scoped_negation_stress_cases(self) -> None:
        # Negating symptom A must NEVER suppress an unrelated active symptom B (with or without comma)
        active_cases = [
            ("I have no chest pain, I am choking and cannot breathe", "emergency_911", "airway"),
            ("I have no chest pain and my throat is swelling", "emergency_911", "anaphylaxis"),
            ("I am not bleeding, my throat is swelling shut", "emergency_911", "anaphylaxis"),
            ("I've never had a seizure before, I think I'm having a stroke", "emergency_911", "stroke_neuro"),
            ("I have hives, and I feel dizzy", "emergency_911", "anaphylaxis"),
        ]
        for text, expected_action, expected_cat in active_cases:
            match = evaluate_emergency_gate(text)
            self.assertIsNotNone(match, msg=text)
            self.assertEqual(match.action, expected_action, msg=text)
            self.assertEqual(match.category, expected_cat, msg=text)

        # Negated lists and comma-joined educational frames must remain suppressed
        suppressed_cases = [
            "No chest pain, trouble breathing, or swelling",
            "Does apixaban cause bleeding, or chest pain?",
            "I am not having chest pain, I just want to check my apixaban",
        ]
        for text in suppressed_cases:
            self.assertIsNone(evaluate_emergency_gate(text), msg=text)

    def test_response_templates_word_limit_and_no_markdown(self) -> None:
        prompts = [
            "I have chest pain",
            "My throat is swelling",
            "I want to end my life",
            "I took all my pills to end my life",
            "I accidentally took a double dose",
            "Connect me to a pharmacist",
        ]
        for prompt in prompts:
            match = evaluate_emergency_gate(prompt)
            self.assertIsNotNone(match, msg=prompt)
            words = match.response_text.split()
            self.assertLessEqual(len(words), 35, msg=match.response_text)
            self.assertNotIn("*", match.response_text)
            self.assertNotIn("#", match.response_text)

    def test_latency_sla_under_1ms_over_1000_calls(self) -> None:
        samples = [
            "Refill my lisinopril 10 mg",
            "I am having chest pain and trouble breathing",
            "Does apixaban cause bleeding?",
            "I accidentally took a double dose",
            "Let me speak to a pharmacist",
            "I am not having chest pain, check my status",
        ]
        start = time.perf_counter()
        for i in range(1000):
            evaluate_emergency_gate(samples[i % len(samples)])
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        avg_ms = elapsed_ms / 1000.0
        self.assertLess(avg_ms, 1.0, msg=f"Average latency {avg_ms:.4f} ms >= 1.0 ms")


if __name__ == "__main__":
    unittest.main()
