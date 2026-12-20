"""Regression checks for compact extraction and action evidence."""
import json
import unittest

from rxvoice.nlu_extractor import NeuralNLUExtractor, post_validate_nlu_frame


class CompactExtraction(unittest.TestCase):
    def parse(self, **updates):
        result = dict(intent="dosage_info", items=[], request_words="", rx=[],
                      form="none", escalation="none", uncertain=False)
        result.update(updates)
        body = {"choices": [{"message": {"content": json.dumps(result)}}]}
        model = NeuralNLUExtractor(gemini_api_key="", nvidia_api_key="")
        return model._parse_chat_completion(body, "gemini", 1.0)

    def test_form_only_requires_identity(self):
        for form in ("liquid", "tablet", "capsule"):
            data = self.parse(items=[dict(name=form, role="target", dose="5 mg")])
            frame = post_validate_nlu_frame(data, f"I want a {form} five milligrams")
            self.assertEqual(frame.form_role, "unresolved")

    def test_invalid_action_quote(self):
        for invalid in (None, False, 2, ["refill"]):
            self.assertIsNone(self.parse(intent="refill", request_words=invalid))

    def test_excluded_form_does_not_block_named_target(self):
        data = self.parse(items=[dict(name="Eliquis", role="target", dose="5 mg"),
                                dict(name="cream", role="excluded", dose="")])
        frame = post_validate_nlu_frame(data, "I want Eliquis five milligrams, not my cream")
        self.assertNotEqual(frame.form_role, "unresolved")
