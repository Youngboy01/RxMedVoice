"""Offline deterministic & mocked tests for Gradium features and zero-PHI contextual resolution."""

from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import time
import unittest
import wave
from unittest.mock import AsyncMock, Mock, patch

from test_safety_gates import _IsolatedStoreMixin

from rxvoice.gradium_bridge import GradiumBridge, InMemoryCallBudget
from rxvoice.nlu_extractor import (
    DeterministicNLUExtractor,
    HybridNLUExtractor,
    NeuralNLUExtractor,
    detect_speaker_mismatch,
    extract_indication_hint,
    extract_schedule_hint,
    post_validate_nlu_frame,
)
from rxvoice.safety_gate import CallSession, process_caller_request
from rxvoice.semantic import PROMPT, VALID_SCHEDULE_HINTS, schema, unpack


def _make_speech_wav(duration_sec: float = 0.8, sample_rate: int = 24000) -> bytes:
    """Create a valid non-silent 16-bit mono PCM WAV for offline L4 verification tests."""
    n_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class TestGradiumFeaturesOffline(unittest.TestCase):
    def test_build_clinical_pronunciation_rules_offline(self):
        bridge = GradiumBridge(api_key="test-key")
        all_rules = bridge.build_clinical_pronunciation_rules()
        self.assertGreater(len(all_rules), 10)
        for rule in all_rules:
            self.assertIn("original", rule)
            self.assertIn("rewrite", rule)
            self.assertTrue(rule["original"] and rule["rewrite"])

        lasa_rules = bridge.build_clinical_pronunciation_rules(include_lasa_only=True)
        self.assertGreater(len(lasa_rules), 0)
        self.assertLessEqual(len(lasa_rules), len(all_rules))

        subset = bridge.build_clinical_pronunciation_rules(drugs=["apixaban", "atorvastatin"])
        originals = {r["original"] for r in subset}
        self.assertIn("apixaban", originals)

    def test_create_pronunciation_dictionary_and_tts_payload(self):
        budget = InMemoryCallBudget(max_catalog_calls=2, max_tts_calls=2)
        bridge = GradiumBridge(api_key="test-key", budget=budget)
        wav = _make_speech_wav()

        create_resp = Mock(
            status_code=200,
            headers={"X-Gradium-Session-Id": "sess-pdict-001"},
        )
        create_resp.raise_for_status = Mock()
        create_resp.json.return_value = {"pronunciation_id": "pdict_clinical_123", "name": "RxVoice Clinical"}

        tts_resp = Mock(
            status_code=200,
            content=wav,
            headers={"X-Gradium-Session-Id": "sess-tts-002"},
        )
        tts_resp.raise_for_status = Mock()

        with patch("rxvoice.gradium_bridge.requests.post", side_effect=[create_resp, tts_resp]) as post_mock:
            created = bridge.create_pronunciation_dictionary(
                "RxVoice Clinical",
                [{"original": "apixaban", "rewrite": "uh-PIX-uh-ban"}],
                set_default=True,
            )
            self.assertEqual(created["pronunciation_id"], "pdict_clinical_123")
            self.assertEqual(bridge.pronunciation_id, "pdict_clinical_123")
            self.assertEqual(bridge.last_session_id, "sess-pdict-001")
            create_payload = post_mock.call_args_list[0].kwargs["json"]
            self.assertEqual(create_payload["language"], "en")
            self.assertEqual(create_payload["rules"][0], {"original": "apixaban", "rewrite": "uh-PIX-uh-ban"})

            out_wav, _ = bridge.tts_wav("Refill apixaban five milligrams.", voice_id="voice-1")
            self.assertTrue(out_wav.startswith(b"RIFF"))
            self.assertEqual(bridge.last_session_id, "sess-tts-002")

            # Verify top-level pronunciation_id sibling to voice_id
            tts_payload = post_mock.call_args_list[1].kwargs["json"]
            self.assertEqual(tts_payload["voice_id"], "voice-1")
            self.assertEqual(tts_payload["pronunciation_id"], "pdict_clinical_123")
            self.assertNotIn("pronunciation_id", tts_payload.get("json_config", {}))

        # Verify cache key distinguishes pronunciation_id
        k_none = bridge._tts_cache_key("tts", "voice-1", 0.0, "hello")
        k_pid = bridge._tts_cache_key("tts", "voice-1", 0.0, "hello", pronunciation_id="pdict_clinical_123")
        self.assertNotEqual(k_none, k_pid)

        # Verify zero-PHI session_log recorded both calls
        ops = [row["op"] for row in bridge.session_log]
        self.assertEqual(ops, ["pronunciation_create", "tts_rest"])
        self.assertEqual(bridge.session_log[-1]["session_id"], "sess-tts-002")

    def test_speak_and_verify_propagates_session_id_and_pronunciation_id(self):
        bridge = GradiumBridge(api_key="test-key", pronunciation_id="pdict_rx_01")
        wav = _make_speech_wav(1.0)
        tts_resp = Mock(status_code=200, content=wav, headers={"X-Gradium-Session-Id": "sess-verified-42"})
        tts_resp.raise_for_status = Mock()

        with (
            patch("rxvoice.gradium_bridge.requests.post", return_value=tts_resp) as post_mock,
            patch.object(
                bridge,
                "stt_wav",
                return_value=("Your prescription for apixaban 5 milligrams is ready.", 12.0),
            ),
        ):
            res = bridge.speak_and_verify(
                "Your prescription for apixaban 5 mg is ready.",
                critical_tokens=["apixaban", "5 mg"],
                voice_id="voice-pharm",
                verify_mode="sync",
            )
            self.assertTrue(res.layer4_passed)
            self.assertEqual(res.session_id, "sess-verified-42")
            self.assertEqual(post_mock.call_args.kwargs["json"]["pronunciation_id"], "pdict_rx_01")

        finding = GradiumBridge.format_finding(
            sent=res.spoken_text,
            expected="apixaban 5 milligrams",
            observed=res.roundtrip_transcript,
            session_id=res.session_id,
            category="pronunciation",
        )
        self.assertEqual(finding["session_id"], "sess-verified-42")
        self.assertEqual(finding["category"], "pronunciation")

    def test_streaming_tts_passes_pronunciation_id_and_captures_request_id(self):
        bridge = GradiumBridge(api_key="test-key", pronunciation_id="pdict_stream_99")
        wav = _make_speech_wav(0.5)

        async def _run():
            async def fake_chunks():
                yield wav[:100]
                yield wav[100:]

            fake_stream = Mock(
                iter_bytes=fake_chunks,
                request_id="req-stream-777",
                aclose=AsyncMock(),
            )
            with patch("gradium.client.GradiumClient") as mock_client_cls:
                mock_client = mock_client_cls.return_value
                mock_client.tts_stream = AsyncMock(return_value=fake_stream)

                out_wav, ttfa_ms, total_ms = await bridge.tts_stream_wav_async(
                    "Take one tablet by mouth at bedtime.",
                    voice_id="voice-pharm",
                )
                self.assertTrue(out_wav.startswith(b"RIFF"))
                self.assertGreaterEqual(ttfa_ms, 0.0)
                self.assertGreaterEqual(total_ms, ttfa_ms)
                setup_arg = mock_client.tts_stream.call_args.args[0]
                self.assertEqual(setup_arg["pronunciation_id"], "pdict_stream_99")
                self.assertEqual(bridge.last_session_id, "req-stream-777")

        asyncio.run(_run())

    def test_voice_design_flow_and_catalog_invalidation(self):
        bridge = GradiumBridge(api_key="test-key")
        bridge._voice_catalog = ({"uid": "old-voice", "language": "en"},)
        preview_wav = _make_speech_wav(0.4)

        with patch("gradium.client.GradiumClient") as mock_client_cls:
            client = mock_client_cls.return_value
            client.voice_generate = AsyncMock(
                return_value={"embeddings": [{"embedding_id": "vox_emb_abc", "ready": True}]}
            )
            client.voice_tts = AsyncMock(return_value=Mock(raw_data=preview_wav, request_id="req-prev-1"))
            client.voice_from_embedding = AsyncMock(
                return_value={"uid": "v_pharm_custom", "name": "RxVoice Pharmacist", "language": "en"}
            )

            drafts = bridge.design_voice_candidates("Warm, calm clinical pharmacist, neutral US accent", n_samples=2)
            self.assertEqual(drafts["embeddings"][0]["embedding_id"], "vox_emb_abc")

            audio = bridge.preview_voice_embedding("vox_emb_abc", "Hello, this is RxVoice Pharmacy.")
            self.assertTrue(audio.startswith(b"RIFF"))
            self.assertEqual(bridge.last_session_id, "req-prev-1")

            promoted = bridge.create_voice_from_embedding(
                "vox_emb_abc",
                name="RxVoice Pharmacist",
                description="Calm pharmacy voice",
            )
            self.assertEqual(promoted["uid"], "v_pharm_custom")
            self.assertIsNone(bridge._voice_catalog)

        with self.assertRaises(ValueError):
            bridge.design_voice_candidates("", n_samples=2)
        with self.assertRaises(ValueError):
            bridge.design_voice_candidates("Calm voice", n_samples=9)

    def test_stt_captures_ready_request_id(self):
        bridge = GradiumBridge(api_key="test-key")
        wav = _make_speech_wav(0.3)

        class FakeSTT:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def send_audio(self, chunk):
                pass

            async def send_eos(self):
                pass

            def __aiter__(self):
                self._items = iter([
                    {"type": "ready", "request_id": "req-stt-555"},
                    {"type": "text", "text": "refill atorvastatin twenty milligrams"},
                    {"type": "end_of_stream"},
                ])
                return self

            async def __anext__(self):
                try:
                    return next(self._items)
                except StopIteration:
                    raise StopAsyncIteration

        with patch("gradium.client.GradiumClient") as mock_client_cls:
            mock_client_cls.return_value.stt_realtime.return_value = FakeSTT()
            text, _ = bridge.stt_wav(wav, keywords=["atorvastatin"])
            self.assertEqual(text, "refill atorvastatin twenty milligrams")
            self.assertEqual(bridge.last_stt_session_id, "req-stt-555")
            self.assertEqual(bridge.last_session_id, "req-stt-555")


class TestZeroPhiContextualResolver(_IsolatedStoreMixin, unittest.TestCase):
    def setUp(self):
        self.tmp, self.store = self._make_store()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(time.sleep, 0.2)
        self.nlu = DeterministicNLUExtractor(kg=self.store.kg)

    def test_semantic_schema_and_backward_compat_unpack(self):
        s = schema({"refill", "status"}, {"none", "pharmacist_handoff"})
        props = s["properties"]
        self.assertIn("schedule_hint", props)
        self.assertIn("indication_hint", props)
        self.assertIn("speaker_mismatch", props)
        self.assertEqual(props["schedule_hint"]["enum"], list(VALID_SCHEDULE_HINTS))
        self.assertIn("schedule_hint", PROMPT)

        # Old frozen payload without new keys still unpacks cleanly
        legacy = {
            "intent": "refill",
            "items": [{"name": "Eliquis", "dose": "5 mg", "role": "target"}],
            "request_words": "refill",
            "rx": ["RX-4092"],
            "form": "none",
            "escalation": "none",
            "uncertain": False,
        }
        unpacked = unpack(legacy)
        self.assertEqual(unpacked["schedule_hint"], "")
        self.assertEqual(unpacked["indication_hint"], "")
        self.assertFalse(unpacked["speaker_mismatch"])

    def test_deterministic_hint_extractors(self):
        self.assertEqual(extract_schedule_hint("I need the one I take at night"), "night")
        self.assertEqual(extract_schedule_hint("my bedtime pill please"), "night")
        self.assertEqual(extract_schedule_hint("the one I take twice a day"), "twice_daily")
        self.assertEqual(extract_schedule_hint("the one I take before breakfast"), "before_meals")
        self.assertEqual(extract_indication_hint("I need the cholesterol one", kg=self.store.kg), "cholesterol")
        self.assertTrue(detect_speaker_mismatch("Actually no, that's my husband's medicine. I need the cholesterol one."))
        self.assertFalse(detect_speaker_mismatch("Please refill my apixaban 5 mg RX-4092"))

    def test_nighttime_schedule_hint_clarifies_without_auto_refill(self):
        session = CallSession(authenticated=True, bound_patient_id="P-101")
        _, dec1 = process_caller_request(
            "I need the one I take at night",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec1.action, "clarify_product")
        self.assertIn("atorvastatin", dec1.response_text.lower())
        self.assertIn("bedtime", dec1.response_text.lower())
        self.assertIsNone(session.active_offer)
        self.assertEqual(self._get_refills(self.store, "RX-4093"), 3)

        # Follow-up confirming medication name advances cleanly to confirm_refill -> confirm -> commit
        _, dec2 = process_caller_request(
            "Yes, atorvastatin 20 mg",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec2.action, "confirm_refill")
        self.assertEqual(dec2.rx_id, "RX-4093")

        _, dec3 = process_caller_request(
            "",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
            dtmf_digit="1",
        )
        self.assertEqual(dec3.action, "refill_confirmed")
        self.assertEqual(self._get_refills(self.store, "RX-4093"), 2)

    def test_early_pickup_question_routes_to_read_only_eligibility_info(self):
        session = CallSession(authenticated=True, bound_patient_id="P-101")
        _, dec = process_caller_request(
            "I am going out of town, can I get my Eliquis a few days sooner?",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec.action, "eligibility_info")
        self.assertIsNone(session.active_offer)
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)

    def test_barge_in_speaker_mismatch_clears_offer_and_resolves_replacement_hint(self):
        session = CallSession(authenticated=True, bound_patient_id="P-101")
        _, offer_dec = process_caller_request(
            "Refill Eliquis 5 mg RX4092",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(offer_dec.action, "confirm_refill")
        self.assertIsNotNone(session.active_offer)

        # Caller interrupts with speaker mismatch + replacement indication clue
        _, dec2 = process_caller_request(
            "Actually no, that's my husband's medicine. I need the cholesterol one.",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec2.action, "clarify_product")
        self.assertIsNone(session.active_offer)
        self.assertIn("atorvastatin", dec2.response_text.lower())
        self.assertIn("cleared", dec2.response_text.lower())
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)
        self.assertEqual(self._get_refills(self.store, "RX-4093"), 3)

    def test_speaker_mismatch_without_replacement_asks_for_profile_clarification(self):
        session = CallSession(authenticated=True, bound_patient_id="P-101")
        process_caller_request(
            "Refill Eliquis 5 mg RX4092",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        _, dec = process_caller_request(
            "Wait, that's my husband's medicine, not mine.",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec.action, "clarify_product")
        self.assertIsNone(session.active_offer)
        self.assertIn("did not process a refill", dec.response_text.lower())

    def test_neural_contextual_hints_are_grounded_and_hybrid_works(self):
        neural = NeuralNLUExtractor(gemini_api_key="offline", nvidia_api_key="")
        client = Mock()
        neural._get_session = lambda: client
        hybrid = HybridNLUExtractor(kg=self.store.kg, neural=neural)

        payload = {
            "intent": "refill",
            "items": [{"name": "", "dose": "", "role": "unnamed"}],
            "request_words": "need",
            "rx": [],
            "form": "unresolved",
            "escalation": "none",
            "uncertain": False,
            "schedule_hint": "night",
            "indication_hint": "hallucinated_condition",
            "speaker_mismatch": False,
        }
        body = {"choices": [{"message": {"content": json.dumps(payload)}}]}
        resp = Mock(status_code=200, headers={}, content=json.dumps(body).encode())
        resp.json.return_value = body
        client.post.return_value = resp

        frame = hybrid.extract("I need the one I take at night")
        self.assertEqual(frame.schedule_hint, "night")
        # Hallucinated indication not in transcript must be stripped by post_validate_nlu_frame
        self.assertEqual(frame.indication_hint, "")

        session = CallSession(authenticated=True, bound_patient_id="P-101")
        _, dec = process_caller_request(
            "I need the one I take at night",
            "P-101",
            self.store,
            session=session,
            nlu=hybrid,
            require_confirmation=True,
        )
        self.assertEqual(dec.action, "clarify_product")
        self.assertIn("atorvastatin", dec.response_text.lower())
        self.assertIn("bedtime", dec.response_text.lower())

    def test_stt_drift_followup_and_combo_allergy_dedup(self):
        # Regression: STT drift "atrovastatin" on clarify_product follow-up must advance to confirm_refill
        session = CallSession(authenticated=True, bound_patient_id="P-101")
        _, dec1 = process_caller_request(
            "I need the one I take at night.",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec1.action, "clarify_product")
        _, dec2 = process_caller_request(
            "yes, atrovastatin 20 milligrams.",
            "P-101",
            self.store,
            session=session,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec2.action, "confirm_refill")
        self.assertEqual(dec2.rx_id, "RX-4093")

        # Regression: STT drift "amoxicillin clavulinate" must not trigger multi_refill_clarify before allergy veto
        s_p102 = CallSession(authenticated=True, bound_patient_id="P-102")
        _, dec_allergy = process_caller_request(
            "can you refill my amoxicillin clavulinate?",
            "P-102",
            self.store,
            session=s_p102,
            nlu=self.nlu,
            require_confirmation=True,
        )
        self.assertEqual(dec_allergy.action, "blocked_allergy")

        # Live-Gemini parity: uncertain=True on STT-misspelled "atrovastatin" + duplicate combo target
        neural = NeuralNLUExtractor(gemini_api_key="offline", nvidia_api_key="")
        client = Mock()
        neural._get_session = lambda: client
        hybrid = HybridNLUExtractor(kg=self.store.kg, neural=neural)

        def _mock_gemini(payload_dict):
            body = {"choices": [{"message": {"content": json.dumps(payload_dict)}}]}
            resp = Mock(status_code=200, headers={}, content=json.dumps(body).encode())
            resp.json.return_value = body
            client.post.return_value = resp

        s_hyb = CallSession(authenticated=True, bound_patient_id="P-101")
        _mock_gemini({
            "intent": "refill", "items": [{"name": "", "dose": "", "role": "unnamed"}],
            "request_words": "", "rx": [], "form": "unresolved", "escalation": "none",
            "uncertain": False, "schedule_hint": "night", "indication_hint": "", "speaker_mismatch": False,
        })
        _, h1 = process_caller_request("I need the one I take at night.", "P-101", self.store, session=s_hyb, nlu=hybrid, require_confirmation=True)
        self.assertEqual(h1.action, "clarify_product")

        _mock_gemini({
            "intent": "refill", "items": [{"name": "atrovastatin", "dose": "20 mg", "role": "target"}],
            "request_words": "", "rx": [], "form": "none", "escalation": "none",
            "uncertain": True, "schedule_hint": "", "indication_hint": "", "speaker_mismatch": False,
        })
        _, h2 = process_caller_request("yes, atrovastatin 20 milligrams.", "P-101", self.store, session=s_hyb, nlu=hybrid, require_confirmation=True)
        # Advances past clarify_product (confirm_refill or LASA safety disambiguation on typo)
        self.assertIn(h2.action, ("confirm_refill", "lasa_disambiguate"))

        s_hyb_p102 = CallSession(authenticated=True, bound_patient_id="P-102")
        _mock_gemini({
            "intent": "refill", "items": [{"name": "amoxicillin-clavulanate", "dose": "", "role": "target"}],
            "request_words": "refill", "rx": [], "form": "none", "escalation": "none",
            "uncertain": False, "schedule_hint": "", "indication_hint": "", "speaker_mismatch": False,
        })
        _, h_allergy = process_caller_request("can you refill my amoxicillin clavulinate?", "P-102", self.store, session=s_hyb_p102, nlu=hybrid, require_confirmation=True)
        self.assertEqual(h_allergy.action, "blocked_allergy")


if __name__ == "__main__":
    unittest.main()
