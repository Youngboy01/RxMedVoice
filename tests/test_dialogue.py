import asyncio
import json
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, AsyncMock, patch

from test_safety_gates import _IsolatedStoreMixin
from rxvoice.safety_gate import CallSession, process_caller_request
from rxvoice.nlu_extractor import HybridNLUExtractor, NeuralNLUExtractor, DeterministicNLUExtractor
from rxvoice.gradium_bridge import GradiumBridge


class Dialogues(_IsolatedStoreMixin, unittest.TestCase):
    def setUp(self):
        tmp, self.store = self._make_store()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(time.sleep, .2)
        self.session = CallSession(authenticated=True, bound_patient_id="P-101")
        self.local = DeterministicNLUExtractor(kg=self.store.kg)
        self.remote = NeuralNLUExtractor(gemini_api_key="offline", nvidia_api_key="")
        self.client = Mock()
        self.remote._get_session = lambda: self.client
        self.agent = HybridNLUExtractor(kg=self.store.kg, neural=self.remote)

    def turn(self, text="", key=None, remote=False, final=True):
        return process_caller_request(text, "P-101", self.store, session=self.session,
            require_confirmation=True, dtmf_digit=key, is_final=final,
            nlu=self.agent if remote else self.local)[1]

    def replay(self, index, text=None, **changes):
        fixture = Path(__file__).resolve().parent / "fixtures" / "dialogue_replays" / f"{index}Q.json"
        sample, _, _, content = json.loads(fixture.read_text())
        frame = dict(json.loads(content), **changes)
        body = {"choices": [{"message": {"content": json.dumps(frame)}}]}
        response = Mock(status_code=200, headers={}, content=json.dumps(body).encode())
        response.json.return_value = body
        self.client.post.return_value = response
        return self.turn(text or sample, remote=True)

    def test_two_products(self):
        self.assertEqual(self.replay(8).action, "clarify_product")
        self.assertEqual(self.replay(14, "Eliquis five milligrams", request_words="", rx=[]).action,
                         "confirm_refill")
        done = self.turn(key="1")
        self.assertEqual(done.action, "refill_confirmed")
        self.assertIn("atorvastatin", done.response_text)
        self.assertIsNone(self.session.active_offer)
        before = self._get_refills(self.store, "RX-4093")
        self.turn(key="1")
        self.assertEqual(self._get_refills(self.store, "RX-4093"), before)
        self.assertEqual(self.turn("Refill atorvastatin 20 mg RX4093").action, "confirm_refill")
        self.assertEqual(self.turn(key="1").action, "refill_confirmed")
        self.assertEqual(self._get_refills(self.store, "RX-4093"), before - 1)

    def test_cancel_clears_reminder(self):
        self.replay(8)
        self.turn("Eliquis five milligrams")
        self.turn(key="2")
        self.assertFalse(self.session.products)

    def test_mislabeled_inquiry(self):
        for words in ("", "please order"):
            self.replay(13, intent="refill", request_words=words)
            self.assertIsNone(self.session.active_offer)
            self.assertIsNone(self.session.pending_intent)
            self.turn(key="1")
            self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)

    def test_identifier_only_reply_stays_local(self):
        for reply in ("RX4092", "RX-4092.", "RX 4092"):
            self.replay(3)
            self.client.reset_mock()
            self.assertEqual(self.turn(reply, remote=True).action, "eligibility_info")
            self.client.post.assert_not_called()
            self.assertIsNone(self.session.active_offer)

    def test_read_only_recovery(self):
        self.replay(3)
        self.assertEqual(self.turn(key="4092").action, "eligibility_info")
        self.assertIsNone(self.session.active_offer)

    def test_status_followup_cannot_refill(self):
        self.assertEqual(self.replay(25).action, "clarify_product")
        self.assertEqual(self.turn(key="4092").action, "status_info")
        self.assertIsNone(self.session.active_offer)

    def test_failed_model_does_not_offer(self):
        with patch.object(self.remote, "extract", return_value=None):
            self.turn("Refill RX4092", remote=True)
        self.assertIsNone(self.session.active_offer)

    def test_interim_confirmation(self):
        self.replay(14)
        self.turn("confirm refill", final=False)
        self.assertEqual(self._get_refills(self.store, "RX-4092"), 2)


class Deadlines(unittest.IsolatedAsyncioTestCase):
    async def test_stt_hang(self):
        bridge = GradiumBridge(api_key="test", io_timeout=.03)
        async def hang(*a, **kw):
            await asyncio.Event().wait()
        bridge._recognize = hang
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(bridge._stt_async(b""), .5)
        bridge._recognize = AsyncMock(return_value="recovered")
        self.assertEqual(await bridge._stt_async(b""), "recovered")

    async def test_stream_stall_closes(self):
        bridge = GradiumBridge(api_key="test", io_timeout=.03)
        async def chunks():
            yield b"first"
            await asyncio.Event().wait()
        stream = Mock(iter_bytes=chunks, aclose=AsyncMock())
        with patch("gradium.client.GradiumClient") as client:
            client.return_value.tts_stream = AsyncMock(return_value=stream)
            data = bridge.iter_tts_stream_async("test", voice_id="test")
            self.assertEqual(await anext(data), b"first")
            with self.assertRaises(TimeoutError):
                await anext(data)
            stream.aclose.assert_awaited_once()


class RestDeadline(unittest.TestCase):
    def test_hung_catalog_is_bounded_and_late_data_discarded(self):
        import threading
        bridge = GradiumBridge(api_key="test", io_timeout=.05)
        release = threading.Event()
        def blocked(*args, **kwargs):
            release.wait(3)
            return Mock(json=lambda: [{"language":"en", "uid":"late"}])
        try:
            with patch("rxvoice.gradium_bridge.requests.get", side_effect=blocked) as get:
                start = time.monotonic()
                for _ in range(3):
                    with self.assertRaises(TimeoutError):
                        bridge.pick_voice()
                self.assertLess(time.monotonic() - start, 1)
                self.assertEqual(get.call_count, 2)
        finally:
            release.set()
        self.assertTrue(bridge._http_slots.acquire(timeout=1))
        bridge._http_slots.release()
        self.assertIsNone(bridge._voice_catalog)
        with patch("rxvoice.gradium_bridge.requests.get") as get:
            get.return_value.json.return_value = [{"language":"en", "uid":"fresh"}]
            self.assertEqual(bridge.pick_voice()["uid"], "fresh")
