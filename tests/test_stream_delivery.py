"""Streaming timing and delivery invariants with a local fake provider."""
import asyncio
import io
import unittest
import wave
from unittest.mock import AsyncMock, Mock, patch

from rxvoice.gradium_bridge import GradiumBridge, PlaybackGate


def sample():
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(b"\x01\x02" * 10)
    return data.getvalue()


class Streaming(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bridge = GradiumBridge(api_key="offline", io_timeout=2)
        self.addCleanup(self.bridge.close)
        self.gate = PlaybackGate("call", "inc")
        client = self.enterContext(patch("gradium.client.GradiumClient")).return_value
        self.stream = Mock(aclose=AsyncMock())
        self.open = client.tts_stream = AsyncMock(return_value=self.stream)

    async def test_first_complete_sample_and_explicit_ack(self):
        now = [0]
        wav = sample()

        async def frames():
            for i, frame in enumerate([wav[:44], wav[44:45], wav[45:46], wav[46:]], 1):
                now[0] = i
                yield frame

        self.stream.iter_bytes = frames
        gate = self.gate
        gen = gate.begin_playback()
        with patch("rxvoice.gradium_bridge.time.perf_counter", side_effect=lambda: now[0]):
            audio, first, total = await self.bridge.tts_stream_wav_async(
                "hello", voice_id="v", playback_gate=gate, generation=gen)
        self.assertEqual((audio, first, total), (wav, 3000, 4000))
        self.assertFalse(gate.is_generation_completed("call", "inc", gen))
        self.assertTrue(gate.mark_completed("call", "inc", gen))
        fresh = gate.begin_playback()
        self.assertFalse(gate.is_generation_completed("call", "inc", fresh))
        self.assertFalse(gate.mark_completed("call", "inc", gen))

    async def test_stalled_receive_interrupt(self):
        waiting = asyncio.Event()
        cancelled = asyncio.Event()

        async def frames():
            yield sample()
            waiting.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.stream.iter_bytes = frames
        task = asyncio.create_task(self.bridge.tts_stream_wav_async(
            "hello", voice_id="v", playback_gate=self.gate))
        await asyncio.wait_for(waiting.wait(), .5)
        self.gate.interrupt()
        with self.assertRaises(InterruptedError):
            await asyncio.wait_for(task, .5)
        self.assertTrue(cancelled.is_set())
        self.stream.aclose.assert_awaited_once()
        self.assertFalse(self.gate.mark_completed("call", "inc", 0))

    async def test_header_only_fails(self):
        async def frames():
            yield sample()[:44]

        self.stream.iter_bytes = frames
        with self.assertRaises(ValueError):
            await self.bridge.tts_stream_wav_async("hello", voice_id="v")

    async def test_stalled_open_interrupt(self):
        ready = asyncio.Event()

        async def opening(*args):
            ready.set()
            await asyncio.Event().wait()

        self.open.side_effect = opening
        task = asyncio.create_task(self.bridge.tts_stream_wav_async(
            "hello", voice_id="v", playback_gate=self.gate))
        await asyncio.wait_for(ready.wait(), .5)
        self.gate.interrupt("hangup")
        with self.assertRaises(InterruptedError):
            await asyncio.wait_for(task, .5)
        self.assertFalse(self.gate.active)

    async def test_stale_generation_never_contacts_provider(self):
        self.gate.interrupt()
        with self.assertRaises(InterruptedError):
            await self.bridge.tts_stream_wav_async(
                "hello", voice_id="v", playback_gate=self.gate, generation=0)
        self.open.assert_not_awaited()
