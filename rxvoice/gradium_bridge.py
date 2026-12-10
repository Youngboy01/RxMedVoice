"""
gradium_bridge.py
Clean wrapper around Gradium TTS & STT for RxVoice:
- TTS via REST (/post/speech/tts) matching TensorTonic's starter.py
- STT via GradiumClient WebSocket stream (with WAV chunking)
- Layer 4 Round-Trip Verification: transcribes generated TTS audio and checks
  critical clinical keywords, falling back to phonetic respelling on mismatch.
"""

import asyncio
import difflib
import hashlib
import io
import os
import re
import struct
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import requests

from .normalizer import ClinicalNormalizer

API_BASE = "https://api.gradium.ai/api"


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    spoken_text: str
    tts_ms: float
    roundtrip_transcript: str
    layer4_passed: bool
    retried_with_phonetics: bool
    duration_sec: float


def wav_duration_seconds(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else 0.0
    except Exception:
        return 0.0


def _patch_wav_header(wav_bytes: bytes) -> bytes:
    """Fix placeholder 0x7FFFFFFF/0xFFFFFFFF RIFF & data chunk sizes in streamed WAVs."""
    if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
        data_pos = wav_bytes.find(b"data", 12)
        if data_pos != -1 and data_pos + 8 <= len(wav_bytes):
            buf = bytearray(wav_bytes)
            buf[4:8] = struct.pack("<I", len(wav_bytes) - 8)
            buf[data_pos + 4 : data_pos + 8] = struct.pack("<I", len(wav_bytes) - (data_pos + 8))
            return bytes(buf)
    return wav_bytes


def extract_wav_pcm(wav_bytes: bytes, target_rate: int = 24000) -> Tuple[bytes, int]:
    import audioop

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())

    if channels == 2:
        pcm = audioop.tomono(pcm, sampwidth, 0.5, 0.5)
    if sampwidth != 2:
        pcm = audioop.lin2lin(pcm, sampwidth, 2)
    if rate != target_rate:
        pcm, _ = audioop.ratecv(pcm, 2, 1, rate, target_rate, None)
    return pcm, target_rate


_NUM_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve",
}


def check_critical_tokens(roundtrip_text: str, critical_tokens: List[str]) -> Tuple[bool, List[str]]:
    """Verify every critical token (drug name, digits, strength) survived TTS -> STT."""
    if not critical_tokens:
        return True, []
    low = roundtrip_text.lower()
    # Normalize spaced digits in STT output (e.g. "4 0 9 2" -> "4092")
    compact = re.sub(r"(?<=\d)\s+(?=\d)", "", low)
    missing = []
    for tok in critical_tokens:
        t = tok.lower().strip()
        if not t:
            continue
        # Extract numeric parts (supports multi-number tokens like "875 mg/125 mg" and spoken words like "one")
        digit_groups = re.findall(r"\d+", t)
        if digit_groups:
            all_digits_ok = all(
                re.search(rf"(?<!\d){re.escape(d)}(?!\d)", compact)
                or (d in _NUM_WORDS and re.search(rf"\b{_NUM_WORDS[d]}\b", low))
                for d in digit_groups
            )
            if all_digits_ok:
                continue
            missing.append(tok)
            continue
        if t in low or t in compact:
            continue
        # Fuzzy check for drug names (single word or syllable-joined n-grams like "uh pik suh ban")
        words = re.findall(r"[a-zA-Z]+", low)
        joined_candidates = list(words)
        for n in (2, 3, 4):
            for i in range(len(words) - n + 1):
                joined_candidates.append("".join(words[i : i + n]))
        first_word = re.findall(r"[a-zA-Z]+", t)
        if first_word:
            target = first_word[0]
            targets = [target]
            phonetic = ClinicalNormalizer().phonetic_lexicon.get(target)
            if phonetic:
                targets.append(re.sub(r"[^a-z]", "", phonetic.lower()))
            if any(
                difflib.SequenceMatcher(None, w, tgt).ratio() >= 0.72
                for w in joined_candidates
                for tgt in targets
            ):
                continue
        missing.append(tok)
    return len(missing) == 0, missing


class GradiumBridge:
    def __init__(self, api_key: Optional[str] = None, language: str = "en", cache_dir: Optional[Path] = None):
        self.api_key = api_key or os.environ.get("GRADIUM_API_KEY", "")
        self.language = language
        self._voice_cache = {}
        self.last_session_id: Optional[str] = None
        self.normalizer = ClinicalNormalizer()
        self.cache_dir = cache_dir or (Path(__file__).resolve().parent.parent / "outputs" / "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _headers(self) -> dict:
        if not self.api_key:
            raise RuntimeError("GRADIUM_API_KEY not found in environment.")
        return {"x-api-key": self.api_key}

    def pick_voice(self, language: Optional[str] = None, index: int = 0) -> dict:
        lang = language or self.language
        cache_key = f"{lang}:{index}"
        if cache_key not in self._voice_cache:
            resp = requests.get(
                f"{API_BASE}/voices/",
                headers=self._headers(),
                params={"include_catalog": "true"},
                timeout=30,
            )
            resp.raise_for_status()
            matches = [v for v in resp.json() if v.get("language") == lang]
            if not matches:
                raise RuntimeError(f"No Gradium voices found for language={lang}")
            self._voice_cache[cache_key] = matches[min(index, len(matches) - 1)]
        return self._voice_cache[cache_key]

    def tts_wav(self, text: str, voice_id: Optional[str] = None, padding_bonus: float = 0.0) -> Tuple[bytes, float]:
        vid = voice_id or self.pick_voice()["uid"]
        cache_key = hashlib.sha256(f"{vid}|{padding_bonus}|{text}".encode("utf-8")).hexdigest()[:16]
        cache_path = self.cache_dir / f"tts_{cache_key}.wav"
        if cache_path.exists():
            return cache_path.read_bytes(), 0.0

        payload = {
            "voice_id": vid,
            "text": text,
            "output_format": "wav",
            "only_audio": True,
        }
        if padding_bonus:
            payload["json_config"] = {"padding_bonus": padding_bonus}

        t0 = time.perf_counter()
        resp = requests.post(
            f"{API_BASE}/post/speech/tts",
            headers=self._headers(),
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_session_id = resp.headers.get("X-Gradium-Session-Id")
        cache_path.write_bytes(resp.content)
        return resp.content, elapsed_ms

    async def _stt_async(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
    ) -> str:
        import gradium

        client = gradium.client.GradiumClient(api_key=self.api_key)
        pcm_data, sample_rate = extract_wav_pcm(wav_bytes)
        input_fmt = "pcm"

        # Stream in 3840-byte chunks (80ms frames at 24kHz 16-bit mono)
        chunk_size = 3840
        transcript_parts: List[str] = []

        json_cfg: dict = {"language": self.language}
        if keywords:
            json_cfg["keywords"] = {
                "words": keywords[:500],
                "boost": keyword_boost,
            }

        stt_kwargs: dict = {
            "model_name": "default",
            "input_format": input_fmt,
            "json_config": json_cfg,
        }
        if keyword_boost_id:
            stt_kwargs["keyword_boost_id"] = keyword_boost_id

        async with client.stt_realtime(**stt_kwargs) as stt:
            async def sender():
                for i in range(0, len(pcm_data), chunk_size):
                    await stt.send_audio(pcm_data[i : i + chunk_size])
                    await asyncio.sleep(0.01)
                await stt.send_eos()

            async def receiver():
                async for msg in stt:
                    if msg.get("type") == "text":
                        txt = msg.get("text", "").strip()
                        if txt:
                            transcript_parts.append(txt)
                    elif msg.get("type") == "end_of_stream":
                        return

            await asyncio.gather(sender(), receiver())

        return " ".join(transcript_parts).strip()

    def stt_wav(
        self,
        wav_bytes: bytes,
        keyword_boost_id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        keyword_boost: float = 2.0,
    ) -> Tuple[str, float]:
        boost_sig = f"{keyword_boost_id or ''}|{keyword_boost}|{','.join((keywords or [])[:500])}"
        cache_key = hashlib.sha256(wav_bytes + boost_sig.encode("utf-8")).hexdigest()[:16]
        cache_path = self.cache_dir / f"stt_{cache_key}.txt"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8"), 0.0

        t0 = time.perf_counter()
        coro = self._stt_async(
            wav_bytes,
            keyword_boost_id=keyword_boost_id,
            keywords=keywords,
            keyword_boost=keyword_boost,
        )
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    text = pool.submit(asyncio.run, coro).result()
            else:
                text = loop.run_until_complete(coro)
        except RuntimeError:
            text = asyncio.run(coro)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cache_path.write_text(text, encoding="utf-8")
        return text, elapsed_ms

    async def _tts_stream_async(
        self,
        text: str,
        voice_id: str,
        padding_bonus: float = 0.0,
    ) -> Tuple[bytes, float, float]:
        import gradium

        client = gradium.client.GradiumClient(api_key=self.api_key)
        setup: gradium.TTSSetup = {
            "model_name": "default",
            "voice_id": voice_id,
            "output_format": "wav",
        }
        if padding_bonus:
            setup["json_config"] = {"padding_bonus": padding_bonus}

        t0 = time.perf_counter()
        ttfa_ms: Optional[float] = None
        chunks: List[bytes] = []
        stream = await client.tts_stream(setup, text)
        async for chunk in stream.iter_bytes():
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(chunk)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return _patch_wav_header(b"".join(chunks)), (ttfa_ms or total_ms), total_ms

    def tts_stream_wav(
        self,
        text: str,
        voice_id: Optional[str] = None,
        padding_bonus: float = 0.0,
    ) -> Tuple[bytes, float, float]:
        """Stream TTS via WebSocket and return (wav_bytes, ttfa_ms, total_ms)."""
        vid = voice_id or self.pick_voice()["uid"]
        cache_key = hashlib.sha256(f"stream|{vid}|{padding_bonus}|{text}".encode("utf-8")).hexdigest()[:16]
        cache_path = self.cache_dir / f"tts_stream_{cache_key}.wav"
        if cache_path.exists():
            return _patch_wav_header(cache_path.read_bytes()), 0.0, 0.0

        coro = self._tts_stream_async(text, vid, padding_bonus=padding_bonus)
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    wav_bytes, ttfa_ms, total_ms = pool.submit(asyncio.run, coro).result()
            else:
                wav_bytes, ttfa_ms, total_ms = loop.run_until_complete(coro)
        except RuntimeError:
            wav_bytes, ttfa_ms, total_ms = asyncio.run(coro)
        cache_path.write_bytes(wav_bytes)
        return wav_bytes, ttfa_ms, total_ms

    def speak_and_verify(
        self,
        raw_text: str,
        critical_tokens: Optional[List[str]] = None,
        out_path: Optional[Path] = None,
        voice_id: Optional[str] = None,
    ) -> SynthesisResult:
        """
        Normalize text -> synthesize with Gradium TTS -> verify with Gradium STT.
        If critical tokens are mangled, automatically retry once with phonetic respelling
        and positive padding_bonus.
        """
        spoken = self.normalizer.normalize(raw_text, use_phonetics=False)
        wav_bytes, tts_ms = self.tts_wav(spoken, voice_id=voice_id)
        rt_text, _ = self.stt_wav(wav_bytes)
        passed, _ = check_critical_tokens(rt_text, critical_tokens or [])
        retried = False

        if not passed:
            retried = True
            spoken_phonetic = self.normalizer.normalize(raw_text, use_phonetics=True)
            wav_bytes, tts_ms_retry = self.tts_wav(spoken_phonetic, voice_id=voice_id, padding_bonus=1.0)
            tts_ms += tts_ms_retry
            spoken = spoken_phonetic
            rt_text, _ = self.stt_wav(wav_bytes)
            passed, _ = check_critical_tokens(rt_text, critical_tokens or [])

        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)

        return SynthesisResult(
            wav_bytes=wav_bytes,
            spoken_text=spoken,
            tts_ms=tts_ms,
            roundtrip_transcript=rt_text,
            layer4_passed=passed,
            retried_with_phonetics=retried,
            duration_sec=wav_duration_seconds(wav_bytes),
        )
