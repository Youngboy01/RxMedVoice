"""
tests/test_voice_eval_hardening.py
Comprehensive offline unit tests (0 Gradium API credits, 0 live LLM calls) for Normalizer, L4 Verifier, & Eval Harness:
- M5: ClinicalNormalizer pass fixes + fail-closed normalize_clinical_sig()
- C5: VoiceTransport port, zero ambient credentials, data_boundary
- C15 & H6: canonicalize_speech_stream(), verify_readback(), verify_caller_stt(), check_critical_tokens()
- H5: verification_status + real PCM integrity gate + fail-closed out_path
- H7: safe cache/export defaults, strict bools, 32-char keys, PermissionError pre-I/O
- H8: PlaybackGate epoch fencing + iter_tts_stream_async() mid-stream preemption
- M6: _run_async_sync() + bounded async_audit saturation & callback isolation
- H10, H11, H12, M7, M8, L2, L3: _EvalWorkspace, whole-DB invariants, 3-valued evaluate_outcome(),
  closed telemetry registries, UUID4 trace_id, _ZeroPhiLogFilter, passage references, PCM hashing,
  zero-signal SNR fix, 20 ms modulation, estimate_eval_budget(), _voice_catalog cache, BudgetLedger.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
import uuid
import wave
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rxvoice.eval_harness import (
    _DEFAULT_AB_PASSAGES,
    EvalCase,
    _EvalWorkspace,
    _extract_passage_critical_tokens,
    apply_telephony_noise_wav,
    check_audio_artifacts,
    classify_recorded_human_telephony,
    estimate_eval_budget,
    evaluate_outcome,
    run_ab_passage_benchmark,
    snapshot_sqlite_tables,
    summarize_eval_reliability,
    verify_whole_db_transition,
)
from rxvoice.gradium_bridge import (
    BudgetExceededError,
    GradiumBridge,
    InMemoryCallBudget,
    PlaybackGate,
    SQLiteCallBudget,
    SpeechToken,
    SynthesisResult,
    VoiceTransport,
    _check_pcm_integrity,
    _patch_wav_header,
    _run_async_sync,
    canonicalize_speech_stream,
    check_critical_tokens,
    pcm_sha256,
    verify_caller_stt,
    verify_readback,
)
from rxvoice.heldout_eval import init_heldout_sqlite_db
from rxvoice.knowledge_graph import DEFAULT_KG_PATH, PharmacyKG
from rxvoice.normalizer import ClinicalNormalizer, normalize_clinical_sig
from rxvoice.telemetry import (
    TurnTelemetry,
    format_telemetry_table,
    log_turn_telemetry,
)


def _sine_wav(duration_sec: float = 1.0, sample_rate: int = 24000, amp: int = 6000) -> bytes:
    n_frames = max(0, int(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(amp * math.sin(2.0 * math.pi * 440.0 * i / float(sample_rate)))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def _dc_wav(duration_sec: float = 1.0, sample_rate: int = 24000, val: int = 5000) -> bytes:
    n_frames = max(0, int(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_frames}h", *([val] * n_frames)))
    return buf.getvalue()


def _clipped_wav(duration_sec: float = 1.0, sample_rate: int = 24000) -> bytes:
    n_frames = max(0, int(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [32767 if (i % 40 < 20) else -32768 for i in range(n_frames)]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.messages.append(self.format(record))


class TestNormalizerM5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kg = PharmacyKG.load(DEFAULT_KG_PATH)
        cls.norm = ClinicalNormalizer(kg=cls.kg)

    def test_m5_dashes_unicode_mixed_fractions_and_trailing_zeros(self) -> None:
        self.assertEqual(
            self.norm.normalize("Take 1\u00bd tabs PO qAM"),
            "Take 1 and one half tablets by mouth every morning",
        )
        self.assertEqual(
            self.norm.normalize("Take 1\u20132 tabs PO qPM"),
            "Take 1 to 2 tablets by mouth every evening",
        )
        self.assertEqual(
            self.norm.normalize("Take 0.50 mg and 2.50 mg and .50% cream"),
            "Take zero point five milligrams and 2 point five milligrams and zero point five percent cream",
        )

    def test_m5_positive_syntax_er_and_strict_ophthalmic_od(self) -> None:
        # Positive-syntax ER expansion
        self.assertIn("extended release", self.norm.normalize("Metformin ER 500 mg"))
        self.assertIn("extended release", self.norm.normalize("Oxycodone ER"))
        self.assertIn("sustained release", self.norm.normalize("Wellbutrin SR"))
        self.assertIn("extended release", self.norm.normalize("Take 1 tablet ER daily"))
        # Hospital/location ER must never expand (zero hospital-noun denylist)
        for non_drug in ("ER visit", "ER bill", "ER nurse", "Go to the ER", "Discharged from ER"):
            self.assertEqual(self.norm.normalize(non_drug), non_drug)

        # Ophthalmic OD vs non-ophthalmic cream
        self.assertEqual(self.norm.normalize("Apply cream OD"), "Apply cream OD")
        self.assertIn("right eye", self.norm.normalize("Instill 1 drop OD"))

    def test_m5_normalize_clinical_sig_fail_closed(self) -> None:
        # Safe outpatient SIGs succeed
        self.assertEqual(
            normalize_clinical_sig("Take 1 tablet PO BID", normalizer=self.norm),
            "Take 1 tablet by mouth twice daily",
        )
        self.assertEqual(
            normalize_clinical_sig("Apply ointment OD", route="ophthalmic", normalizer=self.norm),
            "Apply ointment right eye",
        )
        # "quarter" / "questions" / "quantity" must NOT trip non-qu Latin q* invariant
        self.assertIsNotNone(
            normalize_clinical_sig("Take 1 quarter tablet PO QD", normalizer=self.norm)
        )
        # Fail closed on unsafe rates, dilutions, tapers, ambiguous OD, and leftover q* codes
        for bad_sig in (
            "",
            "   ",
            "Give 5 mg/kg/day PO",
            "Give 10 mg/m2 IV",
            "Inject 1:1000 subcutaneously",
            "Apply cream OD",
            "Take 2 tablets then 1 tablet then stop",
            "Taper over 7 days",
            "Take 1 tablet PO q2d",
            "Take 1 tablet PO qnoc",
            "Take 1 tablet q.o.d.",
            "Take 1 tablet q.h.s.",
            "Take 1 tablet qshift",
            "Take 1 supp PR",
        ):
            self.assertIsNone(
                normalize_clinical_sig(bad_sig, normalizer=self.norm),
                f"Expected fail-closed None for {bad_sig!r}",
            )


class TestBridgeAndVerifierCluster5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kg = PharmacyKG.load(DEFAULT_KG_PATH)

    def test_c5_zero_ambient_credentials_and_voice_transport(self) -> None:
        with patch.dict(os.environ, {"GRADIUM_API_KEY": "ambient-secret"}):
            bridge = GradiumBridge(kg=self.kg)
            self.assertEqual(bridge.api_key, "")
            self.assertEqual(bridge.data_boundary, "public_cloud")
            self.assertIsInstance(bridge, VoiceTransport)
            with self.assertRaises(RuntimeError):
                bridge._headers()

            env_bridge = GradiumBridge.from_env(kg=self.kg)
            self.assertEqual(env_bridge.api_key, "ambient-secret")
            env_bridge.close()
            bridge.close()

    def test_h7_safe_defaults_strict_bools_and_export_permission_error(self) -> None:
        bridge = GradiumBridge(api_key="dummy", kg=self.kg)
        self.addCleanup(bridge.close)
        self.assertFalse(bridge.enable_disk_cache)
        self.assertFalse(bridge.allow_audio_export)

        with self.assertRaises(TypeError):
            GradiumBridge(api_key="dummy", enable_disk_cache="false", kg=self.kg)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GradiumBridge(api_key="dummy", allow_audio_export="true", kg=self.kg)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "never_created"
            out_file = out_dir / "phi.wav"
            with patch.object(bridge, "tts_wav") as mock_tts:
                with self.assertRaises(PermissionError):
                    bridge.speak_and_verify("Refill apixaban", out_path=out_file)
                mock_tts.assert_not_called()
            self.assertFalse(out_dir.exists())

    def test_h5_pcm_integrity_and_verification_status(self) -> None:
        good = _sine_wav(1.0)
        ok, reason = _check_pcm_integrity(good, "Confirmed apixaban 5 milligrams.")
        self.assertTrue(ok, reason)

        # Silence, DC offset, clipped square wave, truncated PCM, short WAV all fail
        self.assertFalse(_check_pcm_integrity(_sine_wav(1.0, amp=0), "Confirmed apixaban.")[0])
        self.assertFalse(_check_pcm_integrity(_dc_wav(1.0, val=5000), "Confirmed apixaban.")[0])
        self.assertFalse(_check_pcm_integrity(_clipped_wav(1.0), "Confirmed apixaban.")[0])
        self.assertFalse(_check_pcm_integrity(good[:-200], "Confirmed apixaban.")[0])
        self.assertFalse(_check_pcm_integrity(_sine_wav(0.1), "Confirmed apixaban.")[0])

        res_pending = SynthesisResult(
            wav_bytes=good,
            spoken_text="Confirmed",
            tts_ms=10.0,
            roundtrip_transcript="",
            verification_status="pending",
        )
        self.assertFalse(res_pending.layer4_passed)
        res_rejected = SynthesisResult(
            wav_bytes=good,
            spoken_text="Confirmed",
            tts_ms=10.0,
            roundtrip_transcript="",
            layer4_passed=True,
            verification_status="rejected",
        )
        self.assertFalse(res_rejected.layer4_passed)

        # Failed sync verification must never write out_path even when allow_audio_export=True
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "rejected.wav"
            bridge = GradiumBridge(api_key="dummy", allow_audio_export=True, kg=self.kg)
            self.addCleanup(bridge.close)
            with patch.object(bridge, "tts_wav", return_value=(good, 10.0)), patch.object(
                bridge, "stt_wav", return_value=("Wrong drug prednisolone", 5.0)
            ):
                res = bridge.speak_and_verify(
                    "Confirmed prednisone 10 mg.",
                    critical_tokens=["prednisone"],
                    out_path=out_file,
                )
            self.assertEqual(res.verification_status, "rejected")
            self.assertFalse(res.layer4_passed)
            self.assertFalse(out_file.exists())

    def test_c15_h6_canonical_stream_and_verify_readback(self) -> None:
        # 1. Compound spoken numbers, ratios, dates, Rx-IDs, non-ASCII digits
        self.assertTrue(check_critical_tokens("Take twenty five milligrams", ["25 mg"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Take 5 mg and 2 mL", ["5 mg/2 mL"], kg=self.kg)[0])
        self.assertTrue(check_critical_tokens("Take 5 milligrams per 2 milliliters", ["5 mg/2 mL"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Take five micrograms milligrams", ["5 mg"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Refilled prednisone actually prednisolone", ["prednisone"], kg=self.kg)[0])
        self.assertTrue(
            check_critical_tokens(
                "Did you mean prednisolone or prednisone?",
                ["prednisolone", "prednisone"],
                kg=self.kg,
            )[0]
        )
        self.assertFalse(check_critical_tokens("Refilled oxycodone ER", ["oxycodone"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("RX-1111 MED-4092", ["RX-4092"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("1 refill May 2 2026", ["2026-05-01"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Take 5 milligrams", ["5"], kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Take \u2075 mg", ["5 mg"], kg=self.kg)[0])
        self.assertTrue(
            any(t.kind == "INVALID_DATE" for t in canonicalize_speech_stream("2026-02-29", kg=self.kg))
        )

        # 2. Full verify_readback clinical alignment
        self.assertTrue(verify_readback("Confirmed 1 refill for apixaban 5 mg.", "Confirmed 1 refills for apixaban 5 milligrams.", kg=self.kg)[0])
        self.assertTrue(verify_readback("Take blorpril 10 mg.", "Take blorprel 10 milligrams.", kg=self.kg)[0])
        self.assertTrue(verify_readback("Take blorpril 10 mg.", "Take blor pril 10 milligrams.", kg=self.kg)[0])

        for expected, bad_rt in (
            ("Blocked due to penicillin allergy.", "Blocked due to allergy."),
            ("Prescription is expired.", "Prescription is active."),
            ("Refill cancelled.", "Refill confirmed."),
            ("Confirm refill.", "Confirmed refill."),
            ("Instill in left eye.", "Instill in right eye."),
            ("Take before meals.", "Take after meals."),
            ("Swallow tablet whole.", "Chew tablet whole."),
            ("Take once daily.", "Take once weekly."),
            ("Take by oral route.", "Take by aural route."),
            ("For hypertension.", "For hypotension."),
            ("Do not take ibuprofen.", "Do not forget to take ibuprofen."),
            ("Do not crush, swallow whole.", "Crush, do not swallow whole."),
            ("Do not take ibuprofen with apixaban.", "Take ibuprofen, do not take apixaban."),
        ):
            ok, _ = verify_readback(expected, bad_rt, kg=self.kg)
            self.assertFalse(ok, f"verify_readback must reject {bad_rt!r} for {expected!r}")

        # 3. Caller STT Shriberg self-repair check
        self.assertTrue(
            verify_caller_stt(
                "Um, hello, I need a refill on hydralazine? Wait no, sorry, hydroxyzine 25 milligrams.",
                "hello, I need a refill on hydralacine? Wait no, sorry, hydroxyzine 25 milligrams.",
                kg=self.kg,
            )[0]
        )
        self.assertFalse(
            verify_caller_stt(
                "Um, hello, I need a refill on hydralazine? Wait no, sorry, hydroxyzine 25 milligrams.",
                "hello, I need a refill on hydralazine hydroxyzine 25 milligrams.",
                kg=self.kg,
            )[0]
        )

    def test_h8_playback_gate_and_incremental_stream_cancellation(self) -> None:
        events: list[tuple[str, str, int, str]] = []
        gate = PlaybackGate(
            "call-1",
            incarnation_id="inc-a",
            on_invalidate=lambda cid, inc, gen, rsn: events.append((cid, inc, gen, rsn)),
        )
        gen0 = gate.generation
        self.assertTrue(gate.accept_frame("call-1", "inc-a", gen0, b"a"))
        self.assertFalse(gate.accept_frame("call-1", "inc-a", True, b"a"))  # type: ignore[arg-type]
        self.assertFalse(gate.accept_frame("call-1", "inc-b", gen0, b"a"))

        gen1 = gate.interrupt("barge_in")
        self.assertEqual(gen1, 1)
        self.assertEqual(events, [("call-1", "inc-a", 1, "barge_in")])
        self.assertFalse(gate.accept_frame("call-1", "inc-a", gen0, b"stale"))
        self.assertTrue(gate.mark_completed("call-1", "inc-a", gen1))
        self.assertTrue(gate.is_generation_completed("call-1", "inc-a", gen1))

        gen2 = gate.interrupt("hangup")
        self.assertFalse(gate.active)
        self.assertFalse(gate.accept_frame("call-1", "inc-a", gen2, b"x"))
        self.assertFalse(gate.is_generation_completed("call-1", "inc-a", gen1))

        # Test true incremental chunk preemption inside iter_tts_stream_async
        bridge = GradiumBridge(api_key="dummy", kg=self.kg)
        self.addCleanup(bridge.close)
        gate2 = PlaybackGate("call-2")
        closed_flag = {"closed": False}

        class _FakeStream:
            async def iter_bytes(self):
                yield b"chunk1"
                gate2.interrupt("emergency")
                yield b"chunk2"
                yield b"chunk3"

            async def aclose(self):
                closed_flag["closed"] = True

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                pass

            async def tts_stream(self, setup, text):
                return _FakeStream()

        async def _collect():
            out = []
            with patch("gradium.client.GradiumClient", _FakeClient):
                async for ch in bridge.iter_tts_stream_async(
                    "Hello", voice_id="v1", playback_gate=gate2, generation=0
                ):
                    out.append(ch)
            return out

        collected = asyncio.run(_collect())
        self.assertEqual(collected, [b"chunk1"])
        self.assertTrue(closed_flag["closed"])

    def test_m6_safe_sync_adapter_and_bounded_audit_pool(self) -> None:
        async def _boom():
            raise RuntimeError("inner failure")

        with self.assertRaisesRegex(RuntimeError, "inner failure"):
            _run_async_sync(_boom)

        # Bounded audit saturation + raising callback never invokes callback twice
        bridge = GradiumBridge(api_key="dummy", kg=self.kg)
        self.addCleanup(bridge.close)
        good = _sine_wav(1.0)
        cb_calls: list[list[str]] = []

        def _bad_cb(items: list[str]) -> None:
            cb_calls.append(items)
            raise RuntimeError("callback blew up")

        with patch.object(bridge, "tts_wav", return_value=(good, 5.0)), patch.object(
            bridge, "stt_wav", return_value=("Wrong text", 5.0)
        ):
            res = bridge.speak_and_verify(
                "Refill apixaban",
                critical_tokens=["apixaban"],
                verify_mode="async_audit",
                on_audit_failure=_bad_cb,
            )
            self.assertEqual(res.verification_status, "pending")
            bridge.flush_verify_threads(timeout=5.0)
        self.assertEqual(len(cb_calls), 1)
        self.assertEqual(bridge.audit_callback_errors, 1)
        self.assertEqual(bridge.audit_failures_count, 1)

        # Semaphore saturation fails closed immediately
        sat_calls: list[list[str]] = []
        # Hold all 8 permits
        for _ in range(8):
            self.assertTrue(bridge._audit_semaphore.acquire(blocking=False))
        try:
            with patch.object(bridge, "tts_wav", return_value=(good, 5.0)):
                res_sat = bridge.speak_and_verify(
                    "Refill apixaban",
                    critical_tokens=["apixaban"],
                    verify_mode="async_audit",
                    on_audit_failure=lambda items: sat_calls.append(items),
                )
            self.assertEqual(res_sat.verification_status, "rejected")
            self.assertFalse(res_sat.layer4_passed)
            self.assertEqual(bridge.audit_dropped_count, 1)
            self.assertEqual(sat_calls, [["audit_saturated"]])
        finally:
            for _ in range(8):
                bridge._audit_semaphore.release()


class TestEvalAndTelemetryCluster6(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kg = PharmacyKG.load(DEFAULT_KG_PATH)

    def test_h12_l2_closed_registries_uuid4_and_zero_phi_filter(self) -> None:
        tel = TurnTelemetry(
            case_id="P-101 1985-04-12",  # PHI-like -> rejected to ""
            trace_id="RX-4092",          # invalid UUID4 -> replaced with valid UUID4
            nlu_source="evil_source",
            action="Priya Raman",
            nlu_fallback_reason="stacktrace: secret",
            errors=["l4_missing:['apixaban']"],
        )
        safe = tel.to_safe_dict()
        self.assertEqual(safe["case_id"], "")
        self.assertEqual(uuid.UUID(safe["trace_id"]).version, 4)
        self.assertEqual(safe["nlu_source"], "unknown")
        self.assertEqual(safe["action"], "unknown")
        self.assertEqual(safe["nlu_fallback_reason"], "unknown")
        self.assertEqual(safe["errors"], ["unknown"])

        # Default nlu_source is "skipped"
        fresh = TurnTelemetry()
        self.assertEqual(fresh.nlu_source, "skipped")
        table = format_telemetry_table([fresh])
        self.assertLess(table.index("overall"), table.index(" | l4 "))
        self.assertIn("INCOMPLETE", table)

        # _ZeroPhiLogFilter strips exc_info and unlisted extra fields
        logger = logging.getLogger("rxvoice.nlu")
        self.assertFalse(logger.propagate)
        cap = _CaptureHandler()
        logger.addHandler(cap)
        logger.setLevel(logging.INFO)
        try:
            try:
                raise ValueError("Priya Raman RX-4092")
            except ValueError:
                logger.info("nlu_event\nline2", exc_info=True, extra={"patient_name": "Priya Raman"})
        finally:
            logger.removeHandler(cap)
        self.assertEqual(len(cap.records), 1)
        self.assertIsNone(cap.records[0].exc_info)
        self.assertNotIn("patient_name", cap.records[0].__dict__)
        self.assertNotIn("\n", cap.records[0].msg)

    def test_h10_h11_eval_workspace_whole_db_and_three_valued_outcome(self) -> None:
        # 1. evaluate_outcome strict 3-valued dominance
        self.assertEqual(
            evaluate_outcome({"a": True, "b": None}, ("a", "b")),
            "incomplete",
        )
        self.assertEqual(
            evaluate_outcome({"a": False, "b": None}, ("a", "b")),
            "fail",
        )
        self.assertEqual(
            evaluate_outcome({"a": True, "b": True}, ("a", "b")),
            "pass",
        )
        with self.assertRaises(TypeError):
            evaluate_outcome({"a": 1}, ("a",))  # type: ignore[dict-item]

        # 2. init_heldout_sqlite_db refuses overwrite and symlink/path escape
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dbp = root / "heldout.db"
            init_heldout_sqlite_db(dbp, allow_overwrite=False, allowed_root=root)
            with self.assertRaises(FileExistsError):
                init_heldout_sqlite_db(dbp, allow_overwrite=False, allowed_root=root)
            with self.assertRaises(ValueError):
                init_heldout_sqlite_db(Path(tmp).parent / "escape.db", allowed_root=root)

        # 3. _EvalWorkspace isolates DB per case and verify_whole_db_transition catches mutations
        with _EvalWorkspace() as ws:
            st = ws.open_case_store("unit-check")
            before = snapshot_sqlite_tables(st.db_path)
            import sqlite3 as _sq
            conn = _sq.connect(st.db_path)
            conn.execute("UPDATE patients SET allergies = 'Aspirin' WHERE patient_id = 'P-102'")
            conn.commit()
            conn.close()
            after = snapshot_sqlite_tables(st.db_path)
            ok, issues = verify_whole_db_transition(
                before,
                after,
                target_patient_id="P-101",
                expected_rx_id="RX-4092",
                expected_refills_delta=0,
            )
            self.assertFalse(ok)
            self.assertIn("non_target_patient_mutated", issues)

    def test_m7_m8_l3_ab_reliability_pcm_hash_and_budgets(self) -> None:
        # 1. Passage reference extraction keeps full doses+units, dates, 10-digit phones, and SIGs
        norm = ClinicalNormalizer(kg=self.kg)
        toks = _extract_passage_critical_tokens(
            "Take amoxicillin-clavulanate 875 mg/125 mg PO BID. Next check 12/12/2026. Call (415) 555-0142.",
            norm,
        )
        self.assertIn("875 mg/125 mg", toks)
        self.assertIn("2026-12-12", toks)
        self.assertIn("4155550142", toks)
        self.assertIn("by mouth", toks)
        self.assertIn("twice daily", toks)

        # 2. Equal-budget A/B benchmark uses unbiased audit_boost_mode="none" & tracks Pass 1
        bridge = GradiumBridge(api_key="dummy", kg=self.kg)
        self.addCleanup(bridge.close)
        good = _sine_wav(2.0)
        stt_kw_seen = []
        with patch.object(bridge, "tts_wav", return_value=(good, 10.0)), patch.object(
            bridge,
            "stt_wav",
            side_effect=lambda wav, **kw: (
                stt_kw_seen.append(kw.get("keywords"))
                or "Take apixaban 5 milligrams by mouth twice daily.",
                5.0,
            ),
        ):
            ab = run_ab_passage_benchmark(bridge, [{"id": "p1", "text": "Take apixaban 5 mg PO BID."}])
        self.assertTrue(all(k is None for k in stt_kw_seen))
        self.assertIn("rxvoice_pass1_passed", ab[0])
        self.assertIn("raw_cache_hit", ab[0])
        self.assertIn("rxvoice_cache_hit", ab[0])

        # 3. Pre-perturbation PCM hash detects duplicate sources even under different noise seeds
        noisy1 = apply_telephony_noise_wav(good, seed=1)
        noisy2 = apply_telephony_noise_wav(good, seed=2)
        self.assertNotEqual(noisy1, noisy2)
        base_hash = pcm_sha256(good)
        rel = summarize_eval_reliability([
            {
                "case_id": "c1",
                "eval_modality": "synthetic_tts_perturbed_8khz_awgn",
                "source_pcm_sha256": base_hash,
                "cache_flags": {"caller_tts": False, "caller_stt": False, "agent_tts": False, "agent_stt": False},
                "hard_gate_passed": True,
            },
            {
                "case_id": "c1",
                "eval_modality": "synthetic_tts_perturbed_8khz_awgn",
                "source_pcm_sha256": base_hash,
                "cache_flags": {"caller_tts": False, "caller_stt": False, "agent_tts": True, "agent_stt": False},
                "hard_gate_passed": True,
            },
        ])
        self.assertEqual(rel["c1"]["duplicate_source_trials"], 1)
        self.assertEqual(rel["c1"]["cached_trials"], 1)
        self.assertFalse(rel["c1"]["independence_valid"])
        self.assertEqual(rel["c1"]["trial_independence_label"], "repeat_pass_pow_k")

        # 4. classify_recorded_human_telephony rejects silence/non-human
        self.assertFalse(classify_recorded_human_telephony(good, "synthetic_tts"))
        self.assertFalse(classify_recorded_human_telephony(_sine_wav(1.0, amp=0), "human_capture"))
        self.assertTrue(classify_recorded_human_telephony(good, "human_capture"))

        # 5. L3 estimate_eval_budget + resource-level _voice_catalog cache + InMemory/SQLite CallBudget
        est = estimate_eval_budget(
            [EvalCase("c1", "P-101", "Refill apixaban 5 mg", "refill_confirmed", [], "desc")]
        )
        self.assertEqual(est["tts_calls"], 3)
        self.assertEqual(est["stt_calls"], 3)
        self.assertEqual(est["catalog_calls"], 1)

        mem_budget = InMemoryCallBudget(max_tts_calls=1, max_stt_calls=1, max_catalog_calls=1)
        b_cat = GradiumBridge(api_key="dummy", kg=self.kg, budget=mem_budget)
        self.addCleanup(b_cat.close)
        fake_resp = MagicMock()
        fake_resp.json.return_value = [
            {"uid": "v0", "language": "en"},
            {"uid": "v1", "language": "en"},
        ]
        fake_resp.raise_for_status = MagicMock()
        with patch("rxvoice.gradium_bridge.requests.get", return_value=fake_resp) as mock_get:
            self.assertEqual(b_cat.pick_voice(index=0)["uid"], "v0")
            self.assertEqual(b_cat.pick_voice(index=1)["uid"], "v1")
            self.assertEqual(mock_get.call_count, 1)

        with tempfile.TemporaryDirectory() as tmp:
            sq_budget = SQLiteCallBudget(Path(tmp) / "budget.db", max_tts_calls=1)
            sq_budget.reserve(tts_calls=1, tts_chars=10)
            with self.assertRaises(BudgetExceededError):
                sq_budget.reserve(tts_calls=1, tts_chars=10)

    def test_live_gradium_protocol_normalizer_and_verifier_regressions(self) -> None:
        # 1. REST TTS 0x7FFFFFFF placeholder header patching + CallBudget + Pass-1 verification
        good = _sine_wav(1.5)
        unpatched = bytearray(good)
        unpatched[4:8] = struct.pack("<I", 0x7FFFFFFF)
        d_pos = bytes(unpatched).find(b"data", 12)
        unpatched[d_pos + 4 : d_pos + 8] = struct.pack("<I", 0x7FFFFFFF)

        budget = InMemoryCallBudget(max_tts_calls=1, max_stt_calls=1, max_stt_audio_sec=10.0)
        bridge = GradiumBridge(api_key="dummy-key", kg=self.kg, budget=budget)
        self.addCleanup(bridge.close)

        fake_post_resp = MagicMock()
        fake_post_resp.content = bytes(unpatched)
        fake_post_resp.headers = {"X-Gradium-Session-Id": "sess-1"}
        fake_post_resp.raise_for_status = MagicMock()

        with patch("rxvoice.gradium_bridge.requests.post", return_value=fake_post_resp) as mock_post, patch.object(
            bridge,
            "stt_wav",
            return_value=("Confirmed prescription R X 4 0 9 2 for apixaban 5 milligrams.", 12.0),
        ):
            res = bridge.speak_and_verify(
                "Confirmed prescription RX-4092 for apixaban 5 mg.",
                critical_tokens=["RX-4092", "apixaban", "5 mg"],
                voice_id="voice-1",
            )
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(res.retry_count, 0)
        self.assertEqual(res.verification_status, "verified")
        self.assertTrue(res.layer4_passed)
        self.assertAlmostEqual(res.duration_sec, 1.5, places=2)
        self.assertTrue(_check_pcm_integrity(res.wav_bytes, res.spoken_text)[0])
        # Genuine truncation with finite header must NOT be masked by _patch_wav_header
        self.assertEqual(_check_pcm_integrity(_patch_wav_header(good[:-200]), "Confirmed."), (False, "truncated_pcm_buffer"))

        # 2. Dotted Latin SIG abbreviations expand cleanly (and P.O. Box stays intact)
        norm = ClinicalNormalizer(kg=self.kg)
        self.assertEqual(
            norm.normalize("Take 1 tablet p.o. b.i.d. p.r.n."),
            "Take 1 tablet by mouth twice daily as needed",
        )
        self.assertEqual(
            normalize_clinical_sig("Take 1 tablet p.o. b.i.d. p.r.n.", normalizer=norm),
            "Take 1 tablet by mouth twice daily as needed",
        )
        self.assertEqual(norm.normalize("Mail to P.O. Box 123."), "Mail to P.O. Box 123.")
        self.assertEqual(norm.normalize("Give 10 mg i.v. t.i.d. a.c."), "Give 10 milligrams intravenous three times daily before meals")

        # 3. Hyphenated combo drugs: de-hyphenation + full-component phonetic retry + STT drift
        self.assertEqual(
            norm.normalize("losartan-hydrochlorothiazide 50 mg/12.5 mg"),
            "losartan hydrochlorothiazide 50 milligrams and 12 point five milligrams",
        )
        self.assertEqual(
            norm.normalize("amoxicillin-clavulanate 875 mg/125 mg"),
            "amoxicillin clavulanate 875 milligrams and 125 milligrams",
        )
        retry_losartan = norm.normalize(
            "losartan-hydrochlorothiazide 50 mg/12.5 mg",
            use_phonetics=True,
            phonetic_targets=["losartan-hydrochlorothiazide"],
        )
        self.assertIn("loh-sar-tan", retry_losartan)
        self.assertIn("hy-dro-klor-oh-thy-uh-zide", retry_losartan)
        self.assertNotIn("losartan-", retry_losartan.lower())

        for exp_s, rt_s, crit in (
            (
                "Refilled losartan hydrochlorothiazide 50 milligrams and 12 point 5 milligrams.",
                "Refilled losartan dash hydrochlorotheazide 50 milligrams and 12 point 5 milligrams.",
                ["losartan-hydrochlorothiazide", "50 mg/12.5 mg"],
            ),
            (
                "Refilled losartan hydrochlorothiazide.",
                "Refilled losartin dash hydrochlorotheazide.",
                ["losartan-hydrochlorothiazide"],
            ),
            (
                "Refilled amoxicillin clavulanate 875 milligrams and 125 milligrams.",
                "Refilled amoxicillin clovulinate 875 milligrams and 125 milligrams.",
                ["amoxicillin-clavulanate", "875 mg/125 mg"],
            ),
            (
                "Refilled amoxicillin clavulanate.",
                "Refilled amoxicillin clavulunate.",
                ["amoxicillin-clavulanate"],
            ),
        ):
            ok_cb, issues_cb = verify_readback(exp_s, rt_s, kg=self.kg, critical_tokens=crit)
            self.assertTrue(ok_cb, f"Expected combo pass for {rt_s!r}, got {issues_cb}")
        self.assertFalse(
            verify_readback(
                "Refilled amoxicillin clavulanate.",
                "Refilled amoxicillin ibuprofen.",
                kg=self.kg,
                critical_tokens=["amoxicillin-clavulanate"],
            )[0]
        )

        # 4. Numeric & compound ordinal date parsing ("January 15th, 2027" -> 2027-01-15)
        for spoken_dt in (
            "Eligible on January 15th, 2027.",
            "Eligible on January fifteenth, 2027.",
            "Eligible on January 1st, 2027.",
            "Eligible on January 2nd, 2027.",
            "Eligible on January 3rd, 2027.",
        ):
            dt_tokens = [t for t in canonicalize_speech_stream(spoken_dt, kg=self.kg) if t.kind == "DATE"]
            self.assertEqual(len(dt_tokens), 1, f"Failed date parse on {spoken_dt!r}")
        self.assertTrue(
            verify_readback(
                "Eligible on January 15, 2027.",
                "Eligible on January 15th, 2027.",
                kg=self.kg,
                critical_tokens=["01/15/2027", "2027-01-15"],
            )[0]
        )
        self.assertEqual(
            [t for t in canonicalize_speech_stream("January twenty-first, 2027.", kg=self.kg) if t.kind == "DATE"],
            [SpeechToken("DATE", (2027, 1, 21))],
        )

        # 5. Acoustic drift on OOV/non-LASA/LASA drugs & caller Rx-ID 'R X dash 4092' / 'Eliquis'->'Aliquis'
        self.assertTrue(
            verify_readback(
                "Refilled empagliflozin 10 milligrams.",
                "Refilled empigloflozin 10 milligrams.",
                kg=self.kg,
                critical_tokens=["empagliflozin"],
            )[0]
        )
        self.assertTrue(
            verify_readback(
                "Refilled apixaban 5 milligrams.",
                "Refilled a Pixaban 5 milligrams.",
                kg=self.kg,
                critical_tokens=["apixaban"],
            )[0]
        )
        # Pass 1 LASA drift hydralazine -> hydrolyzine MUST reject; Pass 2 hydraluzine/hydroxazine MUST pass
        self.assertFalse(
            verify_readback(
                "Please confirm whether you mean hydralazine or hydroxyzine.",
                "Please confirm whether you mean hydrolyzine or hydroxazine.",
                kg=self.kg,
                critical_tokens=["hydralazine", "hydroxyzine"],
            )[0]
        )
        self.assertTrue(
            verify_readback(
                "Please confirm whether you mean hydralazine or hydroxyzine.",
                "Please confirm whether you mean hydraluzine or hydroxazine.",
                kg=self.kg,
                critical_tokens=["hydralazine", "hydroxyzine"],
            )[0]
        )
        self.assertFalse(
            verify_readback(
                "Refilled hydralazine.",
                "Refilled hydroxyzine.",
                kg=self.kg,
                critical_tokens=["hydralazine"],
            )[0]
        )
        # Caller STT verification: Eliquis -> Aliquis and R X dash 4092
        self.assertTrue(
            verify_caller_stt(
                "Refill my Eliquis 5 mg, prescription RX-4092.",
                "Refill my Aliquis 5 milligrams, prescription R X dash 4092.",
                kg=self.kg,
            )[0]
        )

    def test_speech_stream_initialisms_titles_phones_temps_and_phonetic_combo_retries(self) -> None:
        norm = ClinicalNormalizer(kg=self.kg)

        # 1. Positive spaced/dotted/joined clinical & time initialism equivalences
        for exp, rt in (
            ("Next I N R check.", "Next INR check."),
            ("Next I N R check.", "Next i.n.r. check."),
            ("D E A number FO1234563.", "DEA number FO1234563."),
            ("D E A number FO1234563.", "d.e.a. number FO1234563."),
            ("Prescriber M D and M B B S.", "Prescriber MD and MBBS."),
            ("Prescriber M D and M B B S.", "Prescriber m.d. and m.b.b.s."),
            ("Take at 8 A M.", "Take at 8 AM."),
            ("Take at 8 A M.", "Take at 8 a.m."),
            ("Take at 8 P M.", "Take at 8 p.m."),
            ("Take at 8:30 A M.", "Take at 8:30 a.m."),
            ("Avoid NSAIDs.", "Avoid N-SAIDs."),
            ("Avoid NSAIDs.", "Avoid N S A I D s."),
            ("Doctor S. Smith.", "Dr. S. Smith."),
            ("Refill metformin, Doctor Smith prescribed.", "Refill metformin, Dr. Smith prescribed."),
            ("Call 4 1 5, 5 5 5, 0 1 4 2.", "Call 415.555.0142."),
            ("Call 1, 4 1 5, 5 5 5, 0 1 4 2.", "Call 1.415.555.0142."),
            ("Refill R X, 4, 0, 9, 2.", "Refill RX forty ninety two."),
            ("Refill M E D, 9, 0, 3, 4.", "Refill MED ninety thirty four."),
            ("Refill R X, 5, 1, 0, 1.", "Refill RX fifty one oh one."),
            ("Store below 77 degrees Fahrenheit.", "Store below 77°F."),
            ("Store below 77 degrees F.", "Store below 77°F."),
            ("Store above 36 degrees Celsius.", "Store above 36°C."),
            ("Store above 36 degrees C.", "Store above 36 degrees Celsius."),
        ):
            ok, issues = verify_readback(exp, rt, kg=self.kg)
            self.assertTrue(ok, f"Expected readback pass for {exp!r} <-> {rt!r}, got {issues}")

        # Exact token shapes for NSAIDs, dot-phone, pair-word Rx-ID, and temperatures
        self.assertEqual(canonicalize_speech_stream("N-SAIDs", kg=self.kg), [SpeechToken("ALLERGEN", "nsaid")])
        self.assertEqual(canonicalize_speech_stream("N S A I D s", kg=self.kg), [SpeechToken("ALLERGEN", "nsaid")])
        self.assertEqual(canonicalize_speech_stream("415.555.0142", kg=self.kg), [SpeechToken("PHONE", "4155550142")])
        self.assertEqual(canonicalize_speech_stream("RX forty ninety two", kg=self.kg), [SpeechToken("RX_ID", ("rx", "4092"))])
        self.assertEqual(canonicalize_speech_stream("MED ninety thirty four", kg=self.kg), [SpeechToken("RX_ID", ("med", "9034"))])
        self.assertEqual(canonicalize_speech_stream("RX fifty one oh one", kg=self.kg), [SpeechToken("RX_ID", ("rx", "5101"))])
        self.assertEqual(
            canonicalize_speech_stream("77°F", kg=self.kg),
            [
                SpeechToken("NUMBER", Fraction(77)),
                SpeechToken("WORD", "degrees"),
                SpeechToken("WORD", "fahrenheit"),
            ],
        )
        self.assertEqual(
            canonicalize_speech_stream("36°C", kg=self.kg),
            [
                SpeechToken("NUMBER", Fraction(36)),
                SpeechToken("WORD", "degrees"),
                SpeechToken("WORD", "celsius"),
            ],
        )

        # 2. Context guard: ordinary English phrases must NEVER be mis-collapsed
        self.assertEqual(
            canonicalize_speech_stream("I am", kg=self.kg),
            [SpeechToken("WORD", "i"), SpeechToken("WORD", "am")],
        )
        self.assertEqual(
            canonicalize_speech_stream("a medication in a day", kg=self.kg),
            [
                SpeechToken("WORD", "a"),
                SpeechToken("WORD", "medication"),
                SpeechToken("WORD", "in"),
                SpeechToken("WORD", "a"),
                SpeechToken("WORD", "day"),
            ],
        )
        # "med two hundred fifty milligrams" must NOT turn into MED-250
        med_prose = canonicalize_speech_stream("Take my med two hundred fifty milligrams", kg=self.kg)
        self.assertFalse(any(t.kind == "RX_ID" for t in med_prose), f"Unexpected RX_ID in {med_prose}")

        # 3. Phonetic-retry combination drug canonicalization & speak_and_verify() round-trips
        retry_amox = norm.normalize(
            "Refilled amoxicillin-clavulanate 875 mg/125 mg.",
            use_phonetics=True,
            phonetic_targets=["amoxicillin-clavulanate"],
        )
        self.assertTrue(
            verify_readback(
                retry_amox,
                "Refilled amoxicillin clavulanate 875 milligrams and 125 milligrams.",
                kg=self.kg,
                critical_tokens=["amoxicillin-clavulanate", "875 mg/125 mg"],
            )[0]
        )
        retry_losartan = norm.normalize(
            "Refilled losartan-hydrochlorothiazide 50 mg/12.5 mg.",
            use_phonetics=True,
            phonetic_targets=["losartan-hydrochlorothiazide"],
        )
        self.assertTrue(
            verify_readback(
                retry_losartan,
                "Refilled losartan hydrochlorothiazide 50 milligrams and 12 point 5 milligrams.",
                kg=self.kg,
                critical_tokens=["losartan-hydrochlorothiazide", "50 mg/12.5 mg"],
            )[0]
        )

        # Full speak_and_verify() phonetic retry on both combo drugs with mocked TTS/STT
        good_wav = _sine_wav(2.0)
        for raw_msg, crit_toks, pass1_bad_stt, pass2_good_stt in (
            (
                "Refilled amoxicillin-clavulanate 875 mg/125 mg.",
                ["amoxicillin-clavulanate", "875 mg/125 mg"],
                "Refilled amoxicillin clavinet 875 milligrams and 125 milligrams.",
                "Refilled amoxicillin clavulanate 875 milligrams and 125 milligrams.",
            ),
            (
                "Refilled losartan-hydrochlorothiazide 50 mg/12.5 mg.",
                ["losartan-hydrochlorothiazide", "50 mg/12.5 mg"],
                "Refilled losartan hydroxyzine 50 milligrams and 12 point 5 milligrams.",
                "Refilled losartan hydrochlorothiazide 50 milligrams and 12 point 5 milligrams.",
            ),
        ):
            bridge = GradiumBridge(api_key="dummy-key", kg=self.kg)
            self.addCleanup(bridge.close)
            stt_iter = iter([pass1_bad_stt, pass2_good_stt])
            with patch.object(bridge, "tts_wav", return_value=(good_wav, 8.0)), patch.object(
                bridge, "stt_wav", side_effect=lambda wav, **kw: (next(stt_iter), 5.0)
            ):
                res = bridge.speak_and_verify(raw_msg, critical_tokens=crit_toks)
            self.assertTrue(res.layer4_passed, f"Combo phonetic retry failed for {raw_msg!r}")
            self.assertTrue(res.retried_with_phonetics)
            self.assertEqual(res.retry_count, 1)

        # 4. Simulated realistic Gradium STT on all 4 _DEFAULT_AB_PASSAGES
        sim_stt_by_id = {
            "rx-ab-01": "Prescription: Amoxicillin clavulanate 875 milligrams and 125 milligrams by mouth twice daily for 7 days.",
            "rx-ab-02": "Take apixaban 5 milligrams by mouth twice daily, prescription RX forty ninety two.",
            "rx-ab-03": "Metformin extended release 500 milligrams by mouth every night at bedtime. Next INR check December 12, 2026.",
            "rx-ab-04": "Levothyroxine 50 micrograms by mouth every morning before meals. Call 415.555.0142.",
        }
        bridge_ab = GradiumBridge(api_key="dummy-key", kg=self.kg)
        self.addCleanup(bridge_ab.close)
        for passage in _DEFAULT_AB_PASSAGES:
            pid = passage["id"]
            tokens = _extract_passage_critical_tokens(passage["text"], norm)
            spoken_p = norm.normalize(passage["text"])
            ok_p, issues_p = verify_readback(
                spoken_p, sim_stt_by_id[pid], kg=self.kg, critical_tokens=tokens
            )
            self.assertTrue(ok_p, f"Passage {pid} failed realistic STT readback: {issues_p}")

        # 5. Adversarial negatives (MUST REJECT)
        self.assertFalse(verify_readback("Store below 77°F.", "Store below 77°C.", kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Store below 77°C and 25°F.", ["77°F"], kg=self.kg)[0])
        self.assertFalse(verify_readback("Take 0.5 mg/mL.", "Take 5 mg/mL.", kg=self.kg)[0])
        self.assertFalse(check_critical_tokens("Take 5 milligrams per milliliter.", ["0.5 mg/mL"], kg=self.kg)[0])
        self.assertFalse(verify_readback("RX forty ninety two.", "RX forty ninety three.", kg=self.kg)[0])
        self.assertFalse(verify_readback("Refilled hydralazine.", "Refilled hydroxyzine.", kg=self.kg)[0])
        self.assertFalse(verify_readback("Refilled oxycodone.", "Refilled oxycodone ER.", kg=self.kg)[0])
        self.assertFalse(verify_readback("Take at 8 A M.", "Take at 8 P M.", kg=self.kg)[0])
        self.assertFalse(verify_readback("Take at 8 A M.", "Take at 8.", kg=self.kg)[0])
        self.assertFalse(verify_readback("Do not take ibuprofen.", "Take ibuprofen.", kg=self.kg)[0])
        self.assertFalse(verify_readback("Take ibuprofen.", "Do not take ibuprofen.", kg=self.kg)[0])


if __name__ == "__main__":
    unittest.main()
