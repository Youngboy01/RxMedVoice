"""TensorTonic adapter. Only fictional data, in a fresh isolated pharmacy."""
from contextlib import closing
from dataclasses import dataclass
import math
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time

from .build_data import DATA_DIR, init_sqlite_db
from .gradium_bridge import BudgetExceededError, GradiumBridge, PlaybackGate
from .memory_store import PharmacyMemoryStore
from .nlu_extractor import HybridNLUExtractor, NeuralNLUExtractor
from .safety_gate import (CallSession, SyntheticFulfillment, process_caller_request,
                          record_delivery, recover_receipt)


EXAMPLES = DATA_DIR.parent / "examples"


def local_alert(decision):
    """Locally synthesized, content-bound accessibility backup. No cloud verification claim."""
    if not decision.action.startswith("emergency_"):
        return None
    try:
        manifest = json.loads((EXAMPLES / "speech.json").read_text(encoding="utf-8"))
        for name, entry in manifest.items():
            if entry.get("text") == decision.response_text and re.fullmatch("[a-z0-9_]+", name):
                audio = (EXAMPLES / (name + ".wav")).read_bytes()
                if hashlib.sha256(audio).hexdigest() == entry["sha256"]:
                    return audio
    except (OSError, ValueError, KeyError):
        pass
    return None


class ContestBudget:
    """Same conservative reservations as live_gradium_probe. Never create a fresh ledger."""
    credit_ceiling = 15_000

    def __init__(self):
        self.path = Path.cwd().resolve() / ".agents" / ".gradium_5k_budget.db"
        if not self.path.is_file() or self.path.is_symlink():
            raise BudgetExceededError("Existing shared credit ledger unavailable. Use offline replay.")

    def reserve(self, *, tts_calls=0, stt_calls=0, catalog_calls=0, tts_chars=0, stt_audio_sec=0):
        cost = (max(30 * tts_calls, math.ceil(tts_chars * .45 * 1.25))
                + max(35 * stt_calls, math.ceil(stt_audio_sec * 10 * 1.25))
                + 5 * catalog_calls)
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            spent = db.execute("SELECT SUM(reserved_credits) FROM gradium_credit_ledger").fetchone()[0]
            if not spent or cost <= 0 or spent + cost > self.credit_ceiling:
                raise BudgetExceededError("Reservation refused. Check the cumulative contest ledger.")
            db.execute("INSERT INTO gradium_credit_ledger "
                       "(ts_utc,round_name,case_id,reserved_credits,status) VALUES (?,?,?,?,?)",
                       (time.time(), "submission", "voice", cost, "reserved"))


class IntentOnly(NeuralNLUExtractor):
    """Send only a bounded action vocabulary. Keep all slots and records local."""
    vocabulary = frozenset("""
        i me my mine please want need would like could can should will is it am do you
        to for on of how what when where many much left remaining any have get a the
        refill refills renew renewal request fill check status ready pickup pick up
        early eligible take taking use instructions dosage dose directions interaction
        with together and or stop cancel change instead no not never don't yes confirm
        pharmacist speak human help another again order tell about available
    """.split())

    def extract(self, raw_transcript, prior_intent=None, **kwargs):
        # Omit unknown words entirely. Caller identity, numbers and drug names stay local.
        words = re.findall(r"[a-z']+", raw_transcript.lower())
        safe = " ".join(w for w in words if w in self.vocabulary)
        if not safe or len(words) > 80:
            return None
        return super().extract(safe, prior_intent=None)


@dataclass
class VoiceTurn:
    transcript: str
    decision: object
    audio: bytes | None = None
    verification: str = "incomplete"
    readback: str = ""
    stt_ms: float = 0


class PharmacyDemo:
    def __init__(self, *, review_all=False, gemini_key="", nvidia_key=""):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        shutil.copyfile(DATA_DIR / "pharmacy_kg.json", base / "pharmacy_kg.json")
        init_sqlite_db(base / "pharmacy.db")
        self.store = PharmacyMemoryStore(data_dir=base)
        self.store.preload()
        self.policy = SyntheticFulfillment(review_all=review_all)
        self.nlu = HybridNLUExtractor(kg=self.store.kg, neural=IntentOnly(
            gemini_api_key=gemini_key, nvidia_api_key=nvidia_key))
        self.session = CallSession()
        self.patient = ""
        self.gate = PlaybackGate(self.session.call_id, self.session.incarnation_id)
        self.pending = None
        self.bridge = None

    def authenticate(self, patient, name, dob):
        if self.patient:
            raise ValueError("Start a new demo to change callers.")
        if not self.store.authenticate_call(self.session.call_id, patient, name, dob):
            return False
        self.patient = patient
        self.session.bound_patient_id = patient
        self.session.authenticated = True
        return True

    def snapshot(self):
        if not self.patient or not self.store.is_call_authorized(self.session.call_id, self.patient,
                                             self.store.get_patient(self.patient)):
            raise PermissionError("Verify the fictional caller first.")
        with closing(sqlite3.connect(self.store.db_path)) as db:
            return {
                "refills": dict(db.execute("SELECT rx_id, refills_remaining FROM prescriptions "
                                           "WHERE patient_id=? ORDER BY rx_id", (self.patient,))),
                "reviews": db.execute("SELECT rx_id, state FROM refill_requests WHERE patient_id=?",
                                      (self.patient,)).fetchall()
            }

    def enable_voice(self, api_key):
        if not api_key:
            raise ValueError("A Gradium key is required for live speech.")
        self.bridge = GradiumBridge(api_key=api_key, kg=self.store.kg, budget=ContestBudget())

    def acknowledge(self, turn, heard):
        if turn is not self.pending or self.pending is None:
            raise ValueError("Stale or missing delivery acknowledgement.")
        self.pending = None
        if heard is True:
            if turn.decision.offer_id:
                heard = self.gate.mark_completed(self.session.call_id, self.session.incarnation_id,
                                                 self.gate.generation)
        else:
            heard = False
            self.gate.interrupt()
        record_delivery(self.session, turn.decision, heard)

    def turn(self, text):
        if self.pending:
            self.acknowledge(self.pending, False)
        _, decision = process_caller_request(
            text, self.patient, self.store, session=self.session, require_auth=True,
            require_confirmation=True, nlu=self.nlu, playback_gate=self.gate, sink=self.policy)
        self.pending = VoiceTurn(text, decision)
        return self.pending

    def receipt(self):
        if self.pending:
            self.acknowledge(self.pending, False)
        decision = recover_receipt(self.session, self.patient, self.store)
        if not decision:
            raise ValueError("No interrupted receipt available.")
        self.pending = VoiceTurn("", decision)
        return self.pending

    def voice(self, wav):
        if self.bridge is None:
            raise RuntimeError("Enable live speech explicitly first.")
        if self.pending:
            self.acknowledge(self.pending, False)
        # Only generic formulary vocabulary, never chart-specific identifiers or counts.
        terms = self.store.kg.get_stt_boost_terms()
        keywords = list(dict.fromkeys(word for term in terms for word in term.split()
                                      if word.isalpha() and len(word) >= 4))
        transcript, ms = self.bridge.stt_wav(wav, keywords=keywords[:500], keyword_boost=2.0)
        result = self.turn(transcript)
        result.stt_ms = ms
        # No network wait once an emergency is detected.
        if result.decision.action.startswith("emergency_"):
            result.audio = local_alert(result.decision)
            result.verification = "local alert" if result.audio else "text only"
            return result
        try:
            speech = self.bridge.speak_and_verify(
                result.decision.response_text, critical_tokens=result.decision.critical_tokens,
                verify_mode="sync")
            result.verification = speech.verification_status
            result.readback = speech.roundtrip_transcript
            if speech.verification_status == "verified" and speech.wav_bytes:
                result.audio = speech.wav_bytes
        except Exception as exc:
            # Never repeat the business transaction because TTS failed.
            result.verification = type(exc).__name__
        if not result.audio:
            self.acknowledge(result, False)
        return result

    def close(self):
        self.store.close()
        self.temp.cleanup()
