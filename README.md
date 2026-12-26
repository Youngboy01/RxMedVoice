# RxVoice (v1 Prototype — Archived)

RxVoice is a prototype pharmacy triage and prescription refill voice agent using fictional patient records (`data/pharmacy.db`, `data/pharmacy_kg.json`). It is **not** intended for real patient data or medication dispensing.

> **Status:** Archived v1 prototype. This repository preserves the turn-based neuro-symbolic pharmacy prototype, local loopback voice pilot, clinical safety gates, and evaluation suites prior to a clean v2 redesign (new intent routing, full-duplex audio, and multi-speaker diarization).

---

## Current Architecture

RxVoice v1 is structured as a **single-caller, turn-based (half-duplex) pipeline** where natural language understanding is isolated behind deterministic clinical reflexes, a read-only in-RAM clinical knowledge graph, deterministic safety gates, atomic SQLite state transitions, and speech readback verification:

```text
Caller Speech (Gradium Streaming/REST STT or Local Vosk Loopback Pilot)
   │
   ▼
Gate 0: Deterministic Emergency & Human-Handoff Reflex (< 0.5 ms, raw transcript)
   │  Priority: emergency_911 > emergency_988 > emergency_poison_control > pharmacist_handoff
   ▼
Stage 1: Zero-PHI Pluggable NLU + Local Scope Policy
   │  Cascade: Google Gemini -> NVIDIA NIM -> Hardened DeterministicNLUExtractor
   │  Post-validation: span grounding + request_policy.assess_request()
   ▼
Stage 2: In-RAM Clinical KG (PharmacyKG) + Safety Gates & CallSession
   │  - Local Voice MFA (name + DOB) / session state & OfferToken confirmation
   │  - Drug/brand/LASA disambiguation, dose matching, allergy & DDI vetoes, DEA checks
   ▼
Stage 3: SQLite Persistence & Durable Request/Receipt State Machine (memory_store.py)
   │  - BEGIN IMMEDIATE OCC transactions, Pro-DUR early-refill checks, async audit worker
   │  - PendingRequestSink (supervised) vs. SyntheticFulfillment (demo/eval)
   ▼
Stage 4: Clinical Speech Output & Readback Verification
   │  - 10-pass ISMP ClinicalNormalizer -> Gradium TTS / PlaybackGate
   │  - Layer 4 STT round-trip critical-token & PCM signal verification + receipt recovery
```

---

## Repository & Module Map

### Core Package (`rxvoice/`)

| Module | Role |
| :--- | :--- |
| [`rxvoice/knowledge_graph.py`](rxvoice/knowledge_graph.py) | Lowest-dependency, read-only O(1) in-memory `PharmacyKG` engine (drugs, brands, ingredients, pharmacology classes, allergy groups, DDIs, ISMP/POCA LASA edges, DEA schedules, phonetic metadata). |
| [`rxvoice/kg_builder.py`](rxvoice/kg_builder.py) | Offline knowledge graph compiler, pluggable DDI adapters, POCA similarity precomputation, and graph validation. |
| [`rxvoice/build_data.py`](rxvoice/build_data.py) | Builds `data/pharmacy_kg.json` and initializes `data/pharmacy.db` (`102` drugs, `150` brands, `59` DDIs, `73` LASA edges in the bundled fictional dataset). |
| [`rxvoice/emergency_gate.py`](rxvoice/emergency_gate.py) | Pre-auth, zero-network Gate 0 reflex (`evaluate_emergency_gate`) with clause splitting, negation/history guards, overdose/ingestion heuristics, and strict escalation priority. |
| [`rxvoice/nlu_extractor.py`](rxvoice/nlu_extractor.py) | Cascading zero-PHI NLU extractor (`Gemini` $\rightarrow$ `NVIDIA NIM` $\rightarrow$ `DeterministicNLUExtractor`) with thread-local keep-alive sessions, circuit breaker, and deterministic post-validation. |
| [`rxvoice/request_policy.py`](rxvoice/request_policy.py) | Local speech restriction & scope parser (`assess_request`, `RequestScope`) detecting recipient mismatches, future scheduling requests, dose-change questions, and eligibility-only inquiries. |
| [`rxvoice/semantic.py`](rxvoice/semantic.py) | Compact JSON schema (`schema`, `PROMPT`, `unpack`) used for constrained semantic slot extraction in voice trials. |
| [`rxvoice/safety_gate.py`](rxvoice/safety_gate.py) | Clinical safety veto gates, `CallSession` multi-turn state & `OfferToken` confirmation binding, `record_delivery` / `recover_receipt`, fulfillment sinks (`PendingRequestSink`, `SyntheticFulfillment`), and `PharmacyVoiceGateway`. |
| [`rxvoice/memory_store.py`](rxvoice/memory_store.py) | Off-critical-path `PharmacyMemoryStore` RAM preloader, opaque call auth registry, single-snapshot OCC SQLite store, durable `refill_requests` state machine, and background audit worker. |
| [`rxvoice/normalizer.py`](rxvoice/normalizer.py) | `ClinicalNormalizer`: 10-pass ISMP-safe text normalization (markdown/unicode, `911`/`988`/phone numbers, dates, times, comma-paced Rx IDs, decimals, concentrations, units, fractions, SIGs, phonetics). |
| [`rxvoice/gradium_bridge.py`](rxvoice/gradium_bridge.py) | `VoiceTransport` protocol, `GradiumBridge` REST/WebSocket TTS & STT wrapper, `InMemoryCallBudget` / `SQLiteCallBudget`, `PlaybackGate` interruption/epoch tracking, and Layer 4 `check_critical_tokens` / PCM verification. |
| [`rxvoice/telemetry.py`](rxvoice/telemetry.py) | Zero-PHI per-stage latency (`TurnTelemetry`, `StageTimer`) and structured JSON logging. |
| [`rxvoice/eval_harness.py`](rxvoice/eval_harness.py) | A/B passage benchmark, 4-layer & multi-turn evaluation suites, 8 kHz telephony noise simulation, and `pass^k` / budget helpers. |
| [`rxvoice/heldout_eval.py`](rxvoice/heldout_eval.py) | Isolated 10-scenario held-out generalization suite (`P-201`–`P-204`, 10 unseen prescriptions). |
| [`rxvoice/submission.py`](rxvoice/submission.py) | Notebook/demo adapter (`IntentOnly`, `VoiceTurn`, `PharmacyDemo`, `local_alert`, `ContestBudget`). |

### Local Voice Pilot, Verification & Assets

- **Loopback Browser Pilot:** [`serve.py`](serve.py), [`trial.py`](trial.py), [`trial.html`](trial.html), [`listen.py`](listen.py), [`setup-pilot.ps1`](setup-pilot.ps1) — loopback-only (`127.0.0.1:8787`) HTTP server using per-trial temporary SQLite databases, local Vosk speech/digit recognition, `PlaybackGate` interruption/barge-in energy detection, and pre-verified synthetic Gradium clips in `clips/`. See [`VOICE_DEMO.md`](VOICE_DEMO.md) and [`AUDIO_SOURCES.md`](AUDIO_SOURCES.md).
- **Offline Evaluation & Tests:** [`measure.py`](measure.py) runs the offline 4-layer, multi-turn, and held-out suites without cloud credentials; `tests/` contains 16 unit/regression test modules (`225` tests) plus `tests/fixtures/dialogue_replays/`.
- **Findings & Notebooks:** [`docs/FINDINGS.md`](docs/FINDINGS.md), [`RxVoice_TensorTonic.ipynb`](RxVoice_TensorTonic.ipynb), [`notebooks/gradium-voice-challenge.ipynb`](notebooks/gradium-voice-challenge.ipynb).

---

## Key Design Invariants

- **Safety & State Separation:** External NLU models never receive patient PHI (names, DOBs, allergies, Rx history) and never mutate state directly. Refills require explicit confirmation bound to audio delivery (`OfferToken` + `PlaybackGate`).
- **Supervised Gateway (`PharmacyVoiceGateway`):** Enforces `require_auth=True`, `require_confirmation=True`, `PendingRequestSink` (queueing for pharmacist/PMS review rather than direct decrement), fail-closed fill history, explicit pharmacy IANA timezone, and `verify_mode="sync"` for clinical speech.
- **Readback Verification:** Generated speech is checked against critical clinical tokens (medication names, LASA margins, strengths/units, prescription IDs) before or alongside playback.

---

## Verification Commands

Run the deterministic unit suite (`0` cloud API credits):

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Run the offline evaluation harness (`0` cloud API credits):

```powershell
.\.venv\Scripts\python.exe -B measure.py
```

---

## Known Limitations (Why This Repo Is Archived)

- **Turn-based, half-duplex execution:** Speech generation, Layer 4 verification, and state updates are designed around discrete caller turns rather than full-duplex streaming audio and native barge-in.
- **Single-caller model:** Transcripts and session state do not model multi-speaker or multi-arm diarization.
- **Monolithic coupling:** Routing, clinical policy, and session orchestration are tightly coupled across large modules (`safety_gate.py`, `nlu_extractor.py`, `gradium_bridge.py`).
- **Pilot server limits:** `serve.py` processes requests serially over loopback with pre-recorded clips and synthetic patient data only.
