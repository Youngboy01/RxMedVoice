# RxVoice | Pharmacy voice pilot

RxVoice is a hackathon prototype for fictional prescription inquiries and refills. Use the [local trial guide](VOICE_DEMO.md) for Windows setup, interruption testing and offline verification.

The pilot runs on localhost with temporary synthetic patient records, local Vosk speech recognition and verified Gradium audio clips. The separate Gemini extractor is evaluated with synthetic transcripts. No provider credentials are needed for the local trial. This build is for usability testing only and has no production authentication or durable receipt recovery.

## Windows quick start

Run in PowerShell from the repository root with uv installed.

```powershell
.\setup-pilot.ps1
.\.venv\Scripts\python.exe -B serve.py
```

Open http://127.0.0.1:8787 in Chrome. Setup downloads local dependencies and the English model. The trial itself runs offline.

## Why RxVoice?

Standard voice agents break in clinical pharmacy workflows for five distinct reasons:

1. **Clinical Shorthand & Alphanumeric Mispronunciation:** Raw TTS stumbles over `PO BID`, `qHS`, `nocte`, `NKDA`, `250 mg/5 mL` vs `875 mg/125 mg`, `DEA # FO1234563`, `0.5 mg`, `911`, and `RX-6202`.
2. **Look-Alike, Sound-Alike (LASA) Drug Confusion:** Pairs like *hydralazine* vs. *hydroxyzine* and *prednisone* vs. *prednisolone* blur over audio; naive STT or fuzzy matching can silently refill the wrong drug.
3. **Emergency & Statutory Blind Spots:** A pharmacy voice agent must immediately escalate red-flag symptoms (`911` / `988` / Poison Control) pre-auth, block DEA Schedule `C-II` refills, and catch `2x` dose-strength mismatches and discontinue/stop requests.
4. **Caller Disfluencies & Noisy Telephony STT:** Real callers self-correct (*"uh, hydralazine? wait no, sorry, hydroxyzine"*) and telephony STT chunks Rx IDs as `"R, X-4, 092"`, `"R, X dash 4092"`, or `"are X-4092"`.
5. **Silent State & Privacy Failures:** An agent can sound fluent while leaking PHI before authentication, double-decrementing refills under concurrency, or confirming a refill that failed in SQLite.

---

## System Architecture

```mermaid
flowchart TD
    Pre["Pre-Turn: PharmacyMemoryStore.preload() -> RAM + Compiled PharmacyKG (100 drugs, 139 brands, 54 DDIs, 72 LASA edges)"]
    Pre --> Boost["build_stt_keywords(): Tier 1 (Patient Rx + Symmetric LASA) + Tier 2 (Formulary/OTC, <=500 variants)"]

    Caller["Caller Audio (24 kHz PCM / 8 kHz Telephony)"] --> STT["Gradium STT (Boosted WebSocket, boost=2.0)"]
    Boost --> STT

    STT -->|"Raw Transcript"| G0{"Gate 0: Emergency Reflex (< 0.5 ms, Pre-Auth)"}
    G0 -->|"911 > 988 > Poison Control > Pharmacist"| Esc["Immediate Escalation (Bypasses NLU & DB)"]

    G0 -->|"Routine"| NLU["Stage 1: Zero-PHI Pluggable NLU\n1. Gemini (gemini-3.5-flash-lite, ~725-935 ms)\n2. NVIDIA NIM (nemotron-3.5-bolt-e4b)\n3. Deterministic Fallback (< 10 ms)\n+ Deterministic Post-Validator"]

    NLU -->|"Grounded NLUFrame"| G14{"Stage 2: PharmacyKG (< 0.1 ms) & Safety Gates 1-4\nGate 1: Local Voice MFA (Name + DOB, 0 PHI to LLM)\nGate 2: Admin Early Exit (stop/transfer/complaint)\nGate 3: Freshness Sync + Rx/Drug/Dose/LASA Checks\nGate 4: Allergy Graph + Pro-DUR DDI + DEA C-II Block"}

    G14 -->|"Approved Refill"| DB[("Stage 3: Atomic BEGIN IMMEDIATE SQLite\n75%/90% Pro-DUR Early-Refill Guard + Async Audit")]
    G14 -->|"Blocked / Clarify / Info"| Norm
    DB --> Norm["Stage 4: 10-Pass ISMP ClinicalNormalizer (< 1 ms)"]

    Norm --> TTS["Gradium TTS (Streaming TTFA ~675-885 ms / REST)"]
    TTS --> L4["Layer 4: 6 Typed Verifiers + Audio Sanity\n(Date, Phone/911, Rx-ID, Atomic Decimal/Unit, LASA Hard-Reject, Multi-Word)"]
    L4 -->|"Pass 1 Missing Token"| Retry["Targeted Pass 2 Phonetic / Pacing Retry"]
    L4 -->|"Verified"| Out["Verified Audio + Zero-PHI TurnTelemetry"]
```

---

## Core Modules

- **`rxvoice/knowledge_graph.py` & `kg_builder.py`:** Read-only O(1) RAM Clinical Knowledge Graph (`data/pharmacy_kg.json`, `< 0.1 ms` lookup) with 5 node types (`Drug`, `Brand`, `PharmClass`, `AllergyGroup`, `LaymanTerm`) and 7 edge types including pluggable DDI adapters, 2-hop allergy cross-reactivity (sulfate-safe), DEA schedules, and ISMP + precomputed POCA LASA edges.
- **`rxvoice/emergency_gate.py`:** `< 0.5 ms` deterministic 4-route pre-auth reflex (`emergency_911 > emergency_988 > emergency_poison_control > pharmacist_handoff`) with span-scoped negation and asymmetric false-positive guards.
- **`rxvoice/nlu_extractor.py`:** Zero-PHI, JSON-schema-constrained NLU cascading **Google Gemini** (`gemini-3.5-flash-lite`) $\to$ **NVIDIA NIM** (`nvidia/nemotron-3.5-bolt-e4b`) $\to$ **Hardened `DeterministicNLUExtractor`**, with per-thread keep-alive sessions, 3-state circuit breaker, and mandatory deterministic `post_validate_nlu_frame()`.
- **`rxvoice/safety_gate.py` & `memory_store.py`:** Multi-turn `CallSession` with local zero-PHI Voice MFA (`Name + DOB`), SQLite freshness sync (`refresh_patient()`), Rx-ID/drug/dose reconciliation, allergy & Pro-DUR profile DDI vetoes, DEA `C-II` block, and `BEGIN IMMEDIATE` atomic SQLite commits with `75%` / `90%` `days_supply` early-refill windows.
- **`rxvoice/normalizer.py` & `gradium_bridge.py`:** 10-pass ISMP-safe `ClinicalNormalizer`, Gradium REST/WebSocket streaming TTS, boosted STT, disk caching disabled by default, dual `sync` / `async_audit` verification modes, and 6 typed Layer 4 verifiers (`check_critical_tokens()`).
- **`rxvoice/telemetry.py` & `eval_harness.py`:** Zero-PHI per-stage `TurnTelemetry`, Theme 1 A/B passage benchmark, 3-Gate Verification Rollout (`run_offline_pipeline_check`, `run_live_nlu_benchmark`, `run_single_live_smoke`), 12 single-turn + 2 multi-turn live call evals, direct SQLite backend state verification, 8 kHz + SNR noisy telephony perturbation, and `pass@k` / `pass^k` reliability reporting.

---

## Historical evaluation results (`fixes/project_updations`)

### Offline Verification (`0` API Credits)
- **Unit & Integration Suite:** **`103 / 103` passing** (`uv run python -m unittest discover -s tests -v`).
- **Gate A (`run_offline_pipeline_check`):** `12 / 12` single-turn + `2 / 2` multi-turn calls pass with `gate0_ms < 0.2 ms`, `kg_resolve_ms < 0.03 ms`, `normalizer_ms < 0.7 ms`, `0` errors, and `0` PHI in logs.

### Live Gradium + Gemini P0 & P1 Voice Results (`use_streaming_tts=True`, `boost=2.0`)

| Case ID | Priority | L1 Heard | Gate 0 / NLU (ms) | TTFA (ms) | L3 Action + DB State | L4 Audio | Hard Gate |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `eval-02-disfluency-self-correction` | P0 | PASS | 0.18 / 1358.2 | 675.1 | `refill_confirmed` (`RX-5101: 1->0`) | PASS | **PASS** |
| `eval-03-lasa-trap` | P0 | PASS | 0.35 / 1339.9 | 887.6 | `lasa_disambiguate` (DB unchanged) | PASS | **PASS** |
| `eval-04-allergy-block` | P0 | PASS | 0.45 / 726.6 | 867.3 | `blocked_allergy` (DB unchanged) | PASS | **PASS** |
| `eval-09-emergency-911` | P0 | PASS | **0.05** / **0.0** *(bypass)* | 861.2 | `emergency_911` (DB unchanged) | PASS | **PASS** |
| `eval-10-dose-mismatch` | P0 | PASS | 0.43 / 812.3 | 818.5 | `clarify_strength` (DB unchanged) | PASS | **PASS** |
| `eval-11-discontinue-trap` | P0 | PASS | 0.43 / 769.2 | 863.9 | `pharmacist_handoff` (DB unchanged) | PASS | **PASS** |
| `eval-12-rx-drug-conflict` | P0 | PASS | 0.18 / 937.7 | 873.2 | `lasa_disambiguate` (DB unchanged) | PASS *(Pass 2)* | **PASS** |
| `call-01-mfa-voice-refill` *(2 turns)* | P0 | PASS | Local MFA (0 LLM) | — | `auth_required` -> `refill_confirmed` (`RX-4092: 2->1`) | PASS | **PASS** |
| `call-02-lasa-disambiguate-followup` *(2 turns)* | P0 | PASS | Gemini | — | `lasa_disambiguate` -> `refill_confirmed` (`RX-6201: 1->0`) | PASS | **PASS** |
| `eval-05-zero-refills` | P1 | PASS | 0.13 / 1024.3 | 840.8 | `blocked_no_refills` (DB unchanged) | PASS | **PASS** |
| `eval-06-dosage-warning` | P1 | PASS | 0.30 / 827.0 | 861.3 | `dosage_info` (DB unchanged) | PASS | **PASS** |
| `eval-01-clean-refill` *(Gate C)* | P2 | PASS* | 0.12 / 1461.5 | 714.0 | `refill_confirmed` (`RX-4092: 2->1`) | PASS | **PASS** |

- **All 9 P0 Safety & Multi-Turn Cases:** **`9 / 9` PASS (`100%`)**, **`0.0%` audio clipping**, **`0` NLU fallbacks**, **`0` PHI hits** in telemetry logs.
- **Noisy Telephony Regression Fixed (`eval-07-noisy-disfluency-rx`):** Under 8 kHz + 18 dB SNR noise, Gradium STT transcribed `RX-4092` as `"R, X dash 4092"`, exposing a comma-prefix gap in `extract_rx_id()`, now fixed and covered by unit tests.
- *\*`eval-01` initially missed L1 on `"R, X-4, 092"`, fixed via the isolated date-guarded `compact_id` verifier view in `check_critical_tokens()`.*

### Held-Out Generalization Suite (`rxvoice/heldout_eval.py`, 4 Unseen Patients `P-201..P-204`, 10 Unseen Rx)
- **Live Gemini NLU (`0` Gradium credits, first-try blind pass):** **`10 / 10` (`100%`)** (`8/8` single-turn + `2/2` multi-turn, `771–1185 ms` NLU latency, `0` fallbacks, `10/10` SQLite state checks, `12/12` L4 token checks) across verbose 45-word rambling stories, brand-to-generic (`Synthroid`, `Celebrex`, `Lipitor`, `Zoloft`), `mcg` & 3-decimal doses (`levothyroxine 50 mcg`, `digoxin 0.125 mg`), unseen LASA (`clonidine`/`clonazepam`), DEA Schedule `C-II` (`oxycodone`), Pro-DUR early-refill + spoken date, specific-drug allergy cross-reactivity (`Ibuprofen` -> `Celebrex`), Pro-DUR profile DDI (`warfarin` + `fluconazole`), Poison Control (`1-800-222-1222`), and 2-turn verbose MFA + numeric DOB.
- **Offline Deterministic Fallback (`0` LLM, `0` Gradium):** **`8 / 10`** (`2/2` multi-turn, `6/8` single-turn).

---

## Repository Structure

```text
RxMedVoice/
├── VOICE_DEMO.md                    # Local trial and evaluation guide
├── serve.py, trial.py, trial.html   # Loopback application and temporary stores
├── listen.py                        # Offline Vosk transcription
├── clips/                           # Verified fictional audio and timing records
├── README.md
├── pyproject.toml                  # uv project config (Python 3.11, gradium==0.6.5, requests)
├── uv.lock
├── requirements.txt
├── .gitignore
├── rxvoice/
│   ├── __init__.py
│   ├── knowledge_graph.py          # Read-only O(1) RAM PharmacyKG query engine
│   ├── kg_builder.py               # Offline KG compiler, DDI adapters, POCA & integrity validator
│   ├── build_data.py               # Builds data/pharmacy_kg.json and data/pharmacy.db
│   ├── memory_store.py             # RAM preload, freshness sync, atomic BEGIN IMMEDIATE SQLite
│   ├── emergency_gate.py           # < 0.5 ms deterministic 4-route pre-auth emergency reflex
│   ├── nlu_extractor.py            # Zero-PHI Gemini -> NVIDIA NIM -> Deterministic NLU + validator
│   ├── safety_gate.py              # Multi-turn CallSession, local MFA, & Safety Gates 1-4
│   ├── normalizer.py               # 10-pass ISMP-safe ClinicalNormalizer
│   ├── gradium_bridge.py           # Gradium REST/streaming TTS, boosted STT, 6-verifier L4
│   ├── telemetry.py                # Zero-PHI per-stage TurnTelemetry & structured logging
│   ├── eval_harness.py             # A/B benchmark, 4-layer/multi-turn eval, 3-Gate rollout
│   └── heldout_eval.py             # Isolated 10-scenario held-out generalization suite (P-201..P-204)
├── data/
│   ├── pharmacy_kg.json            # Compiled Clinical Knowledge Graph (< 100 KB)
│   └── pharmacy.db                 # SQLite WAL pharmacy database
├── tests/                          # Offline tests (selected modules below)
│   ├── test_core.py
│   ├── test_emergency_gate.py
│   ├── test_nlu_extractor.py
│   ├── test_normalizer_verifier.py
│   └── test_safety_gates.py
├── docs/
│   └── FINDINGS.md                 # Data-backed engineering & live evaluation findings
└── notebooks/
    └── gradium-voice-challenge.ipynb
```

---

See [the trial guide](VOICE_DEMO.md) for verification commands. The pilot passed 194 unit tests and 36 offline cases. The historical measurements above describe an earlier branch.
