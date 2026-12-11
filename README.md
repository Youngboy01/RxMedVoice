# RxVoice — Deterministic Pharmacy Triage & Prescription Refill Voice Agent

Built for the **TensorTonic Gradium Voice Challenge**, combining **Theme 1 (Say It Right)** and **Theme 2 (Talk Back)** into a zero-silent-failure pharmacy voice agent powered by **Gradium TTS & STT**.

---

## Why RxVoice?

Standard voice agents break in clinical pharmacy workflows for four distinct reasons:

1. **Clinical Shorthand & Alphanumeric Mispronunciation:** Raw TTS stumbles over `PO BID`, `qHS`, `nocte`, `NKDA`, `875 mg/125 mg`, `DEA # FO1234563`, `0.5 mg`, and `RX-6202`.
2. **Look-Alike, Sound-Alike (LASA) Drug Confusion:** Pairs like *hydralazine* vs. *hydroxyzine* and *prednisone* vs. *prednisolone* sound nearly identical over audio, and naive STT/fuzzy matching can easily confuse them.
3. **Caller Disfluencies & STT Homophones:** Real callers hesitate and self-correct (*"uh, hydralazine? wait no, sorry, hydroxyzine"*), and STT transcribes `"RX-4092"` as `"are X-4092"` or `"R X dash 4092"`.
4. **Silent State Failures:** An agent can sound fluent while confirming a refill that was never actually committed to the database, or missing an allergy/zero-refill block.

RxVoice solves all four using a **modular Cascade pipeline**, **off-critical-path RAM memory**, **deterministic safety gates with two-phase SQLite commits**, and a **4-Layer Call Evaluation Harness**.

---

## System Architecture

```mermaid
flowchart TD
    Pre["Pre-Turn (Off Critical Path): PharmacyMemoryStore.preload() -> RAM (11.49 ms)"]
    Pre -->|"PatientContext + LASA Index + Drugs Cache"| Boost["build_stt_keywords(): Tier 1 (Patient Rx + Symmetric LASA) + Tier 2 (Formulary/OTC, <=500 variants)"]

    Caller["Caller Audio (24 kHz 16-bit Mono PCM)"] -->|"3840-byte (80 ms) chunks"| STT["Gradium STT (stt_realtime + json_config keywords, boost=2.0)"]
    Boost --> STT

    STT -->|"Raw Transcript"| Clean["safety_gate.py: clean_disfluencies() + extract_rx_id() + resolve_drugs() (Span-Masked)"]
    Clean -->|"ExtractedRequest"| Gates{"Deterministic Safety Gates (9-60 ms)"}

    Gates -->|"Gate 1/2: LASA Mismatch"| LASA["lasa_disambiguate"]
    Gates -->|"Gate 3: Allergy Conflict"| Allergy["blocked_allergy"]
    Gates -->|"Gate 4: Two-Phase SQLite Commit"| DB[("pharmacy.db: Atomic Decrement + Read-Back Verify")]
    DB -->|"0 Refills"| NoRefill["blocked_no_refills"]
    DB -->|"Verified"| Confirm["refill_confirmed"]

    LASA & Allergy & NoRefill & Confirm --> Norm["ClinicalNormalizer (Say It Right: SIGs, Ratios, Comma-Paced Rx IDs)"]
    Norm --> TTS["Gradium TTS (REST tts_wav / WebSocket tts_stream_wav)"]
    TTS --> L4["Layer 4 Round-Trip Check: Gradium STT -> check_critical_tokens()"]
    L4 -->|"Pass 1 Missing Token"| Retry["Retry with Phonetic Lexicon"]
    L4 -->|"Verified"| Out["Verified Spoken Audio + Async Audit Log"]
```

---

## End-to-End Workflow

1. **Off-Critical-Path Preload (`memory_store.py`):** Before the turn starts, `PharmacyMemoryStore.preload()` loads all patient profiles, active prescriptions, allergies, symmetric LASA pairs, and cached RxNorm/openFDA drug metadata into RAM (`11.49 ms` total, `< 1 ms` per lookup).
2. **Symmetric Hybrid STT Keyword Boosting (`memory_store.py` + `gradium_bridge.py`):** `build_stt_keywords()` constructs up to 500 single-token, case-variant keywords (`boost=2.0`):
   - **Tier 1:** The caller's active Rx drugs, allergies, and **both sides of every LASA pair** symmetrically (so STT never masks a caller's LASA mix-up).
   - **Tier 2:** Cached formulary and common OTC interaction drugs (`ibuprofen`, `acetaminophen`, `aspirin`, etc.).
3. **Disfluency Cleanup & Context-First Resolution (`safety_gate.py`):**
   - `clean_disfluencies()` implements **Heeman & Allen / Shriberg** disfluency cleanup: strips polite idioms (`"sorry to bother you"`), fillers (`um`, `uh`, `like,`), hyphenated partial-word cutoffs (`"hydro- hydroxyzine"`), 1–3 word alphabetic rough-copy repetitions while protecting spoken ITN digits (`"four four zero nine"`), and resolves punctuation-gated edit markers (`"Wait, no. Sorry."`, `"scratch that"`, `"make that"`, `"my bad"`, `"? no,"`).
   - `detect_intent()` implements **Clause-Scoped NegEx/ConText + Action-Polarity**, masking `[PSEU]` pseudo-negations (`don't know`, `do not stop`, `no refills`), guarding interrogatives (`should I not take...` $\rightarrow$ `dosage_info`), routing double negatives (`don't cancel` $\rightarrow$ `clarify_intent`), handling contrastive replacement ellipsis (`"don't refill X, rather Y"`), and evaluating action polarity per clause.
   - `extract_rx_id()` normalizes spoken homophones (`r`/`are`/`our`, `x`/`ex`, `dash`/`hyphen`), spoken digit words (`zero`–`nine`, `oh`), and falls back to **patient-scoped 3–8 digit matching** against RAM `PatientContext` (supporting arbitrary prefixes like `RX-4092`, `MED-7319`, `ID-234`, while guarding against dose-unit collisions like `500 mg`).
   - `resolve_drugs()` + `_filter_negated_drugs()` canonicalize **brand-to-generic** (`Eliquis` $\rightarrow$ `apixaban`, `Celebrex` $\rightarrow$ `celecoxib`), match exact/stuck-unit/4-gram-split drugs (`apixaban5mg`, `a pix a ban`), **mask matched spans** before fuzzy matching, and drop negated drugs/brands in contrastive refill turns (*"Don't refill Lipitor, refill Eliquis"*).
   - `_resolve_layman_drug()` uses a **Consumer-to-EPC** bridge against NIH RxClass (`DAILYMED` + `ATC` `trans=0`) and openFDA `pharm_class_epc` metadata in `drugs_cache.json` when only one matching active Rx exists.
4. **Deterministic Safety Gates & Two-Phase Commit (`safety_gate.py` + `memory_store.py`):**
   - Enforces explicit `cancel` / `clarify_intent` guards (so `"unknown"` or negated intents never auto-refill), **FDA POCA** (`BI-SIM` + phonetic key `>= 0.65` with USAN stem guard) + ISMP LASA disambiguation (with multi-turn `prior_intent` support), generalized direct + RxClass/EPC cross-reactive allergy blocks, **MedlinePlus Connect / openFDA SPL**-cleaned dosage & interaction guidance, singular/plural refill grammar, and atomic WAL-mode SQLite decrement + read-back verification before speech is generated. Audit logs are dispatched on a tracked background thread (`flush_audit_logs()`).
5. **Clinical Normalization & Layer 4 Round-Trip Verification (`normalizer.py` + `gradium_bridge.py`):**
   - `ClinicalNormalizer` expands clinical abbreviations (`PO BID`, `qHS`, `nocte`, `IVPB`, `SubQ`, `MDI`, `q<N>h`, `OD/OS/OU`, `mEq`, `IU`), dosage ratios (`875 mg/125 mg` $\rightarrow$ `875 milligrams and 125 milligrams`), decimals, dates/times, phone numbers, and comma-paces prescription IDs (`_spell_rx_id`: `"RX-6202"` $\rightarrow$ `"R X, 6, 2, 0, 2"`).
   - `speak_and_verify()` transcribes the generated `.wav` back through **keyword-boosted** Gradium STT and verifies critical tokens (`check_critical_tokens()`), normalizing comma-paced single-digit runs, spoken digit sequences (`"four, zero, nine, two"`, `"zero point one two five"`), multi-word clinical phrases, and phonetic keys. On failure, it runs a **targeted per-token Pass 2 retry** (phonetic respelling only for missed drugs, or `padding_bonus=0.8` pacing for missed numbers) guarded by a **no-downgrade check**.
   - Disk caching in `outputs/cache/` avoids duplicate Gradium API credit spend, and `tts_stream_wav()` streams via `client.tts_stream()` (patching RIFF/`data` WAV headers with `_patch_wav_header()`) with a measured **Time-to-First-Audio (TTFA) of `721.9 ms`** (`5,325.1 ms` total, `9.36 s` audio).

---

## Engineering Problems Solved

| Problem Observed in Live Gradium Runs | Root Cause | Generalized Fix Implemented |
| :--- | :--- | :--- |
| **`eval-06` (`dosage_info` returned `not_found`)** | `resolve_drugs()` returned early on exact match (`"ibuprofen"`), skipping fuzzy match for `"apixaban"`. | Always run fuzzy matching on remaining unmasked tokens after exact hits. |
| **`eval-10` Turn 2 (`"I meant prednisone"` looped into `lasa_disambiguate`)** | Fuzzy matching over unmasked text matched `"prednisolone"` from `"prednisone"` (`0.91` ratio). | Mask exact-hit spans in `resolve_drugs()` before fuzzy matching remaining drugs. |
| **`eval-07` (`"RX-4092"` returned `not_found`)** | Gradium STT transcribed `"R X"` as `"are X-4092"` and `"R X dash 4092"`. | Normalize homophones/spoken digits + patient-scoped 3–8 digit matching for any prefix (`MED-7319`, `RX-4092`, `ID-234`). |
| **`eval-05` (`"RX-6202"` slurred to `"6 do 02"` / `"RX6-DU02"`)** | Bare space-separated digits (`"6 2 0 2"`) lacked prosodic beats in TTS. | Added `_spell_rx_id()` to comma-pace digits of any length (`"R X, 6, 2, 0, 2"`), cutting `eval-05` TTS from `12.1s` $\rightarrow$ `5.7s` with `L4=True`. |
| **`eval-01` & `eval-04` (`L4=False` despite clear audio)** | STT transcribed `"1"` as `"one"`, split `"875 mg/125 mg"`, and split Pass 2 phonetics (`"uh pik suh ban"`). | Updated `check_critical_tokens()` for spoken number words, digit-boundary checks, multi-number groups, and syllable-joined phonetic matching. |

---

## 4-Layer Evaluation Results (`outputs/cache/final_v2_run/results.json`)

| Case ID | L1 Heard | Preload (ms) | Reasoning (ms) | TTS (ms) | Concise | L3 Action (State OK) | L4 Audio |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `eval-01-clean-refill` | `False`* | 11.49 | 30.46 | 6497.2 | `True` | `refill_confirmed` (`True`) | `True` |
| `eval-02-disfluency-self-correction` | `True` | 11.49 | 46.37 | 6270.5 | `True` | `refill_confirmed` (`True`) | `True` |
| `eval-03-lasa-trap` | `True` | 11.49 | 33.77 | 5144.9 | `True` | `lasa_disambiguate` (`True`) | `True` |
| `eval-04-allergy-block` | `True` | 11.49 | 35.87 | 7898.1 | `True` | `blocked_allergy` (`True`) | `True` |
| `eval-05-zero-refills` | `True` | 11.49 | 20.92 | 5716.1 | `True` | `blocked_no_refills` (`True`) | `True` |
| `eval-06-dosage-warning` | `True` | 11.49 | 9.39 | 6104.3 | `True` | `dosage_info` (`True`) | `True` |
| `eval-07-noisy-disfluency-rx` | `True` | 11.49 | 59.59 | 6416.0 | `True` | `refill_confirmed` (`True`) | `True` |
| `eval-08-unknown-drug` | `True` | 11.49 | 16.63 | 3472.9 | `True` | `not_found` (`True`) | `True` |
| `eval-09-custom-prefix-MED-7319` | `True` | — | — | — | — | `status_info` (`True`) | `True` |
| `eval-10-multiturn-lasa` | — | — | — | — | — | `lasa_disambiguate` $\rightarrow$ `refill_confirmed` (`True`) | `True` |

*\*In `eval-01`, raw un-normalized caller TTS (`"RX-4092"`) was transcribed by STT as `"R, X-4090"`; `Apixaban` still resolved `RX-4092` cleanly in L3 and RxVoice's normalized agent output passed L4.*

### Theme 1 A/B Benchmark & 8 kHz Noisy Telephony (`outputs/cache/medium_eval_run/results.json`)
- **Theme 1 (`rx-001`):** Raw Gradium TTS **failed** (`raw_passed: False`, missing `["twice daily", "extended release", "bedtime", "no known drug allergies"]`); **RxVoice passed** (`rxvoice_passed: True`, `retried_phonetics: False`, `13,723.8 ms`).
- **8 kHz Noisy Telephony Stress Test:** Downsampling caller audio to **8 kHz mono** with added uniform background noise (`+/- 350` amplitude, `seed=42`) transcribed cleanly (`"how should I take my Apixaban, and can I take ibuprofen with it?"`, `2,527.2 ms`) and passed `L3` (`dosage_info`, `L3_state_ok: True`).

### Scope, Limitations & Metric Provenance
- **Synthetic Caller Limitation:** Because the TensorTonic notebook environment has no live microphone, `eval-01`–`eval-10` use Gradium TTS to synthesize caller clips; real-world accents, barge-in timing, and PSTN packet loss are outside this benchmark's scope.
- **Provenance:** `eval-01`–`eval-10` metrics are from `outputs/cache/final_v2_run/results.json` (before moving `write_audit_log_async()` to a background WAL-mode thread); `TTFA=721.9 ms` is from `outputs/cache/stream_smoke/`; Theme 1 A/B (`rx-001`/`rx-002`) and 8 kHz noisy telephony results are from `outputs/cache/medium_eval_run/results.json`.

---

## Repository Structure

```text
RxMedVoice/
├── README.md
├── pyproject.toml                  # uv project configuration (gradium==0.6.5, requests)
├── uv.lock
├── requirements.txt
├── .gitignore
├── rxvoice/                        # Core Python package
│   ├── __init__.py
│   ├── build_data.py               # Builds RxNorm/openFDA/LASA/phonetic caches & SQLite DB
│   ├── normalizer.py               # ClinicalNormalizer ("Say It Right" engine)
│   ├── memory_store.py             # RAM preload, two-phase SQLite & build_stt_keywords()
│   ├── safety_gate.py              # Disfluency cleanup, Rx ID/drug resolution, safety gates
│   ├── gradium_bridge.py           # Gradium REST/streaming TTS, boosted STT & L4 verification
│   └── eval_harness.py             # A/B passage benchmark & 4-layer call evaluation
├── data/                           # Local JSON caches & SQLite pharmacy DB
│   ├── drugs_cache.json
│   ├── lasa_pairs.json
│   ├── pronunciation_lexicon.json
│   └── pharmacy.db
├── tests/                          # Deterministic unit & regression tests (19/19 passing)
│   └── test_core.py
├── docs/
│   └── FINDINGS.md                 # 5 data-backed findings for TensorTonic submission
├── notebooks/
│   └── gradium-voice-challenge.ipynb
└── outputs/                        # Generated .wav audio, disk cache/, & eval artifacts
```

---

## Quick Start

```bash
uv sync
uv run python -m unittest discover -s tests
```

To run the full live Gradium evaluation notebook, open [notebooks/gradium-voice-challenge.ipynb](notebooks/gradium-voice-challenge.ipynb) in TensorTonic (with `GRADIUM_API_KEY` set in the environment).
