# RxVoice — Pharmacy Triage & Prescription Refill Voice Agent

Built for the **TensorTonic Gradium Voice Challenge** (combining **Say It Right** and **Talk Back**).

## Architecture Highlights

1. **Clinical Normalization ("Say It Right"):** `ClinicalNormalizer` expands clinical shorthand (`PO BID`, `qHS`, `nocte`, `IVPB`, `SubQ`, `MDI`, `q<N>h`, `OD/OS/OU`), decimal doses, dates/times, phone numbers, and phonetic drug respellings.
2. **Off-Critical-Path Memory (`PharmacyMemoryStore`):** Preloads patient profiles, prescriptions, allergies, LASA pairs, and cached RxNorm/openFDA metadata into RAM (`< 1 ms` lookup), uses two-phase commit SQLite to prevent silent refill failures, and logs audits asynchronously post-turn.
3. **Hybrid Two-Tier Gradium STT Keyword Boosting (`build_stt_keywords`):**
   - **Tier 1 (Patient Context):** Active prescriptions, allergies, and **symmetric LASA pairs** (always boosts *both* sides of a LASA pair so STT never masks a caller's mix-up).
   - **Tier 2 (Global Formulary & OTC):** Cached formulary + common OTC interaction drugs (`ibuprofen`, `acetaminophen`, `aspirin`, etc.), split into single tokens with lowercase + Title-case variants up to Gradium's **500-variant** cap, with conservative `boost=2.0`.
   - **Tier 3 (Fallback):** Post-STT `resolve_drugs()` with exact + fuzzy unigram/bigram/trigram matching against `drugs_cache.json`.
4. **Gradium Streaming TTS & Disk Caching (`GradiumBridge`):**
   - `tts_stream_wav()` streams audio via `client.tts_stream()` and measures **Time-to-First-Audio (`ttfa_ms`)**.
   - `speak_and_verify()` performs Layer 4 round-trip STT verification on generated `.wav` audio, supporting syllable-joined phonetic matching.
   - Disk caching in `outputs/cache/` prevents duplicate API credit spend.

## Repository Structure

```text
gradium_Challenge/
├── README.md
├── pyproject.toml                  # uv project configuration
├── uv.lock
├── requirements.txt
├── .gitignore
├── rxvoice/                        # Core Python package
│   ├── __init__.py
│   ├── build_data.py               # Builds RxNorm/LASA/phonetic caches & SQLite DB
│   ├── normalizer.py               # ClinicalNormalizer ("Say It Right" engine)
│   ├── memory_store.py             # RAM preload, two-phase SQLite & STT keyword builder
│   ├── safety_gate.py              # Disfluency cleaning, multi-drug resolution, safety gate
│   ├── gradium_bridge.py           # Gradium TTS/streaming TTS, boosted STT & L4 verification
│   └── eval_harness.py             # A/B passage benchmark & 4-layer call evaluation
├── data/                           # Local JSON caches & SQLite pharmacy DB
│   ├── drugs_cache.json
│   ├── lasa_pairs.json
│   ├── pronunciation_lexicon.json
│   └── pharmacy.db
├── tests/                          # Deterministic unit & regression tests
│   └── test_core.py
├── notebooks/                      # TensorTonic submission notebook
│   └── gradium-voice-challenge.ipynb
└── outputs/                        # Generated .wav audio, cache/, & eval artifacts
```

## Quick Start

```bash
uv sync
uv run python -m unittest discover -s tests
```
