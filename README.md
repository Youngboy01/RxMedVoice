# RxVoice — Pharmacy Triage & Prescription Refill Voice Agent

Built for the **TensorTonic Gradium Voice Challenge** (combining **Say It Right** and **Talk Back**).

## Repository Structure

```text
gradium_Challenge/
├── README.md
├── requirements.txt
├── .gitignore
├── rxvoice/                        # Core Python package
│   ├── __init__.py
│   ├── build_data.py               # Builds RxNorm/LASA/phonetic caches & SQLite DB
│   ├── normalizer.py               # ClinicalNormalizer ("Say It Right" engine)
│   ├── memory_store.py             # Off-critical-path RAM preload & two-phase SQLite
│   ├── safety_gate.py              # Disfluency cleaning, drug resolution, LASA/allergy gate
│   ├── gradium_bridge.py           # Gradium REST TTS + WebSocket STT + L4 verification
│   └── eval_harness.py             # A/B passage benchmark & 4-layer call evaluation
├── data/                           # Local JSON caches & SQLite pharmacy DB
│   ├── drugs_cache.json
│   ├── lasa_pairs.json
│   ├── pronunciation_lexicon.json
│   └── pharmacy.db
├── tests/                          # Unit tests
│   └── test_core.py
├── notebooks/                      # TensorTonic submission notebook
│   └── gradium-voice-challenge.ipynb
├── docs/                           # Project documentation & handoff
│   └── PROJECT_HANDOFF.md
└── outputs/                        # Generated .wav audio & eval artifacts
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
```
