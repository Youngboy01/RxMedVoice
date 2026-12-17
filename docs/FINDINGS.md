# RxVoice — Hackathon Findings (TensorTonic Gradium Voice Challenge)

All findings below are grounded strictly in observed runs on Gradium TTS/STT (`gradium==0.6.5`) and `outputs/cache/final_v2_run/results.json`.

---

## Finding 1: Raw TTS vs. Clinical Normalization ("Say It Right")
- **Observation (`medium_eval_run`):** On `passages.jsonl` `rx-001`, naive Gradium TTS **failed** the clinical shorthand benchmark (`raw_passed: False`), missing **`["twice daily", "extended release", "bedtime", "no known drug allergies"]`**, whereas **RxVoice (`ClinicalNormalizer` + Layer 4)** passed **`100%`** (`rxvoice_passed: True`, `retried_phonetics: False`, `13,723.8 ms`). On `rx-002`, both passed (`raw_tts_ms: 9,037.7 ms`, `rxvoice_tts_ms: 9,255.4 ms`).
- **Why it matters:** Furthermore, in our 4-layer evaluation (`final_v2_run`), spelling Rx IDs with bare spaces (`R X 6 2 0 2`) caused both Pass 1 and Pass 2 Gradium TTS to slur `"6 2"` into `"6 do"` / `"6-DU"` (`eval-05`, `12,104.0 ms` with retry). Adding comma-paced digits (`_spell_rx_id`, e.g., `"R X, 6, 2, 0, 2"`) eliminated the slur, passing Layer 4 on Pass 1 and cutting `eval-05` TTS time to **`5,716.1 ms`**.

## Finding 2: Memory Off the Critical Path (`< 12 ms` Preload) & Streaming TTFA (`721.9 ms`)
- **Observation:** Following Manthan Gupta's *Voice Agent Memory* architecture, preloading all patient profiles, prescriptions, allergies, LASA pairs, and cached RxNorm/openFDA metadata into RAM took **`11.49 ms`** once at session start, and deterministic safety-gate + SQLite two-phase commit reasoning took **`9.39 ms` to `59.59 ms`** per turn across `eval-01` through `eval-08` (with audit logging dispatched asynchronously on a background thread).
- **Streaming vs. Blocking TTS:** Blocking REST TTS took **`3,472.9 ms`–`7,898.1 ms`**, whereas WebSocket streaming via `client.tts_stream()` (`tts_stream_wav`) achieved a **Time-to-First-Audio (TTFA) of `721.9 ms`** (`5,325.1 ms` total, `898,604` bytes)—a **7.4x** improvement in perceived response latency, fitting within the 500–800 ms conversational voice budget.

## Finding 3: Symmetric LASA Keyword Boosting + Span Masking Prevents Safety-Gate Collisions
- **Observation:** Gradium's STT `json_config["keywords"]` enforces a **500-variant** cap, case sensitivity, and single-token splitting. Boosting only a patient's prescribed drug risks masking Look-Alike, Sound-Alike (LASA) mix-ups; conversely, running fuzzy matching over unmasked text caused `"prednisone"` to fuzzy-match `"prednisolone"` (`0.91` similarity), trapping Turn 2 of `eval-10` in an infinite `lasa_disambiguate` loop.
- **Fix & Result:** Combining **symmetric LASA keyword boosting** (`build_stt_keywords`, `boost=2.0`) with **exact-hit span masking** in `resolve_drugs()` resolved `eval-06` (`dosage_info` for `apixaban` + `ibuprofen`) and enabled `eval-10` multi-turn LASA disambiguation (`lasa_disambiguate` $\rightarrow$ `refill_confirmed`) with **10/10** Layer 3 state accuracy.

## Finding 4: Alphanumeric STT Homophones Require Patient-Scoped Resolution
- **Observation:** On `eval-07` (`"prescription RX-4092 please"`), Gradium STT transcribed `"RX-4092"` as `"are X-4092"` and `"R X dash 4092"` because `"R"` and `"are"` are acoustic homophones. On `eval-01`, raw caller audio for `"RX-4092"` was transcribed as `"R, X-4090"`.
- **Fix & Result:** Updating `extract_rx_id()` to normalize spoken homophones (`r`/`are`/`our`, `x`/`ex`, `dash`/`hyphen`), spoken digit words, and fall back to **patient-scoped 3–8 digit matching** against RAM `PatientContext` resolved `eval-07` (`refill_confirmed`) and generalized to arbitrary non-RX prefixes (`eval-09`: `MED-7319` $\rightarrow$ `status_info`, `L1=True`, `L3=True`, `L4=True`).

## Finding 5: Round-Trip Layer 4 Verification Must Account for Spoken Number Words
- **Observation:** In `eval-01`, Gradium TTS spoke `"1 refills remaining"` clearly, but Gradium STT transcribed `"1"` as **`"one"`**, causing a false `L4=False` (`13,441.8 ms` retry). Meanwhile, `"0"` in `eval-05` had previously passed only via a false-positive substring match inside `"RX6202"`.
- **Fix & Result:** Enforcing digit-boundary checks (`(?<!\d)...(?!\d)`) plus spoken number-word equivalence (`0`–`12` $\leftrightarrow$ `zero`–`twelve`) and syllable-joined phonetic matching in `check_critical_tokens()` achieved **10/10 Layer 4 audio verification passes** across `eval-01` through `eval-10`.

---

## Scope, Limitations & Metric Provenance
- **8 kHz Noisy Telephony Stress Test (`medium_eval_run`):** Downsampling caller audio to **8 kHz mono** with added uniform background noise (`+/- 350` amplitude, `seed=42`) still yielded clean STT (`"how should I take my Apixaban, and can I take ibuprofen with it?"`, `2,527.2 ms`) and `L3_action="dosage_info"` (`L3_state_ok: True`).
- **Synthetic Caller Limitation:** Because the TensorTonic notebook has no live microphone, eval cases synthesize caller clips via Gradium TTS; real-world accents, barge-in timing, and PSTN packet loss are outside this benchmark's scope.
- **Metric Provenance:** Original `eval-01`–`eval-10` metrics come from `outputs/cache/final_v2_run/results.json`; `TTFA=721.9 ms` comes from `outputs/cache/stream_smoke/`; A/B `rx-001`/`rx-002` results come from `outputs/cache/medium_eval_run/results.json`.

---

## Production Hardening Findings (Post-Challenge Verification Rollout)

### Finding 6: Layer 4 LASA Self-Healing Catches Live TTS Co-Articulation (`eval-12-rx-drug-conflict`)
- **Observation:** When `eval-12` spoke both LASA twins in one contrastive prompt (*"whether you mean hydralazine or hydroxyzine"*), Gradium TTS Pass 1 blurred `"hydralazine"` into **`"hydrolyzine"`** on L4 STT.
- **Result:** The strict Layer 4 LASA margin verifier rejected Pass 1 automatically and triggered Pass 2 phonetic respelling (*"high drawl azine"*), passing L4 with **zero** hardcoded per-drug flags — demonstrating that runtime L4 retry + automated per-voice calibration generalizes across the entire formulary.

### Finding 7: Live NLU Provider Calibration (Gemini Primary vs. NVIDIA NIM Fallback)
- **Observation:** Live Gate B benchmarking across 8 utterances showed `gemini-3.5-flash-lite` averaged **`688–877 ms`** warm (`967 ms` cold) with clean multi-slot accuracy, ~2x faster than `nvidia/nemotron-3.5-bolt-e4b` (`1423–1895 ms` warm). Furthermore, `max_tokens=180` caused `finish_reason="length"` JSON truncation on multi-slot utterances when combined with minimal reasoning tokens.
- **Fix & Result:** Promoting Gemini to primary (with NIM as secondary fallback and `DeterministicNLUExtractor` as `< 10 ms` tertiary fallback), raising `max_tokens` to `384`, and calibrating `NLU_TIMEOUT_MS=1800` achieved **`0` NLU fallbacks** and **`9 / 9` P0 hard-gate passes** (including 2-turn local zero-PHI Voice MFA and `< 0.5 ms` Gate 0 emergency bypass).

### Finding 8: Telephony STT Comma-Chunking Requires Isolated Identifier Matching
- **Observation:** Live Gradium STT formatted spoken Rx IDs with commas inside both prefixes and digits (`"R, X-4, 092"`, `"R, X-5, 101"`, and under 8 kHz + 18 dB SNR noise, `"R, X dash 4092"`).
- **Fix & Result:** Adding a dedicated, date-guarded `compact_id` view in `check_critical_tokens()` (strictly isolated from doses, decimals, short counts, and calendar dates) and supporting comma-spaced prefixes in `extract_rx_id()` resolved noisy telephony Rx-ID extraction without weakening any 10x decimal or 1,000x unit safety guards.

### Finding 9: Blind Held-Out Generalization Confirms Zero Overfitting (`10 / 10` Live NLU)
- **Observation:** To verify the pipeline was not overfit to the original 12 eval cases (3 patients, 6 Rx), we built an isolated 10-scenario held-out suite (`rxvoice/heldout_eval.py`) with 4 brand-new patients (`P-201..P-204`), 10 unseen prescriptions, and verbose 35–45 word caller stories covering brands (`Synthroid`, `Celebrex`, `Zoloft`), `mcg` & 3-decimal doses, unseen LASA (`clonidine`/`clonazepam`), DEA `C-II`, Pro-DUR early-refill + spoken date, specific-drug allergy cross-reactivity, profile DDI (`warfarin` + `fluconazole`), Poison Control, and 2-turn verbose MFA.
- **Result:** Passed **`10 / 10` (`100%`)** on the first blind live Gemini NLU run (`771–1185 ms`, `0` fallbacks, `10/10` SQLite state checks, `12/12` L4 token checks) and **`8 / 10`** on the zero-network deterministic fallback.
