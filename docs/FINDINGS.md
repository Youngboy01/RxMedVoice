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
- **Synthetic Caller Limitation:** Because the TensorTonic notebook has no live microphone, `eval-01`–`eval-10` synthesize caller clips via Gradium TTS; real-world accents, barge-in timing, and PSTN packet loss are not covered here.
- **Metric Provenance:** `eval-01`–`eval-10` metrics come from `outputs/cache/final_v2_run/results.json` (measured prior to moving `write_audit_log_async()` onto a background WAL-mode thread); `TTFA=721.9 ms` comes from `outputs/cache/stream_smoke/`; A/B `rx-001`/`rx-002` and 8 kHz noisy telephony results come from `outputs/cache/medium_eval_run/results.json`.
