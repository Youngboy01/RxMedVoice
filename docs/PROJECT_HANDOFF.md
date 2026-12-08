# RxVoice — Complete Project Handoff & Context Document

> **Purpose of this document:** Full context transfer for continuing **RxVoice** in a dedicated project workspace. Contains hackathon rules, scoring rubric, architectural foundations from Manthan Gupta's blog series, exact environment/API discoveries, current codebase state, observed TensorTonic test outputs, known bugs, and next-stage roadmap.

---

## 1. Hackathon Context: TensorTonic — Gradium Voice Challenge

### Themes
1. **Say it right:** Reader for text that voices usually get wrong (invoices, prescriptions, bank statements, research papers, code—names, numbers, dates, abbreviations).
2. **Talk back:** Voice agent that answers questions it hears in recorded audio clips (support line, booking desk, interview coach). *Note: The notebook has no live microphone; callers are audio files (generated with Gradium TTS or loaded from a web URL).*
3. **Just for fun:** Multi-character stories, audiobooks, or games with consistent expressive voices.

*(RxVoice combines **Theme 1: Say It Right** and **Theme 2: Talk Back**.)*

### Scoring Rubric & Submission Rules
| Criterion | Weight | Notes |
| :--- | :--- | :--- |
| **Usefulness and originality** | **30%** | Real-world value vs. toy demo |
| **Use of Gradium** | **30%** | Using Gradium TTS + STT + advanced config |
| **Findings** | **20%** | **Mandatory:** 1 to 5 findings in the `Findings` tab required to submit |
| **Build quality** | **15%** | Clean, modular, reliable engineering |
| **Demo video** | **5%** | Up to 3 minutes |

* **Disqualifications:**
  * Pre-recorded or hand-edited audio presented as live output.
  * Sharing code or findings between teams.
* **Submission:** Save a version with **Save Version**, record 1–5 findings in **Findings**, and submit from the contest page (14 days left as of Dec 7, 2026).

### TensorTonic Notebook Environment Constraints
* **API Keys:**
  * `GRADIUM_API_KEY` (ending in `800e`) is injected via the **Gradium** tab (`145k` Gradium credits available).
  * `OPENAI_API_KEY` is also set (`True`), **but** the user has no OpenAI budget right now—so **keep extraction & reasoning deterministic** unless an LLM is strictly needed later.
  * Never paste API keys into notebook cells.
* **Persistence:**
  * **Files persist** across sessions in the working directory (up to 1 GB / 1,000 files; uploads up to 50 MB each via `Files -> Upload`).
  * **Installed `pip` packages do NOT persist** across sessions—always keep `!pip install -q gradium` in Cell 1.
* **Outbound Network:** Confirmed working (`RxNorm` returned HTTP `200` from inside TensorTonic).
* **Pre-loaded Input Files in TensorTonic:**
  * `starter.py`: Uses `https://api.gradium.ai/api`, `GET /voices/?include_catalog=true`, `POST /post/speech/tts` (`output_format="wav"`, `only_audio=True`), returns `X-Gradium-Session-Id`.
  * `passages.jsonl` (30 rows):
    * `rx-001`: `"Rx: Amoxicillin-clavulanate 875 mg/125 mg PO BID × 7 days. Metformin ER 500 mg qHS. Atorvastatin 20 mg nocte. Allergies: NKDA. Refills: 0. Dr. S. Okonkwo-Hernández, MBBS, MD. DEA # FO1234563."`
    * `rx-002`: `"Take 1 tablet (5 mg) of apixaban twice daily. Do not take with ibuprofen 400 mg. Next INR check 12/12/2026 at 08:30. Pharmacy: Main St. Pharmacy, ph. (415) 555-0142."`
    * Plus `inv-001`, `inv-002`, `bk-001`..`bk-003`, `name-001`..`name-003`, `paper-001`, etc.
  * `conversations.jsonl` (3 rows): `conv-001` (booking, 4 turns), `conv-002` (support, 3 turns), `conv-003` (tutor, 3 turns).

### Gradium SDK Discoveries
* `pip install gradium` exposes: `GradiumClient`, `S2SSetup`, `STTSetup`, `TTSSetup`, `client`, `speech`, `stream`, `usages`, `version`, `voices`.
* **Critical STT Requirement (verified via error):**
  * `client.stt_realtime(model_name="default", input_format="pcm", json_config={"language": "en"})`
  * Passing `language=` as a top-level kwarg fails with `Error 1011: A language is required to start an ASR session`. It **must** be inside `json_config`.
  * Expects **24 kHz, 16-bit signed mono PCM** (`audioop` resampling is implemented in `gradium_bridge.py`).

---

## 2. Architectural Foundation (Manthan Gupta's Blog Series)

RxVoice directly implements the engineering principles from Manthan Gupta's 3-part voice agent series:

1. **Voice Agent Architecture (`voice_agents_primer`):**
   * Modular **Cascade (STT $\rightarrow$ Logic/LLM $\rightarrow$ TTS)** for observability, deterministic control, and swappability.
   * **Voice-first output:** Short, concise sentences ($\le 45$ words), no markdown/lists, natural spoken cadence.
2. **Voice Agent Memory (`voice_agent_memory`):**
   * **Memory cannot live on the critical path.** No synchronous vector DB / RAG lookups mid-turn.
   * **Invert the Read/Write Path:** Pre-load patient profiles, active prescriptions, allergies, and LASA pairs into RAM before the turn (`< 1 ms` lookup). Write audit logs asynchronously after the response is prepared.
3. **Evaluating Voice Agents (`evaluating_voice_agents`):**
   * **The unit of evaluation is the call**, not isolated text transcripts.
   * **4-Layer Evaluation Framework:**
     * **Layer 1 (Perception):** *Did it hear the user?* (STT Keyword Error Rate on drug names, doses, Rx IDs).
     * **Layer 2 (Flow & Latency):** *Did it manage the conversation?* (Memory preload ms, reasoning ms, TTS ms, conciseness).
     * **Layer 3 (Reasoning & State):** *Did it think and act correctly?* (LASA safety gate, allergy block, zero-refill block, two-phase commit SQLite verification—eliminating "silent failures").
     * **Layer 4 (Acoustics & Pronunciation):** *Did it sound good?* (Round-trip STT verification on generated TTS `.wav` output to catch mispronunciations/number drift).

---

## 3. RxVoice Purpose, Goal & Pipeline

**Purpose:** Build a production-grade, zero-silent-failure **Pharmacy Triage & Prescription Refill Voice Agent** that solves real-world healthcare voice failures:
1. Clinical shorthand & alphanumeric pronunciation errors (`PO BID`, `qHS`, `nocte`, `NKDA`, `875 mg/125 mg`, `DEA # FO1234563`, `RX-4092`).
2. **Look-Alike, Sound-Alike (LASA)** drug confusion (e.g., *hydralazine* vs. *hydroxyzine*, *prednisone* vs. *prednisolone*).
3. **Silent failures** (agent confirming a refill verbally when the DB wasn't updated).
4. **Caller disfluencies & self-corrections** (*"uh, hydralazine? wait no, sorry, hydroxyzine"*).

### Data Sources (Free, No-Auth)
* **RxNorm REST API** (`https://rxnav.nlm.nih.gov/REST/`): Canonical drug names, RxCUIs (verified `apixaban` $\rightarrow$ `1364430`), `approximateTerm.json` for fuzzy lookup.
* **openFDA Drug Label API** (`https://api.fda.gov/drug/label.json`): Official warnings and dosage text.
* **FDA / ISMP LASA Pairs** + **Curated SIG/Phonetic Lexicon**: Local JSON caches.
* **Synthetic Pharmacy DB** (`data/pharmacy.db`): SQLite tables `patients`, `prescriptions`, `refill_audit_log`.

### Current Files
* `build_data.py` — Builds `drugs_cache.json`, `lasa_pairs.json`, `pronunciation_lexicon.json`, `pharmacy.db`.
* `normalizer.py` — `ClinicalNormalizer` ("Say It Right" engine).
* `memory_store.py` — `PharmacyMemoryStore` (RAM preload + two-phase commit SQLite + post-turn audit log).
* `safety_gate.py` — `clean_disfluencies`, `extract_rx_id`, `detect_intent`, `resolve_drugs`, `process_caller_request`.
* `gradium_bridge.py` — `GradiumBridge` (REST TTS + WebSocket `stt_realtime` + `speak_and_verify` Layer 4 round-trip check).
* `eval_harness.py` — `run_ab_passage_benchmark` (for `passages.jsonl`) + `run_4layer_eval` (6 end-to-end pharmacy scenarios).
* `tests/test_core.py` — Local unit tests (**4/4 passing** in 0.206s).

---

## 4. Current Scenario & Exact Observed Results (TensorTonic)

### A. Cell 2: A/B Test on `passages.jsonl` (`rx-001` & `rx-002`)
* **User listening verdict:** Raw Gradium TTS was bad and missed out on many things, while **RxVoice Normalized + Verified was perfect, didn't miss a single thing, and pronounced everything clearly** for both `rx-001` and `rx-002`.
* **Observed metrics:**
  * `rx-001`: `raw_passed: True`, `rxvoice_passed: True`, `retried_phonetics: False`, `raw_tts_ms: 15755.5`, `rxvoice_tts_ms: 17303.3`
  * `rx-002`: `raw_passed: True`, `rxvoice_passed: True`, `retried_phonetics: False`, `raw_tts_ms: 11015.2`, `rxvoice_tts_ms: 11974.9`

### B. Cell 3: 4-Layer Evaluation Harness Output (Live Gradium STT + TTS)
```text
eval-01-clean-refill:               L1=True  | preload=0.49ms | reason=4.33ms | tts=15448.2ms | concise=True | L3=refill_confirmed (expected refill_confirmed, OK)    | L4=False
eval-02-disfluency-self-correction: L1=True  | preload=0.49ms | reason=5.18ms | tts=6860.4ms  | concise=True | L3=refill_confirmed (expected refill_confirmed, OK)    | L4=True
eval-03-lasa-trap:                  L1=True  | preload=0.49ms | reason=0.12ms | tts=5936.1ms  | concise=True | L3=lasa_disambiguate (expected lasa_disambiguate, OK)  | L4=True
eval-04-allergy-block:              L1=True  | preload=0.49ms | reason=1.81ms | tts=19515.3ms | concise=True | L3=blocked_allergy (expected blocked_allergy, OK)      | L4=False
eval-05-zero-refills:               L1=True  | preload=0.49ms | reason=0.53ms | tts=6375.5ms  | concise=True | L3=blocked_no_refills (expected blocked_no_refills, OK)| L4=True
eval-06-dosage-warning:             L1=True  | preload=0.49ms | reason=0.08ms | tts=7425.5ms  | concise=True | L3=not_found (expected dosage_info, FAIL)              | L4=False
```

### C. Known Bugs / Root Causes to Fix Next
1. **`eval-06-dosage-warning` (`L3_action: 'not_found'`):**
   * In `safety_gate.py`, `resolve_drugs()` returns immediately when `exact_hits` is non-empty. When the caller audio said *"apixaban ... ibuprofen"*, Gradium STT likely transcribed `"ibuprofen"` cleanly and slightly misspelled `"apixaban"`. `resolve_drugs()` returned only `["ibuprofen"]`, skipped fuzzy-matching `"apixaban"`, and `P-101` has no `ibuprofen` Rx $\rightarrow$ `not_found`.
   * **Fix:** Always run fuzzy matching on remaining tokens even if an exact hit was found for another drug, and inspect the exact Gradium STT transcripts.
2. **`eval-01` & `eval-04` (`L4_audio_ok: False` & high `L2_tts_ms`):**
   * Pass 1 failed `check_critical_tokens()` $\rightarrow$ triggered `use_phonetics=True` retry (doubling TTS time to 15.4s / 19.5s).
   * On Pass 2, `ClinicalNormalizer` expanded `"apixaban"` $\rightarrow$ `"uh-pik-suh-ban"` and `"amoxicillin-clavulanate"` $\rightarrow$ `"uh-mok-sih-sil-in klav-yoo-luh-nate"`. Gradium STT transcribed those as separate short words (`"uh pik suh ban"`), failing single-word fuzzy matching in `check_critical_tokens()`.
   * **Fix:** Print exact Pass 1 & Pass 2 round-trip transcripts first, update `check_critical_tokens()` to handle syllable-joined matching, and tune phonetic respellings only for tokens that genuinely fail Pass 1.

---

## 5. Planned Next Steps (Roadmap)
1. **Debug & Fix Current Failures:** Print exact STT transcripts for `eval-01`, `eval-04`, `eval-06`; fix `resolve_drugs()` and `check_critical_tokens()`.
2. **Deepen Gradium Integration (30% of score):** Test Gradium **STT keyword boosting** (for drug names) and **streaming `tts_realtime`** (to measure true Time-to-First-Audio vs. blocking REST TTS).
3. **Expand Test & Multi-Turn Coverage:** Add noisy caller clips, multi-turn disambiguation (e.g., LASA follow-up turn), and `inv-001` / `rx-001` / `rx-002` structured benchmarks.
4. **Draft `Findings` Tab Entries (20% of score):** 4–5 crisp, data-backed findings (Raw vs. Normalized `rx-001`/`rx-002` listening & verification, Off-critical-path memory `< 1 ms`, LASA/Allergy deterministic safety gate, Layer 4 round-trip STT feedback loop).
5. **Polish Notebook & Record 3-Min Demo Video (5% of score).**
