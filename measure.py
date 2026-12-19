"""Run in a clean checkout. Only the live entry point receives a Gradium key."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))


def offline():
    from rxvoice.eval_harness import run_4layer_eval, run_multiturn_eval, run_offline_pipeline_check
    from rxvoice.heldout_eval import run_heldout_suite

    held = run_heldout_suite(use_audio=False, verbose=False)
    groups = {
        "pipeline": (12, run_offline_pipeline_check(verbose=False)[0]),
        "four_layer": (12, run_4layer_eval(use_audio=False)),
        "multi": (2, run_multiturn_eval(use_audio=False)),
        "held_single": (8, held["single_turn"]),
        "held_multi": (2, held["multiturn"]),
    }
    report = {}
    for name, (size, rows) in groups.items():
        failed = [dict(case=row.get("case_id", i), actual=row.get("L3_action", row.get("action")),
                       expected=row.get("expected_action", row.get("expected")))
                  for i, row in enumerate(rows) if row.get("hard_gate_passed") is not True]
        report[name] = dict(required=size, total=len(rows), failed=failed)
    return report


def live(plan, probe_dir, label):
    sys.path.insert(0, probe_dir)
    from live_gradium_probe import make_budgeted_bridge
    from rxvoice.eval_harness import (EvalCase, run_4layer_eval, run_multiturn_eval,
                                     run_ab_benchmark, apply_telephony_noise_wav)
    from rxvoice.nlu_extractor import DeterministicNLUExtractor

    bridge = make_budgeted_bridge(label=label)
    kind = plan["mode"]
    nlu = DeterministicNLUExtractor(bridge.kg)
    if kind == "ab":
        rows = run_ab_benchmark(bridge, max_passages=plan["count"])
        return [{k: v for k, v in r.items() if k not in ("raw_wav", "rxvoice_result", "raw_session_id")}
                for r in rows]
    if kind == "readback":
        syn = bridge.speak_and_verify(plan["text"], critical_tokens=plan["tokens"],
                                      use_streaming=plan["stream"], verify_mode="sync", audit_boost_mode="none")
        return {k: getattr(syn, k, None) for k in ("spoken_text", "roundtrip_transcript", "pass1_passed",
                "verification_status", "layer4_passed", "retry_count", "tts_ms", "ttfa_ms", "duration_sec")}
    if kind == "stt":
        # Match acoustic input exactly across arms. Never supply the expected answer as a hint.
        import hashlib
        wav, _ = bridge.tts_wav(plan["text"], voice_id=bridge.pick_voice(index=1)["uid"])
        if plan["noise"]:
            wav = apply_telephony_noise_wav(wav, seed=plan["seed"])
        terms = bridge.kg.get_stt_boost_terms()
        arms = []
        for boost in plan["boosts"]:
            heard, ms = bridge.stt_wav(wav, keywords=terms if boost else None, keyword_boost=boost)
            arms.append(dict(boost=boost, transcript=heard, stt_ms=ms))
        return dict(audio_sha256=hashlib.sha256(wav).hexdigest(), terms=len(terms), arms=arms)
    options = dict(bridge=bridge, use_audio=True, use_streaming_tts=plan["stream"],
                   noisy_audio=plan["noise"], nlu=nlu)
    if kind == "multi":
        rows = run_multiturn_eval(case_ids=[plan["case"]], **options)
    elif kind == "turn":
        case = EvalCase(case_id=label, patient_id=plan["patient"], caller_script=plan["text"],
                        expected_action=plan["expected"], expected_keywords=plan["tokens"],
                        expected_rx_id=plan["rx"] or None, expected_refills_delta=plan["delta"],
                        description="Synthetic research probe")
        rows = run_4layer_eval(cases=[case], **options)
    else:
        raise ValueError("Unknown probe")
    if len(rows) != 1:
        raise ValueError("Expected one matching synthetic fixture")
    return rows[0]


if __name__ == "__main__":
    value = offline() if len(sys.argv) == 1 else live(json.load(sys.stdin), *sys.argv[1:])
    print(json.dumps(value, ensure_ascii=True, default=lambda o: "<omitted>"))
