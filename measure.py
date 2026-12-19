"""Run the offline evaluation suites without provider credentials."""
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


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python measure.py")
    report = offline()
    print(json.dumps(report))
    if any(group["failed"] or group["total"] != group["required"] for group in report.values()):
        raise SystemExit(1)
