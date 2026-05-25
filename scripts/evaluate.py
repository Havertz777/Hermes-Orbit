#!/usr/bin/env python3
"""Offline evaluation of ORBIT pipeline on a JSONL dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbit.pipeline import OrbitPipeline
from orbit.reward import InteractionMetrics


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _action_valid(action: dict, hints: dict | None, field: str, mode_key: str) -> bool | None:
    if not hints:
        return None
    valid = hints.get(mode_key)
    if not valid:
        return None
    return action[field] in valid


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ORBIT pipeline on dataset")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "pahf_orbit_eval.jsonl",
        help="Path to JSONL evaluation set",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "eval_results.json",
        help="Where to write detailed results",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="If >0, only evaluate first N samples (smoke test)",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        print(
            f"Dataset not found: {args.dataset}\n"
            "Run: python scripts/build_pahf_dataset.py\n"
            "See: data/DATASET_SOURCE.md"
        )
        return 1

    pipe = OrbitPipeline(questionnaire_path=ROOT / "data" / "questionnaire.json")
    rows = load_jsonl(args.dataset)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    results = []
    correct_task = 0
    behavior_valid = 0
    tool_valid = 0
    memory_valid = 0
    behavior_rule_match = 0
    orchestration_scored = 0

    for row in rows:
        result = pipe.run(row["query"], row.get("history", []))
        expected = row.get("expected_task_type")
        hints = row.get("orchestration_hints")
        match = expected is None or result.context.task_type == expected
        if match:
            correct_task += 1

        action_dict = result.action.to_dict()
        b_ok = _action_valid(action_dict, hints, "behavior_mode", "valid_behavior_modes")
        t_ok = _action_valid(action_dict, hints, "tool_mode", "valid_tool_modes")
        m_ok = _action_valid(action_dict, hints, "memory_mode", "valid_memory_modes")
        if b_ok is not None:
            orchestration_scored += 1
            behavior_valid += int(b_ok)
            tool_valid += int(t_ok or False)
            memory_valid += int(m_ok or False)
            exp_behavior = hints.get("expected_behavior_rule") if hints else None
            if exp_behavior:
                behavior_rule_match += int(action_dict["behavior_mode"] == exp_behavior)

        feedback = row.get("feedback", {})
        if feedback:
            metrics = InteractionMetrics(
                explicit_feedback=float(feedback.get("explicit_feedback", 0.5)),
                accepted_without_edit=bool(feedback.get("accepted_without_edit", True)),
                edited_tokens=int(feedback.get("edited_tokens", 0)),
                response_length=int(feedback.get("response_length", 100)),
                clarification_feedback=float(feedback.get("clarification_feedback", 0.0)),
                latency_seconds=float(feedback.get("latency_seconds", 2.0)),
                safety_risk=float(feedback.get("safety_risk", 0.0)),
            )
            reward_info = pipe.record_feedback(result.feature_vector, metrics)
        else:
            reward_info = None

        results.append(
            {
                "id": row.get("id"),
                "query": row["query"],
                "expected_task_type": expected,
                "predicted_task_type": result.context.task_type,
                "task_type_match": match,
                "action": action_dict,
                "behavior_policy_valid": b_ok,
                "tool_policy_valid": t_ok,
                "memory_policy_valid": m_ok,
                "expected_behavior_rule": hints.get("expected_behavior_rule") if hints else None,
                "behavior_rule_match": (
                    action_dict["behavior_mode"] == hints.get("expected_behavior_rule")
                    if hints and hints.get("expected_behavior_rule")
                    else None
                ),
                "score": result.score,
                "reward": reward_info,
            }
        )

    behavior_counts: dict[str, int] = {}
    memory_counts: dict[str, int] = {}
    tool_counts: dict[str, int] = {}
    for r in results:
        b = r["action"]["behavior_mode"]
        m = r["action"]["memory_mode"]
        t = r["action"]["tool_mode"]
        behavior_counts[b] = behavior_counts.get(b, 0) + 1
        memory_counts[m] = memory_counts.get(m, 0) + 1
        tool_counts[t] = tool_counts.get(t, 0) + 1

    summary = {
        "total": len(rows),
        "task_type_accuracy": correct_task / max(len(rows), 1),
        "behavior_policy_valid_rate": behavior_valid / max(orchestration_scored, 1),
        "tool_policy_valid_rate": tool_valid / max(orchestration_scored, 1),
        "memory_policy_valid_rate": memory_valid / max(orchestration_scored, 1),
        "behavior_rule_match_rate": behavior_rule_match / max(orchestration_scored, 1),
        "orchestration_scored_samples": orchestration_scored,
        "behavior_mode_distribution": behavior_counts,
        "memory_mode_distribution": memory_counts,
        "tool_mode_distribution": tool_counts,
        "questionnaire_profile": (ROOT / "data" / "questionnaire.json").read_text(encoding="utf-8")
        if (ROOT / "data" / "questionnaire.json").exists()
        else None,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Evaluated {len(rows)} examples")
    print(f"Task-type accuracy:          {summary['task_type_accuracy']:.2%}")
    if orchestration_scored:
        print(f"Behavior policy valid rate:  {summary['behavior_policy_valid_rate']:.2%}")
        print(f"Tool policy valid rate:      {summary['tool_policy_valid_rate']:.2%}")
        print(f"Behavior rule match rate:    {summary['behavior_rule_match_rate']:.2%}")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
