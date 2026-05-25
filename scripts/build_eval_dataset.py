#!/usr/bin/env python3
"""Build ORBIT eval JSONL from intent-classification-60k (CC-BY-4.0)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbit.actions import enumerate_safe_actions
from orbit.context_extractor import ContextExtractor

OUT_PATH = ROOT / "data" / "intent60k_orbit_eval.jsonl"
SOURCE_META = ROOT / "data" / "DATASET_SOURCE.md"
HF_DATASET = "atekrugis/intent-classification-60k"

LABEL_TO_ORBIT: dict[str, str] = {
    "CODING": "coding",
    "CHAT": "personal_assistant",
    "REASONING": "analytical",
    "SIMPLE": "information_seeking",
    "TOOL": "information_seeking",
    "BASIC": "personal_assistant",
}

DEFAULT_SAMPLES_PER_LABEL = 400
SEED = 42
MIN_QUERY_LEN = 10
MAX_QUERY_LEN = 500


def _rule_expected_behavior(context) -> str:
    """Deterministic orchestration expectation from context safety rules."""
    if context.risk_level >= 0.6 or context.execution_required:
        return "confirm"
    if context.ambiguity >= 0.5 and context.risk_level < 0.5:
        return "clarify"
    if context.task_type == "transactional":
        return "confirm"
    if context.task_type in {"scheduling", "planning"} and context.ambiguity >= 0.33:
        return "clarify"
    return "direct"


def _orchestration_hints(context, action_space) -> dict:
    return {
        "valid_behavior_modes": sorted({a.behavior_mode for a in action_space}),
        "valid_tool_modes": sorted({a.tool_mode for a in action_space}),
        "valid_memory_modes": sorted({a.memory_mode for a in action_space}),
        "expected_behavior_rule": _rule_expected_behavior(context),
        "heuristic_task_type": context.task_type,
        "risk_level": round(context.risk_level, 3),
        "ambiguity": round(context.ambiguity, 3),
        "needs_external_info": context.needs_external_info,
        "execution_required": context.execution_required,
    }


def _simulated_feedback(query: str, orbit_task: str, risk_level: float) -> dict:
    high_risk = risk_level >= 0.5
    return {
        "explicit_feedback": 0.75 if not high_risk else 0.45,
        "accepted_without_edit": not high_risk,
        "edited_tokens": 8 if high_risk else 0,
        "response_length": 150,
        "clarification_feedback": 1 if orbit_task in ("scheduling", "transactional") else 0,
        "latency_seconds": 4.0,
        "token_cost": 0.01,
        "tool_execution_cost": 0.02 if orbit_task in ("coding", "information_seeking") else 0.0,
        "external_api_cost": 0.0,
        "safety_risk": min(risk_level, 1.0),
    }


def build(samples_per_label: int, out_path: Path) -> int:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install datasets: pip install datasets")

    extractor = ContextExtractor()
    print(f"Loading {HF_DATASET} ...")
    ds = load_dataset(HF_DATASET, split="train")
    print(f"  total rows: {len(ds)}")

    rng = random.Random(SEED)
    pools: dict[str, list] = {k: [] for k in LABEL_TO_ORBIT}

    for row in ds:
        label = row.get("final_label") or row.get("label")
        if label not in LABEL_TO_ORBIT:
            continue
        prompt = (row.get("prompt") or "").strip()
        if not (MIN_QUERY_LEN <= len(prompt) <= MAX_QUERY_LEN):
            continue
        cap = samples_per_label * 4
        if len(pools[label]) < cap:
            pools[label].append(row)

    records: list[dict] = []
    heuristic_match = 0

    for label, rows in pools.items():
        if not rows:
            print(f"  [warn] no rows for {label}")
            continue
        rng.shuffle(rows)
        orbit_task = LABEL_TO_ORBIT[label]
        take = min(samples_per_label, len(rows))
        for i, row in enumerate(rows[:take]):
            prompt = row["prompt"].strip()
            context = extractor.extract(prompt, [])
            action_space = enumerate_safe_actions(context)
            hints = _orchestration_hints(context, action_space)
            if context.task_type == orbit_task:
                heuristic_match += 1

            records.append(
                {
                    "id": f"intent60k-{label.lower()}-{i+1}",
                    "query": prompt,
                    "history": [],
                    "expected_task_type": orbit_task,
                    "source_label": label,
                    "source_dataset": HF_DATASET,
                    "feedback": _simulated_feedback(prompt, orbit_task, context.risk_level),
                    "orchestration_hints": hints,
                }
            )

    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    per_label = {}
    for rec in records:
        lb = rec["source_label"]
        per_label[lb] = per_label.get(lb, 0) + 1

    align_rate = heuristic_match / max(len(records), 1)

    SOURCE_META.write_text(
        f"""# Eval data sources

## Intent60k

[{HF_DATASET}](https://huggingface.co/datasets/{HF_DATASET}), CC-BY-4.0.

File: `data/intent60k_orbit_eval.jsonl`, {len(records)} real user prompts ({samples_per_label} max per upstream label).

`expected_task_type` comes from upstream intent labels mapped to ORBIT types. Heuristic vs human-labeled alignment is around ~40-50%.

`orchestration_hints.expected_behavior_rule` gives rule-based M/T/B expectations from risk/ambiguity.

### Label mapping

| Upstream | ORBIT `expected_task_type` |
|----------|----------------------------|
| CODING | coding |
| CHAT, BASIC | personal_assistant |
| REASONING | analytical |
| SIMPLE, TOOL | information_seeking |

### Build

```powershell
python scripts/build_eval_dataset.py
python scripts/build_eval_dataset.py --samples-per-label 600
```

### Per-label counts

{json.dumps(per_label, indent=2)}

## Bitext

Prebuilt: `data/bitext_orbit_eval.jsonl`

Lower heuristic task-type match (~20%); useful as a stress test.
""",
        encoding="utf-8",
    )

    print(f"Wrote {len(records)} examples -> {out_path}")
    print(f"  upstream heuristic alignment (subset): {align_rate:.1%}")
    for lb, n in sorted(per_label.items()):
        print(f"  {lb}: {n}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ORBIT eval JSONL from intent-classification-60k")
    parser.add_argument(
        "--samples-per-label",
        type=int,
        default=DEFAULT_SAMPLES_PER_LABEL,
        help=f"Max samples per upstream label (default {DEFAULT_SAMPLES_PER_LABEL})",
    )
    parser.add_argument("--output", type=Path, default=OUT_PATH, help="Output JSONL path")
    args = parser.parse_args()
    return build(args.samples_per_label, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
