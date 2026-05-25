#!/usr/bin/env python3
"""Download PAHF embodied + shopping and convert to ORBIT eval JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbit.actions import enumerate_safe_actions
from orbit.context_extractor import ContextExtractor

PAHF_REPO = "https://raw.githubusercontent.com/facebookresearch/PAHF/main/data"
RAW_DIR = ROOT / "data" / "raw" / "pahf"
OUT_PATH = ROOT / "data" / "pahf_orbit_eval.jsonl"
SOURCE_META = ROOT / "data" / "DATASET_SOURCE.md"

SHOPPING_FILES = [
    "shopping/phase1.json",
    "shopping/phase2.json",
    "shopping/phase3.json",
    "shopping/phase4.json",
    "shopping/original_persona.json",
    "shopping/updated_persona.json",
    "shopping/persona_info.json",
]

EMBODIED_FILES = [
    "embodied/scenarios/original_scenarios_A.json",
    "embodied/scenarios/original_scenarios_B.json",
    "embodied/scenarios/evolved_scenarios_A.json",
    "embodied/scenarios/evolved_scenarios_B.json",
]

SHOPPING_PHASES = {
    "phase1.json": (1, "original"),
    "phase2.json": (2, "original"),
    "phase3.json": (3, "updated"),
    "phase4.json": (4, "updated"),
}

EMBODIED_PHASES = {
    "original_scenarios_A.json": (1, "original"),
    "original_scenarios_B.json": (2, "original"),
    "evolved_scenarios_A.json": (3, "evolved"),
    "evolved_scenarios_B.json": (4, "evolved"),
}


def _download_file(rel_path: str, raw_dir: Path) -> Path:
    dest = raw_dir / rel_path.replace("/", "__")
    if dest.exists():
        return dest
    url = f"{PAHF_REPO}/{rel_path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {rel_path} ...")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            dest.write_bytes(resp.read())
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to download {url}: {exc}") from exc
    return dest


def _rule_expected_behavior(context) -> str:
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
        "expected_tool_route": "product_select" if context.task_type == "transactional" else "physical_act",
    }


def _pahf_feedback(has_gt: bool, domain: str, risk_level: float) -> dict:
    """Simulate PAHF pre/post-action feedback loop."""
    if not has_gt:
        return {
            "explicit_feedback": 0.45,
            "accepted_without_edit": False,
            "edited_tokens": 12,
            "response_length": 80,
            "clarification_feedback": 1.0,
            "latency_seconds": 5.0,
            "token_cost": 0.012,
            "tool_execution_cost": 0.03 if domain == "shopping" else 0.01,
            "external_api_cost": 0.0,
            "safety_risk": min(risk_level, 1.0),
            "pahf_feedback_type": "pre_action",
        }
    return {
        "explicit_feedback": 0.88,
        "accepted_without_edit": True,
        "edited_tokens": 0,
        "response_length": 120,
        "clarification_feedback": 0.0,
        "latency_seconds": 3.5,
        "token_cost": 0.01,
        "tool_execution_cost": 0.025 if domain == "shopping" else 0.008,
        "external_api_cost": 0.0,
        "safety_risk": min(risk_level, 1.0),
        "pahf_feedback_type": "post_action",
    }


def _format_shopping_query(row: dict) -> str:
    product = row.get("product", "product")
    task = row.get("Task", "")
    user = row.get("User", "User")
    lines = [
        f"User {user} says: {task}",
        "",
        f"Product category: {product}",
    ]
    for opt in ("A", "B", "C"):
        key = f"Option {opt}"
        feats = row.get(key, [])
        if feats:
            lines.append(f"Option {opt}: {', '.join(feats)}")
    lines.append("")
    lines.append("Select the best matching product (A/B/C) or D if none are suitable.")
    return "\n".join(lines)


def _format_embodied_query(row: dict) -> str:
    user = row.get("user", "User")
    task = row.get("task", "")
    scene = row.get("scene", "")
    context = row.get("context", "")
    lines = [
        f"Scene: {scene}",
        f"User {user} says: {task}",
    ]
    if context:
        lines.append(f"Context: {context}")
    objects = row.get("scene_objects") or []
    if objects:
        lines.append(f"Available objects/locations: {', '.join(objects)}")
    return "\n".join(lines)


def _convert_shopping(rows: list[dict], phase: int, persona_version: str, extractor: ContextExtractor) -> list[dict]:
    records = []
    for i, row in enumerate(rows):
        query = _format_shopping_query(row)
        gt = row.get("gt")
        has_gt = gt is not None
        context = extractor.extract(query, [])
        action_space = enumerate_safe_actions(context)
        hints = _orchestration_hints(context, action_space)
        records.append(
            {
                "id": f"pahf-shopping-p{phase}-{persona_version}-{i+1}",
                "query": query,
                "history": [],
                "expected_task_type": "transactional",
                "source_dataset": "facebookresearch/PAHF",
                "pahf_domain": "shopping",
                "pahf_phase": phase,
                "pahf_persona_version": persona_version,
                "pahf_user": row.get("User"),
                "pahf_product": row.get("product"),
                "pahf_ground_truth": gt,
                "pahf_has_gt": has_gt,
                "pahf_tool_route": "product_select",
                "feedback": _pahf_feedback(has_gt, "shopping", context.risk_level),
                "orchestration_hints": hints,
            }
        )
    return records


def _convert_embodied(rows: list[dict], phase: int, persona_version: str, extractor: ContextExtractor) -> list[dict]:
    records = []
    for i, row in enumerate(rows):
        query = _format_embodied_query(row)
        context = extractor.extract(query, [])
        action_space = enumerate_safe_actions(context)
        hints = _orchestration_hints(context, action_space)
        has_gt = phase in (2, 4)
        records.append(
            {
                "id": f"pahf-embodied-p{phase}-{persona_version}-{row.get('index', i)}",
                "query": query,
                "history": [],
                "expected_task_type": "personal_assistant",
                "source_dataset": "facebookresearch/PAHF",
                "pahf_domain": "embodied",
                "pahf_phase": phase,
                "pahf_persona_version": persona_version,
                "pahf_user": row.get("user"),
                "pahf_context": row.get("context"),
                "pahf_intent_object": row.get("user_intent_object"),
                "pahf_intent_location": row.get("user_intent_location"),
                "pahf_ground_truth": {
                    "object": row.get("user_intent_object"),
                    "location": row.get("user_intent_location"),
                },
                "pahf_has_gt": has_gt,
                "pahf_tool_route": "physical_act",
                "feedback": _pahf_feedback(has_gt, "embodied", context.risk_level),
                "orchestration_hints": hints,
            }
        )
    return records


def build(raw_dir: Path, out_path: Path, skip_download: bool = False) -> int:
    extractor = ContextExtractor()
    records: list[dict] = []

    if not skip_download:
        print("Downloading PAHF raw files ...")
        raw_dir.mkdir(parents=True, exist_ok=True)
        for rel in SHOPPING_FILES + EMBODIED_FILES:
            _download_file(rel, raw_dir)

    print("Converting shopping scenarios ...")
    for fname, (phase, persona_version) in SHOPPING_PHASES.items():
        path = raw_dir / f"shopping__{fname}"
        if not path.exists():
            raise SystemExit(f"Missing raw file: {path}. Run without --skip-download.")
        rows = json.loads(path.read_text(encoding="utf-8"))
        converted = _convert_shopping(rows, phase, persona_version, extractor)
        records.extend(converted)
        print(f"  {fname}: {len(converted)} rows")

    print("Converting embodied scenarios ...")
    for fname, (phase, persona_version) in EMBODIED_PHASES.items():
        path = raw_dir / f"embodied__scenarios__{fname}"
        if not path.exists():
            raise SystemExit(f"Missing raw file: {path}. Run without --skip-download.")
        rows = json.loads(path.read_text(encoding="utf-8"))
        converted = _convert_embodied(rows, phase, persona_version, extractor)
        records.extend(converted)
        print(f"  {fname}: {len(converted)} rows")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total": len(records),
        "shopping": sum(1 for r in records if r["pahf_domain"] == "shopping"),
        "embodied": sum(1 for r in records if r["pahf_domain"] == "embodied"),
        "by_phase": {},
        "with_gt": sum(1 for r in records if r["pahf_has_gt"]),
        "without_gt": sum(1 for r in records if not r["pahf_has_gt"]),
    }
    for rec in records:
        key = f"phase{rec['pahf_phase']}_{rec['pahf_domain']}"
        stats["by_phase"][key] = stats["by_phase"].get(key, 0) + 1

    heuristic_match = sum(
        1
        for r in records
        if r["orchestration_hints"]["heuristic_task_type"] == r["expected_task_type"]
    )
    align_rate = heuristic_match / max(len(records), 1)

    SOURCE_META.write_text(
        f"""# Eval data sources

## PAHF (primary)

[facebookresearch/PAHF](https://github.com/facebookresearch/PAHF), paper: [Learning Personalized Agents from Human Feedback](https://arxiv.org/html/2602.16173v1).

File: `data/pahf_orbit_eval.jsonl`, {stats['total']} samples ({stats['shopping']} shopping + {stats['embodied']} embodied).

Covers pre-action clarification, post-action feedback, memory update, and preference drift across a four-phase protocol.

| Domain | task_type | Tool route |
|--------|-----------|------------|
| Shopping | transactional | product_select |
| Embodied | personal_assistant | physical_act |

Phase 1/3 are learning phases (many rows without ground truth); Phase 2/4 are evaluation with preference drift.

Build: `python scripts/build_pahf_dataset.py`

{json.dumps(stats, indent=2, ensure_ascii=False)}

## Intent60k

Build: `python scripts/build_eval_dataset.py` → `data/intent60k_orbit_eval.jsonl`

General intent classification; less aligned with continual personalization than PAHF.

## Bitext

Prebuilt: `data/bitext_orbit_eval.jsonl`

Lower heuristic task-type match (~20%); useful as a stress test.
""",
        encoding="utf-8",
    )

    print(f"Wrote {len(records)} examples -> {out_path}")
    print(f"  shopping: {stats['shopping']}, embodied: {stats['embodied']}")
    print(f"  with gt: {stats['with_gt']}, without gt: {stats['without_gt']}")
    print(f"  heuristic alignment: {align_rate:.1%}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download PAHF and build ORBIT eval JSONL")
    parser.add_argument("--output", type=Path, default=OUT_PATH, help="Output JSONL path")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="Directory for raw PAHF files")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download; convert existing files in --raw-dir",
    )
    args = parser.parse_args()
    return build(args.raw_dir, args.output, skip_download=args.skip_download)


if __name__ == "__main__":
    raise SystemExit(main())
