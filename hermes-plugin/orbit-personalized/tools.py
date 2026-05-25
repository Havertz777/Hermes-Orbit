"""Hermes tool handlers for ORBIT plugin."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root so `orbit` package is importable when plugin is symlinked/copied
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from orbit.pipeline import OrbitPipeline
from orbit.reward import InteractionMetrics

_PIPELINE: OrbitPipeline | None = None
_LAST_TURN: dict | None = None


def _pipeline() -> OrbitPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        data_dir = _PROJECT_ROOT / "data"
        _PIPELINE = OrbitPipeline(
            questionnaire_path=data_dir / "questionnaire.json",
        )
    return _PIPELINE


def orbit_orchestrate(args: dict, **kwargs) -> str:
    del kwargs
    global _LAST_TURN
    query = (args.get("query") or "").strip()
    if not query:
        return json.dumps({"error": "query is required"})

    history = []
    raw_history = args.get("history_json")
    if raw_history:
        try:
            history = json.loads(raw_history)
        except json.JSONDecodeError:
            return json.dumps({"error": "history_json must be valid JSON array"})

    result = _pipeline().run(query, history)
    _LAST_TURN = result.to_dict()
    return json.dumps({"success": True, "result": _LAST_TURN})


def orbit_record_feedback(args: dict, **kwargs) -> str:
    del kwargs
    try:
        phi = json.loads(args.get("feature_vector_json", "[]"))
    except json.JSONDecodeError:
        return json.dumps({"error": "feature_vector_json must be valid JSON list"})

    metrics = InteractionMetrics(
        explicit_feedback=float(args.get("explicit_feedback", 0.5)),
        accepted_without_edit=bool(args.get("accepted_without_edit", True)),
        edited_tokens=int(args.get("edited_tokens", 0)),
        response_length=int(args.get("response_length", 1)),
        clarification_feedback=float(args.get("clarification_feedback", 0.0)),
        latency_seconds=float(args.get("latency_seconds", 1.0)),
        token_cost=float(args.get("token_cost", 0.0)),
        tool_execution_cost=float(args.get("tool_execution_cost", 0.0)),
        external_api_cost=float(args.get("external_api_cost", 0.0)),
        safety_risk=float(args.get("safety_risk", 0.0)),
    )

    reward_info = _pipeline().record_feedback(phi, metrics)
    return json.dumps({"success": True, "reward": reward_info})


def orbit_show_state(args: dict, **kwargs) -> str:
    del kwargs
    pipe = _pipeline()
    return json.dumps(
        {
            "success": True,
            "theta": pipe.controller.model.to_dict(),
            "last_turn": _LAST_TURN,
            "state_dir": str(pipe.state_dir),
        }
    )
