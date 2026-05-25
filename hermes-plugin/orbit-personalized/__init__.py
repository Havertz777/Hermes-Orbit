"""ORBIT personalized agent — Hermes plugin registration."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from . import schemas, tools

logger = logging.getLogger(__name__)

_PLUGIN_DIR = Path(__file__).parent
_PROJECT_ROOT = _PLUGIN_DIR.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from orbit.pipeline import OrbitPipeline

_pipeline: OrbitPipeline | None = None
_enabled = True


def _get_pipeline() -> OrbitPipeline:
    global _pipeline
    if _pipeline is None:
        data_dir = _PROJECT_ROOT / "data"
        _pipeline = OrbitPipeline(questionnaire_path=data_dir / "questionnaire.json")
    return _pipeline


def _on_pre_llm_call(user_message: str, conversation_history: list | None = None, **kwargs):
    """Inject ORBIT orchestration context before each LLM turn."""
    del kwargs
    if not _enabled:
        return None

    try:
        history = conversation_history or []
        result = _get_pipeline().run(user_message, history)
        tools._LAST_TURN = result.to_dict()
        return {"context": _get_pipeline().format_hermes_context(result)}
    except Exception as exc:
        logger.exception("ORBIT pre_llm_call failed: %s", exc)
        return None


def _on_post_llm_call(user_message: str, assistant_response: str, **kwargs):
    """Store last turn metadata for optional feedback tooling."""
    del kwargs
    if tools._LAST_TURN is None:
        return None
    tools._LAST_TURN["last_user_message"] = user_message
    tools._LAST_TURN["last_assistant_response"] = assistant_response
    return None


def register(ctx):
    ctx.register_tool(
        name="orbit_orchestrate",
        toolset="orbit",
        schema=schemas.ORBIT_ORCHESTRATE,
        handler=tools.orbit_orchestrate,
    )
    ctx.register_tool(
        name="orbit_record_feedback",
        toolset="orbit",
        schema=schemas.ORBIT_RECORD_FEEDBACK,
        handler=tools.orbit_record_feedback,
    )
    ctx.register_tool(
        name="orbit_show_state",
        toolset="orbit",
        schema=schemas.ORBIT_SHOW_STATE,
        handler=tools.orbit_show_state,
    )

    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    ctx.register_hook("post_llm_call", _on_post_llm_call)

    skills_dir = _PLUGIN_DIR / "skills"
    if skills_dir.exists():
        for child in sorted(skills_dir.iterdir()):
            skill_md = child / "SKILL.md"
            if child.is_dir() and skill_md.exists():
                ctx.register_skill(child.name, skill_md)
