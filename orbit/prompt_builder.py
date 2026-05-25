"""Assemble LLM prompt from pipeline outputs."""

from __future__ import annotations


def build_prompt(
    query: str,
    memory_context: list[str],
    tool_result: str | None,
    behavior_prompt: str,
    *,
    orchestration_summary: str = "",
) -> str:
    memory_block = "\n".join(f"- {m}" for m in memory_context) if memory_context else "- (none)"
    tool_block = tool_result or "(none)"

    return f"""
You are Hermes, a personalized assistant.

User Task:
{query}

Decision Context:
{orchestration_summary}

Relevant Memory:
{memory_block}

Tool Evidence:
{tool_block}

Behavior Policy:
{behavior_prompt}

Response Rules:
- Answer the user directly and concretely.
- Use the memory and tool evidence only when relevant.
- If the policy says clarify, ask only the minimum necessary question(s).
- If the policy says confirm, clearly request confirmation before any execution.
- Prefer concise, useful output over generic explanations.

Generate the next response.
""".strip()
