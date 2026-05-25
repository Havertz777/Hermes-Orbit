"""Tool schemas for ORBIT Hermes plugin."""

ORBIT_ORCHESTRATE = {
    "name": "orbit_orchestrate",
    "description": (
        "Run the ORBIT personalized orchestration pipeline on a user query. "
        "Extracts context, selects memory/tool/behavior policy via Thompson sampling, "
        "and returns the composed execution prompt."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "User task or query to orchestrate",
            },
            "history_json": {
                "type": "string",
                "description": "Optional JSON array of prior turns [{role, content}]",
            },
        },
        "required": ["query"],
    },
}

ORBIT_RECORD_FEEDBACK = {
    "name": "orbit_record_feedback",
    "description": (
        "Record user feedback for the last orchestration turn and perform Bayesian update "
        "on personalized orchestration weights."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "feature_vector_json": {
                "type": "string",
                "description": "JSON list of feature values phi(C,A) from orchestration",
            },
            "explicit_feedback": {
                "type": "number",
                "description": "User rating in [0,1] (thumbs up/down mapped to 1/0)",
            },
            "accepted_without_edit": {
                "type": "boolean",
                "description": "Whether user accepted output without edits",
            },
            "edited_tokens": {"type": "integer"},
            "response_length": {"type": "integer"},
            "clarification_feedback": {
                "type": "number",
                "description": "Clarification appropriateness: +1, 0, or -1",
            },
            "latency_seconds": {"type": "number"},
            "token_cost": {"type": "number"},
            "tool_execution_cost": {"type": "number"},
            "external_api_cost": {"type": "number"},
            "safety_risk": {"type": "number"},
        },
        "required": ["feature_vector_json", "explicit_feedback"],
    },
}

ORBIT_SHOW_STATE = {
    "name": "orbit_show_state",
    "description": "Show current ORBIT posterior mean weights and last orchestration metadata.",
    "parameters": {"type": "object", "properties": {}},
}
