---
name: orbit-orchestration
description: Personalized ORBIT orchestration for memory, tools, and behavior selection
---

# ORBIT Orchestration

## Pipeline

Context extraction → Thompson sampling over action triplets → Memory / Tool / Behavior → Prompt assembly → Reward + Bayesian update

## Usage

- `pre_llm_call` hook injects orchestration context every turn
- Manual tools: `orbit_orchestrate`, `orbit_record_feedback`, `orbit_show_state`

## Feedback

After a user rating, call `orbit_record_feedback` with the stored `feature_vector` and interaction metrics to update personalized weights.
