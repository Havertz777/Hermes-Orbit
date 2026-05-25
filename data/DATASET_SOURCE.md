# Eval data sources

## PAHF (primary)

[facebookresearch/PAHF](https://github.com/facebookresearch/PAHF), paper: [Learning Personalized Agents from Human Feedback](https://arxiv.org/html/2602.16173v1).

File: `data/pahf_orbit_eval.jsonl`, 8400 samples (3600 shopping + 4800 embodied).

Covers pre-action clarification, post-action feedback, memory update, and preference drift across a four-phase protocol.

| Domain | task_type | Tool route |
|--------|-----------|------------|
| Shopping | transactional | `product_select` |
| Embodied | personal_assistant | `physical_act` |

Phase 1/3 are learning phases (many rows without ground truth); Phase 2/4 are evaluation with preference drift.

Build: `python scripts/build_pahf_dataset.py`

## Intent60k

Build: `python scripts/build_eval_dataset.py` → `data/intent60k_orbit_eval.jsonl`

General intent classification; less aligned with continual personalization than PAHF.

## Bitext

Prebuilt: `data/bitext_orbit_eval.jsonl`

Lower heuristic task-type match (~20%); useful as a stress test.
