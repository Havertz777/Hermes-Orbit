# ORBIT offline experiment guide

Evaluating ORBIT orchestration against PAHF Embodied + Shopping benchmarks.

## Dataset

From [facebookresearch/PAHF](https://github.com/facebookresearch/PAHF), paper: [Learning Personalized Agents from Human Feedback](https://arxiv.org/html/2602.16173v1).

PAHF covers pre-action clarification, post-action feedback, memory update, and preference drift across a four-phase protocol.

Tool routes:
- Shopping → `product_select` (pick A/B/C or D to pass)
- Embodied → `physical_act` (fetch/place actions)

PAHF rows carry extra fields: `pahf_domain`, `pahf_phase`, `pahf_ground_truth`, `pahf_has_gt`, `pahf_tool_route`.

## Running

```powershell
pip install -r requirements.txt

python scripts/build_pahf_dataset.py     # download PAHF → JSONL
python scripts/init_user_theta.py         # questionnaire → theta
python scripts/evaluate.py --output data/eval_results_pahf.json         # full run
python scripts/evaluate.py --max-samples 50 --output data/eval_results_pahf_smoke.json  # smoke
```

## Metrics

- `task_type_accuracy` — heuristic prediction vs PAHF-mapped task type
- `behavior_rule_match_rate` — whether selected behavior matches risk/ambiguity rules
- `behavior_policy_valid_rate` — whether behavior is within safe action space
- `behavior_mode_distribution` — direct / clarify / confirm breakdown

## Other datasets

```powershell
python scripts/build_eval_dataset.py  # Intent60k
python scripts/evaluate.py --dataset data/intent60k_orbit_eval.jsonl
python scripts/evaluate.py --dataset data/sample_dataset.jsonl  # smoke test
```

## Files

| path | purpose |
|---|---|
| `scripts/build_pahf_dataset.py` | download PAHF, build JSONL |
| `scripts/evaluate.py` | offline eval |
| `data/raw/pahf/` | raw PAHF JSON cache |
| `data/DATASET_SOURCE.md` | data details |
| `orbit/context_extractor.py` | heuristic rules |
