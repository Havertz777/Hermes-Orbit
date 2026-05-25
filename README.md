# ORBIT → Hermes

ORBIT (**O**nline **R**einforcement-learning **B**ayesian **I**nference for **T**ask-orchestration) — a personalized agent orchestration system that continuously learns *how* to assist each user, not just *what* to answer. It ships as a plugin for the Hermes Agent framework.

## Motivation

General-purpose LLM agents treat every query the same way — same tool routing, same memory retrieval strategy, same interaction style. This is inefficient and impersonal. A user who wants quick, direct code edits should not be asked "are you sure?" on every file write. A user planning a complex trip should not get a terse one-liner. A risk-averse user handling financial transactions needs confirmation gates that a power user would find annoying.

ORBIT learns each user's preferences online and adapts the agent's **orchestration policy** — *which tools to invoke, which memories to retrieve, and how to interact* — on a per-query basis, using Bayesian inference with Thompson sampling.

## High-Level Design Goals

1. **Zero cold-start friction** — an optional onboarding questionnaire seeds the model; without it, ORBIT starts with a neutral prior and learns from feedback.
2. **Continuous personalization** — every interaction produces a scalar reward signal; the posterior updates after each turn, so the agent improves without retraining.
3. **Safety-gated exploration** — the action space is pruned by context-aware safety rules *before* scoring. High-risk or execution-bearing queries can never receive a `direct` behavior mode.
4. **Cost-aware decisions** — the utility function trades off latency, API cost, and interruption burden against task success, so the policy internalizes resource constraints.
5. **Transparent state** — all learned parameters live in `~/.hermes/orbit-state/theta.json`; users can inspect, edit, or delete them at any time.

---

## Algorithm — How ORBIT Works

### Overview

ORBIT formulates agent orchestration as a **contextual bandit problem**. At each turn *t*:

1. A **context vector** *C_t* is extracted from the user's query and conversation history.
2. A **posterior distribution** over preference weights *θ* (theta) is maintained via Bayesian linear regression.
3. A **Thompson sample** *θ̃* is drawn from the posterior.
4. The **safe action space** is enumerated — all *(M, T, B)* triplets that are valid given *C_t*.
5. Each candidate action is scored by *θ̃·φ(C_t, A)*, where *φ* is an 18-dimensional hand-crafted feature map.
6. The highest-scoring action is selected and executed.
7. After the LLM responds, a **scalar reward** *Y_t* is computed from interaction metrics.
8. The posterior is **updated** via a Bayesian linear regression step using *(φ_t, Y_t)*.

### Step 1 — Context Extraction (6-Dimensional)

`orbit/context_extractor.py`

Given the raw query string and recent conversation history, the `ContextExtractor` produces a structured context vector *C_t* with six dimensions:

| Dimension | Type | Meaning |
|---|---|---|
| `task_type` | categorical (10 values) | The inferred intent: `coding`, `information_seeking`, `transactional`, `scheduling`, `communication`, `analytical`, `planning`, `creative`, `document_editing`, `personal_assistant` |
| `risk_level` | float [0, 1] | Composite risk from execution-risk, financial-risk, and privacy-risk keyword hits, combined via a noisy-OR model. Task type adds a prior (e.g. `transactional` → +0.82 base risk). |
| `ambiguity` | float [0, 1] | How under-specified the query is. Computed from domain-specific completeness checks (e.g. scheduling queries need date + time + location; missing dimensions raise ambiguity). |
| `needs_external_info` | bool | Whether the query requires fresh/live information (news, weather, latest prices, etc.). |
| `execution_required` | bool | Whether the query implies a side-effect action (send, book, deploy, submit, etc.). |
| `tool_complexity` | float [0, 1] | Estimated number of tool categories needed, normalized to [0,1]. |

Task type detection uses a weighted keyword-matching system with Chinese-English bilingual keyword tables and a tie-breaking hierarchy that prefers operational tasks (transactional, scheduling) over generic ones (personal_assistant).

### Step 2 — Action Space (M, T, B Triplets)

`orbit/actions.py`

Every orchestration decision is a triplet *A_t = (M, T, B)*:

| Component | Options | Meaning |
|---|---|---|
| **M** — Memory mode | `none`, `recent`, `semantic`, `preference`, `hybrid` | Which memory retrieval strategy to use |
| **T** — Tool mode | `none`, `web`, `code`, `browser`, `file` | Which external tool category to route to |
| **B** — Behavior mode | `direct`, `clarify`, `confirm` | How the agent should interact with the user |

The full cross-product is 5×5×3 = 75 combinations, but the action space is **pruned before scoring** using context-dependent safety rules:

- **Risk ≥ 0.8** → only `confirm` behavior is allowed.
- **Risk ≥ 0.6 or execution_required** → behavior is locked to `confirm`.
- **Ambiguity ≥ 0.5 and risk < 0.5** → `direct` is removed, `clarify` is added if missing.
- **No external info needed** → tool modes limited to `{none, code, file}`.
- **External info needed** → `none` tool mode is removed.
- **`task_type=coding`** → tools limited to `{code, file, none}`.
- **`task_type=transactional`** → `direct` behavior is forbidden regardless of risk.
- **`task_type=personal_assistant/communication/scheduling`** → memory modes limited to preference-aware options.

A final `_prefer_actions` pass boosts actions that align with the context (e.g. `web` when external info is needed, `confirm` when execution is required). If the safe set is empty, a conservative fallback `(recent, none, direct)` is returned.

### Step 3 — Feature Map φ(C, A)

`orbit/feature_map.py`

Each candidate action is encoded into an **18-dimensional feature vector** that captures context features, action features, and their interactions:

**Context features (5 dims):** `ambiguity`, `risk_level`, `needs_external_info`, `tool_complexity`, `execution_required`

**Action features (5 dims):** `uses_web`, `uses_memory`, `uses_clarify`, `uses_confirmation`, `uses_multi_tool`

**Interaction features (5 dims):** `ambiguity × clarify`, `risk × confirmation`, `external × web`, `complexity × multi_tool`, `execution × confirmation`

**Operational proxies (3 dims):** `predicted_latency` (heuristic based on tool + memory mode), `api_cost` (heuristic based on tool + memory mode), `interruption_burden` (clarify cost + 0.5×confirm cost)

These hand-crafted interaction terms inject domain knowledge: for example, the `risk × confirmation` term means that when risk is high, actions with confirmation get a proportionally higher utility boost (or penalty, depending on the learned weight).

### Step 4 — Thompson Sampling with Bayesian Linear Model

`orbit/bayesian.py`, `orbit/orbit_controller.py`

ORBIT maintains a **Bayesian linear regression model** over the 18-dimensional weight vector *θ*:

- **Prior:** *θ ~ N(0, I)* — a neutral Gaussian prior centered at zero.
- **Posterior:** after observing feature-reward pairs *(φ_1, Y_1), ..., (φ_t, Y_t)*, the posterior is Gaussian with mean *μ_t* and precision matrix *Λ_t*, updated via standard Bayesian linear regression with known noise variance *σ² = 0.25*:

```
Λ_t = Λ_{t-1} + φ_t·φ_t^T / σ²
μ_t = Λ_t^{-1} · (Λ_{t-1}·μ_{t-1} + φ_t·Y_t / σ²)
```

At decision time, a weight vector *θ̃ ~ N(μ_t, Λ_t^{-1})* is sampled (Thompson sampling). Each safe action *A* is scored by the linear utility:

```
U(C_t, A) = θ̃ · φ(C_t, A) + prior_bonus(C_t, A)
```

The **prior_bonus** term (`_action_prior`) adds small fixed bonuses for context-action alignment (e.g. +0.15 for `web` when external info is needed, +0.2 for `confirm` when execution is required). These are small relative to the learned weights (~0.5–2.0 after a few updates) and primarily help break ties early in learning.

The action with the highest utility is selected. Thompson sampling provides natural exploration: actions with uncertain (high-variance) weights get sampled in their optimistic tails, while well-estimated actions converge to their true mean.

### Step 5 — Reward Computation

`orbit/reward.py`

After the LLM generates a response, an **interaction metric vector** is collected:

| Metric | Source | Range |
|---|---|---|
| `explicit_feedback` | User thumbs-up/down or rating | [0, 1] |
| `acceptance` | 1.0 if response used without edits, 0.0 otherwise | {0, 1} |
| `correction_cost` | `edited_tokens / max(response_length, 1)` | [0, 1] |
| `clarification_feedback` | Was the clarification helpful? | [0, 1] |
| `latency_penalty` | `log(1 + latency_seconds)` | [0, ~] |
| `resource_overhead` | Sum of token, tool, and API costs | [0, ~] |
| `safety_risk` | Did the response trigger a safety concern? | [0, 1] |

The scalar reward *Y_t* is a weighted sum:

```
Y = 0.35·feedback + 0.20·acceptance - 0.15·correction_cost
    + 0.10·clarification - 0.10·latency_penalty
    - 0.10·resource_overhead - 0.05·safety_risk
```

The reward is clipped to approximately [-1, 1] in practice. Positive rewards reinforce the chosen action for similar future contexts; negative rewards suppress it.

### Step 6 — Bayesian Update

The feature vector *φ_t* of the selected action and the scalar reward *Y_t* are fed into the Bayesian linear regression update. The precision matrix and posterior mean are updated, then persisted to `~/.hermes/orbit-state/theta.json`.

Over tens to hundreds of interactions, the posterior mean *μ* converges to a weight vector that encodes the user's stable preferences — for example, a user who consistently accepts direct responses will see `uses_direct` receive positive weight, while a user who frequently edits outputs will see `correction_cost`-related features shift toward clarifying behavior.

### Cold Start & Questionnaire

`orbit/preferences.py`, `data/questionnaire.json`

On first run, ORBIT can seed the posterior from a JSON questionnaire:

```json
{
  "preferences": {
    "clarification_tolerance": 0.8,
    "risk_aversion": 0.3,
    "fresh_info_preference": 0.6,
    "memory_reliance": 0.5,
    "speed_priority": 0.9,
    "cost_sensitivity": 0.2
  }
}
```

Each Likert-scale answer (0–1) nudges the prior mean of the corresponding feature weight. A higher `speed_priority` pushes `predicted_latency` and `interruption_burden` weights negative, making the model prefer fast, direct actions. A higher `risk_aversion` pushes `uses_confirmation` positive.

Without a questionnaire, the model starts from the neutral prior *θ ~ N(0, I)* and learns purely from interaction feedback.

---

## Pipeline (End-to-End Flow)

`orbit/pipeline.py`

```
User Query + History
        │
        ▼
┌─────────────────────┐
│ 1. ContextExtractor │  → C_t (6-dim context vector)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│ 2. OrbitController  │  → A_t = (M, T, B) via Thompson sampling
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│ 3. MemoryManager    │  → retrieve relevant context per M
│    ToolRouter       │  → route to tools per T
│    BehaviorPolicy   │  → generate interaction prompt per B
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│ 4. PromptBuilder    │  → assemble final LLM prompt
└─────────────────────┘
        │
        ▼
    LLM Response
        │
        ▼
┌─────────────────────┐
│ 5. Reward + Update  │  → compute Y_t, Bayesian update, save theta
└─────────────────────┘
```

Each stage produces intermediate artifacts that are logged in the pipeline result metadata for observability.

---

## Project Structure

```
hermes agent/
├── orbit/                          # Core algorithm (pure Python, no framework deps)
│   ├── context_extractor.py        # 6D context extraction (bilingual keyword rules)
│   ├── orbit_controller.py         # Thompson sampling over safe actions
│   ├── bayesian.py                 # Bayesian linear model (posterior + update)
│   ├── actions.py                  # Safe action enumeration (M,T,B triplets)
│   ├── feature_map.py              # 18D feature map φ(C, A)
│   ├── reward.py                   # Scalar reward Y_t from interaction metrics
│   ├── pipeline.py                 # End-to-end orchestration pipeline
│   ├── memory_manager.py           # Memory retrieval (5 modes)
│   ├── tool_router.py              # Tool dispatch (5 modes)
│   ├── behavior_policy.py          # Behavior prompt generation (3 modes)
│   ├── prompt_builder.py           # LLM prompt assembly
│   ├── preferences.py              # Questionnaire → theta initialization
│   └── types.py                    # Shared dataclasses
│
├── hermes-plugin/
│   └── orbit-personalized/         # Hermes plugin (hooks + tools + skill)
│
├── data/
│   ├── questionnaire.json          # Onboarding preferences
│   ├── DATASET_SOURCE.md           # Eval dataset documentation
│   └── raw/pahf/                   # Cached PAHF data
│
├── scripts/
│   ├── build_pahf_dataset.py       # PAHF download + JSONL build
│   ├── build_eval_dataset.py       # Intent60k eval build
│   ├── evaluate.py                 # Offline evaluation runner
│   ├── init_user_theta.py          # Questionnaire → theta.json
│   └── install_to_hermes.ps1       # Hermes plugin installer
│
├── docs/
│   └── EXPERIMENT_GUIDE.md         # Detailed eval instructions
│
└── requirements.txt
```

---

## How Personalization Manifests

Over time, ORBIT learns to adjust the agent's behavior in these concrete ways:

- **Interaction style** — a user who never edits responses gets more `direct` behavior; a user who frequently corrects gets more `clarify` prompts.
- **Tool selection** — a developer gets `code`/`file` tools by default; a researcher gets `web`/`browser` tools.
- **Memory depth** — a user who references past conversations gets `semantic` or `hybrid` memory; a user who treats each query as standalone gets `recent` or `none`.
- **Confirmation gates** — risk-tolerant users skip confirmation on moderate-risk actions; risk-averse users get confirmation even on low-risk execution.
- **Latency vs. thoroughness** — speed-prioritizing users get lightweight tool chains; thoroughness-prioritizing users get multi-tool + hybrid memory.

All of this is learned per-user from implicit signals (acceptance, edits, latency) — no explicit labeling required after the optional questionnaire.

---

## Offline Evaluation

Uses [PAHF](https://github.com/facebookresearch/PAHF) (facebookresearch/PAHF) Embodied + Shopping benchmarks for continual personalization evaluation. PAHF covers pre-action clarification, post-action feedback, memory update, and preference drift across a four-phase protocol.

```powershell
pip install -r requirements.txt
python scripts/build_pahf_dataset.py
python scripts/init_user_theta.py
python scripts/evaluate.py --output data/eval_results_pahf.json
```

### Evaluation Metrics

| Metric | What it Measures |
|---|---|
| `task_type_accuracy` | Whether the heuristically detected task type matches the PAHF-mapped ground truth |
| `behavior_rule_match_rate` | Whether the selected behavior mode aligns with risk/ambiguity safety rules |
| `behavior_policy_valid_rate` | Whether the selected action falls within the pruned safe action space |
| `behavior_mode_distribution` | Empirical breakdown of direct / clarify / confirm selections |

Additional datasets: Intent60k (general intent classification) and Bitext (stress test with ~20% heuristic match rate).

See [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md) and [data/DATASET_SOURCE.md](data/DATASET_SOURCE.md) for details.

---

## Hermes Integration

### Setup

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_to_hermes.ps1
hermes
```

Run `/plugins` in Hermes — you should see `orbit-personalized`.

### Plugin Hooks & Tools

| Hook / Tool | What It Does |
|---|---|
| `pre_llm_call` | Injects ORBIT context into every turn automatically |
| `orbit_orchestrate` | Runs the full pipeline on a query manually |
| `orbit_record_feedback` | Records interaction feedback + triggers Bayesian update |
| `orbit_show_state` | Displays current θ (posterior mean) and last turn metadata |

### State Management

- **State directory:** `%USERPROFILE%\.hermes\orbit-state\`
- **Learned weights:** `theta.json` — the posterior mean *μ* and precision matrix *Λ*
- **Stored preferences:** `preferences.json` — accumulated user preference signals
- **Reset:** Delete `~/.hermes/orbit-state/theta.json` to revert to the prior
- **Re-seed:** Edit `data/questionnaire.json` and re-run `python scripts/init_user_theta.py`

---

## Key Design Decisions

### Why Thompson sampling instead of ε-greedy or UCB?

Thompson sampling provides **density-matched exploration** — it explores actions proportionally to their probability of being optimal under the posterior. This is more sample-efficient than ε-greedy (which explores uniformly) and handles correlated arms naturally through the multivariate Gaussian posterior, unlike independent UCB bounds.

### Why a linear model instead of a neural net?

The 18-dimensional hand-crafted feature map is interpretable (every weight has semantic meaning), sample-efficient (converges in tens of interactions, not thousands), and trivially debuggable (users can inspect `theta.json` and understand why the agent behaves as it does). A neural net would be opaque and data-hungry for a per-user personalization setting.

### Why heuristic context extraction instead of an LLM call?

Calling an LLM to extract context before calling an LLM to answer adds latency and cost. The bilingual keyword-rule system runs in microseconds with zero API cost and achieves sufficient accuracy for the downstream decision (validated in offline eval). The Thompson sampling layer is robust to moderate context noise.

### Safety-first pruning

The action space is pruned by deterministic safety rules *before* the learned model scores actions. This means even if the posterior drifts into a region that would prefer `direct` behavior on high-risk queries, the system will never select it. Learned preferences operate within a hard safety envelope.

---

## Dependencies

- `numpy` — linear algebra for Bayesian posterior updates and Thompson sampling
- Hermes Agent framework — plugin host

No PyTorch, no vector DB (optional), no LLM SDK dependency in the core algorithm.
