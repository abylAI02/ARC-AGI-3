# QAHS V3.4 — Evidence-Gated Arbitration

V3.4 is a new experimental condition layered on the frozen S5 production benchmark. It does **not** modify the V3.2 or V3.3 files.

## Core rule

The LLM and QAHS each propose a first action. Both actions are then re-scored using the same posterior-supported planner evidence **without an LLM agreement bonus**. The LLM is the default decision source. QAHS overrides only if:

`QAHS_evidence_score - LLM_evidence_score >= override_margin`

The production default is `override_margin = 0.08`.

This is deliberately conservative: QAHS must earn an override rather than participate in every decision.

## Evidence score

The arbiter reuses the V3.2 planning criteria for the current mode (explore, goal-discrimination, exploit): solve probability, information gain, goal progress, novelty, visible geometric progress, and plan cost. It evaluates the best available posterior-supported plan beginning with each proposed first action.

No hidden true-world rule or true symbol mapping is used by the arbiter.

## Run

```bash
bash CHECK_ENV.sh
bash RUN_ARBITRATION_PAPER.sh
```

For Claude:

```bash
export ANTHROPIC_API_KEY=...
PROVIDER=anthropic MODEL=<your-Claude-model-id> bash RUN_ARBITRATION_PAPER.sh
```

To test sensitivity without changing code:

```bash
OVERRIDE_MARGIN=0.05 bash RUN_ARBITRATION_PAPER.sh
OVERRIDE_MARGIN=0.12 bash RUN_ARBITRATION_PAPER.sh
```

Do not tune the margin on the frozen paper outcomes if the result will be reported as confirmatory. Use a development set for threshold selection, then freeze it before evaluation.

## Telemetry

Every decision records:
- LLM action and QAHS action
- evidence score for each
- QAHS advantage
- decision (`agreement`, `llm_defer`, `qahs_override`)
- component metrics for each action
- override/defer rates over disagreements

## Interpretation

V3.4 tests whether selective arbitration preserves strong native LLM decisions while allowing QAHS to intervene when its posterior-supported planning evidence is materially stronger.
