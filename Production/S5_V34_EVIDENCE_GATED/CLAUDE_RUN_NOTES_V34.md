# Claude on QAHS V3.4 evidence-gated S5: setup and notes

The professor's V3.4 package (`QAHS_V34_EVIDENCE_GATED_S5_PRODUCTION_READY_TO_RUN.zip`, kept
here), added the same way as V3.3: as released, plus the same Anthropic adapter fix.

## What V3.4 changes

- Adds the `arbitration` condition (`evidence_gated_qahs_s5.py`). The LLM's action is the default;
  QAHS proposes its own action independently (`--qahs-proposal-llm-weight 0`) and overrides only
  when its evidence score beats the LLM's by at least `--override-margin` (0.08). Both actions are
  scored with the same V3.2 planning criteria and no LLM-agreement bonus.
- `run_s5_benchmark.py` gains the condition and three flags. All other files are byte-identical
  to V3.3 (`qahs_s5.py`, `stronger_ai.py`, manifest, metric spec). All files match
  `release_audit_v34.json`.
- So the V3.2 Claude LLM-only and QAHS reports in `../S5_16M_STRONGER_AI_PRODUCTION/` remain
  valid baselines; only `arbitration` needs new runs.

## The one change: the Anthropic adapter

`stronger_ai.py` is patched exactly as for the V3.2 and V3.3 Claude runs and is byte-identical to
`../S5_16M_STRONGER_AI_PRODUCTION/stronger_ai.py`: no `temperature`, `max_tokens` 16000, effort
medium, the reply schema the Ollama path sends Qwen.

## Run

Do not reuse `RUN_ARBITRATION_PAPER.sh` with `PROVIDER=anthropic`: it writes to Qwen's paths with
`--resume`. `RUN_ARBITRATION_CLAUDE.sh` has the same flags with Claude output paths, a resume guard,
and a check that the compared reports share model and benchmark:

```bash
export ANTHROPIC_API_KEY=...
bash RUN_ARBITRATION_CLAUDE.sh                          # Opus 5.5 -> claude_opus_5_5/
MODEL=claude-haiku-5-5 bash RUN_ARBITRATION_CLAUDE.sh   # Haiku 5.5 -> claude_haiku_5_5/
```

Outputs: `<model>/s5_16m_arbitration_report.json` and two paired comparisons,
`s5_16m_arbitration_vs_llm_only.json` and `s5_16m_arbitration_vs_qahs.json`. In both, the `llm`
side is the baseline named in the file name and the `qahs` side is arbitration.

Checked here: 13 package tests pass; a placeholder-model smoke run of `arbitration` with the Aer
QAOA sampler completes with the same manifest and metric-spec hashes; one real Opus smoke episode
solved in 1 action ($0.02).

## Review findings (2026-11-29)

1. **The resume bug from V3.3 is still present** (`run_s5_benchmark.py` line 282 reloads transfer
   state on resume only for `--condition qahs`). The launcher deletes an incomplete transfer block
   before resuming. An uninterrupted run is unaffected.
2. **`compare_s5_reports.py` checks benchmark and profile, not the model.** The launcher checks.
3. **The novelty term is constant.** Both V3.2's `choose_action` and V3.4's arbiter build the
   state signature with the step number included, and the step always increases, so every action
   counts as novel (novelty = 1). It adds the same constant to both actions' scores, so it does not
   change any arbitration decision.
4. **QAHS's action is the argmax of a near-identical score.** QAHS picks its action with the V3.2
   score (same criteria, LLM bonus weight 0), and the arbiter re-scores both actions with almost the
   same function. So on disagreement QAHS's action will usually score higher; whether it clears
   the 0.08 margin decides how often QAHS overrides. Worth reporting the override rate.

## Status (2026-11-29)

Claude Opus 5.5 arbitration run: **partial, stopped by the API credit running out** during the
T02 warm transfer episode ("credit balance is too low", HTTP 400). 12 of 18 episodes finished
(G01-G05, A01-A03, transfer source, T01 cold and warm, T02 cold), costing $3.89. The commit for
this checkpoint says 11 episodes; the correct count is 12. No report or SAI yet. To finish, add
credit and rerun `bash RUN_ARBITRATION_CLAUDE.sh`: `--resume` reuses the finished episodes, and
the launcher reruns the incomplete transfer block (source, T01, T02) in one pass. That is 10 more
episodes (4 transfer reruns, T02 warm, T03 cold and warm, 3 robustness), about $3.20 at $0.32 each.
