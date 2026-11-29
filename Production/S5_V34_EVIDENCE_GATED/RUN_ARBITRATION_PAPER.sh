#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
: "${PROVIDER:=ollama}"
: "${MODEL:=qwen3:8b}"
: "${OVERRIDE_MARGIN:=0.08}"
python -u run_s5_benchmark.py \
  --condition arbitration \
  --profile paper \
  --experiment all \
  --provider "$PROVIDER" \
  --model "$MODEL" \
  --max-steps 12 \
  --qahs-particles 384 \
  --qahs-eval-particles 64 \
  --qaoa-reps 1 \
  --qaoa-shots 256 \
  --qaoa-optimizer-maxiter 12 \
  --plan-horizon 8 \
  --beam-width 48 \
  --qahs-proposal-llm-weight 0.0 \
  --override-margin "$OVERRIDE_MARGIN" \
  --defer-tie-margin 0.02 \
  --request-timeout 900 \
  --resume \
  --require-quantum \
  --output-dir s5_16m_arbitration_results \
  --report s5_16m_arbitration_report.json
