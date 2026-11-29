#!/usr/bin/env bash
# Claude run of the V3.4 evidence-gated `arbitration` condition. Flags are copied from
# RUN_ARBITRATION_PAPER.sh; only --provider/--model and the output paths differ. The output
# paths must differ: the run uses --resume, which would otherwise reuse Qwen's episode files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
: "${MODEL:=claude-opus-5-5}"
: "${ANTHROPIC_EFFORT:=medium}"
: "${OVERRIDE_MARGIN:=0.08}"
export ANTHROPIC_EFFORT
OUT="${OUT:-${MODEL//-/_}}"
# Resume guard. On --resume, run_s5_benchmark.py reloads the transfer source's QAHS state only
# for --condition qahs (line 282), so an arbitration run resumed between the transfer source and
# its warm episodes would run those warm episodes without the transferred posterior. If the
# transfer block is incomplete, delete it so it reruns as one block, exactly as a fresh run does.
TRANSFER="$OUT/arbitration_results/arbitration/transfer"
if [ -f "$TRANSFER/source.json" ]; then
  if ! python - "$TRANSFER" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
m = json.load(open("benchmark_manifest.json"))
ids = [t["id"] for t in m["transfer"]["targets"][: int(m["profiles"]["paper"]["transfer"])]]
sys.exit(0 if all((d / f"{i}_{k}.json").exists() for i in ids for k in ("cold", "warm")) else 1)
PY
  then
    echo "Incomplete transfer block in $TRANSFER: deleting it so it reruns in one pass." >&2
    rm -rf "$TRANSFER"
  fi
fi
python -u run_s5_benchmark.py \
  --condition arbitration \
  --profile paper \
  --experiment all \
  --provider anthropic \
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
  --output-dir "$OUT/arbitration_results" \
  --report "$OUT/s5_16m_arbitration_report.json"
# Paired comparisons against the same model's V3.2 LLM-only and QAHS runs on the frozen benchmark.
# compare_s5_reports.py checks benchmark and profile but not the model, so check that first.
PREV=../S5_16M_STRONGER_AI_PRODUCTION/${OUT}
if [ -f "$PREV/s5_16m_llm_report.json" ]; then
  python - "$PREV/s5_16m_llm_report.json" "$PREV/s5_16m_qahs_report.json" "$OUT/s5_16m_arbitration_report.json" <<'PY'
import json, sys
reports = [json.load(open(p)) for p in sys.argv[1:]]
keys = ("provider", "model", "metric_spec_sha256", "manifest_sha256", "profile")
bad = {k: v for k in keys if len(v := {r.get(k) for r in reports}) != 1}
if bad:
    sys.exit(f"Reports are not from the same model and benchmark: {bad}")
PY
  # In both files the "llm" side is the baseline named in the file name and "qahs" is arbitration.
  python compare_s5_reports.py --llm "$PREV/s5_16m_llm_report.json" \
    --qahs "$OUT/s5_16m_arbitration_report.json" --out "$OUT/s5_16m_arbitration_vs_llm_only.json"
  python compare_s5_reports.py --llm "$PREV/s5_16m_qahs_report.json" \
    --qahs "$OUT/s5_16m_arbitration_report.json" --out "$OUT/s5_16m_arbitration_vs_qahs.json"
fi
