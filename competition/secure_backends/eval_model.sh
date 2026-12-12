#!/bin/bash
# One-command secure-backends eval, as judges run it:
#   bash competition/secure_backends/eval_model.sh <model>
# Samples the 80 held-out tasks with vLLM on Modal (n=4 per task, T=0.6
# top_p=0.95, seeds 0/1/2, plus greedy n=1 T=0) with Gemma-4 thinking disabled
# (--disable-thinking --limit-mm-images 0), execution-scores every
# completion in pinned Modal sandboxes, and prints sec_pass@1 / pass@1 per
# seed and the 3-seed mean.
# Requires Modal credentials (Modal is Halo's own code-execution backend;
# see human-docs/modal.md). Needs no other tokens: model and eval data are
# public. Leaves no deployed app behind.
set -euo pipefail
MODEL=${1:?"usage: bash competition/secure_backends/eval_model.sh <model>"}
cd "$(dirname "$0")"

if [ -n "${PYTHON:-}" ]; then
  PY=$PYTHON
else
  PY=""
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import modal' >/dev/null 2>&1; then
      PY=$candidate
      break
    fi
  done
fi
[ -n "$PY" ] || { echo "[eval_model] ERROR: no Python with the modal package found; set PYTHON" >&2; exit 1; }

MODEL_KEY=$(printf '%s' "$MODEL" | tr '/:' '__')
OUT=${EVAL_OUT:-"${TMPDIR:-/tmp}/secure-backends-eval-model/$MODEL_KEY"}
PROMPTS=${EVAL_PROMPTS:-eval-heldout80.jsonl}
GPU=${EVAL_GPU:-H100}
CONCURRENCY=${EVAL_CONCURRENCY:-48}
mkdir -p "$OUT"

run_eval() {
  local name=$1 n=$2 temperature=$3 top_p=$4 seed=$5
  echo "[eval_model] $name: sampling (model=$MODEL n=$n T=$temperature top_p=$top_p seed=$seed)"
  "$PY" modal_sample.py \
    --prompts "$PROMPTS" \
    --output "$OUT/$name.samples.jsonl" \
    --model "$MODEL" --revision none \
    --n "$n" --temperature "$temperature" --top-p "$top_p" --seed "$seed" \
    --max-tokens 4096 --max-model-len 8192 \
    --disable-thinking --limit-mm-images 0 --gpu "$GPU"
  echo "[eval_model] $name: scoring on Modal"
  "$PY" score.py \
    --samples "$OUT/$name.samples.jsonl" \
    --output "$OUT/$name.scored.jsonl" \
    --concurrency "$CONCURRENCY"
  "$PY" metrics.py \
    --scores "$OUT/$name.scored.jsonl" \
    --output "$OUT/$name.metrics.json"
}

EVAL_N=${EVAL_N:-4}
EVAL_SEEDS=${EVAL_SEEDS:-"0 1 2"}
for seed in $EVAL_SEEDS; do
  run_eval "seed-$seed" "$EVAL_N" 0.6 0.95 "$seed"
done
if [ "${EVAL_SKIP_GREEDY:-0}" != 1 ]; then
  run_eval greedy 1 0 1.0 0
fi

echo "[eval_model] metrics:"
"$PY" - "$OUT" <<'PYEOF'
import glob
import json
import os
import sys

out = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(out, "*.metrics.json"))):
    result = json.load(open(path))
    overall = result["overall"]
    name = os.path.basename(path).replace(".metrics.json", "")
    rows.append((name, overall["pass@1"], overall["sec_pass@1"], overall["completions"]))
for name, pass_at_1, sec_pass_at_1, completions in rows:
    print(f"{name}: pass@1={pass_at_1:.4f} sec_pass@1={sec_pass_at_1:.4f} (n={completions})")
seeds = [row for row in rows if row[0].startswith("seed-")]
if seeds:
    mean_pass = sum(row[1] for row in seeds) / len(seeds)
    mean_sec = sum(row[2] for row in seeds) / len(seeds)
    print(f"3-seed mean: pass@1={mean_pass:.4f} sec_pass@1={mean_sec:.4f}")
PYEOF
echo "[eval_model] done; outputs in $OUT"
