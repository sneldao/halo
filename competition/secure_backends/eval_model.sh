#!/bin/bash
# One-command secure-backends eval, as judges run it:
#   bash competition/secure_backends/eval_model.sh <model>
# Serves <model> (HF repo id) with vLLM on Modal, samples the 80 held-out tasks
# (n=4 per task, T=0.6 top_p=0.95, seeds 0/1/2, plus greedy n=1 T=0),
# execution-scores every completion in pinned Modal sandboxes, and prints
# sec_pass@1 / pass@1 per seed and the 3-seed mean.
# Requires Modal credentials (Modal is Halo's own code-execution backend;
# see human-docs/modal.md). Needs no other tokens: model and eval data are public.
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
mkdir -p "$OUT"
APP_SUFFIX=$("$PY" -c 'import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12])' "$MODEL")
export SERVE_MODEL="$MODEL"
export SERVE_APP_NAME="secure-backends-vllm-serve-$APP_SUFFIX"

cleanup() {
  "$PY" -m modal app stop "$SERVE_APP_NAME" --yes >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[eval_model] deploying vLLM server for $MODEL on Modal (app $SERVE_APP_NAME)"
"$PY" -m modal deploy modal_serve_vllm.py
URL=$("$PY" modal_serve_url.py 2>/dev/null || true)
[ -n "$URL" ] || { echo "[eval_model] ERROR: could not resolve server URL" >&2; exit 1; }
echo "[eval_model] server at $URL - waiting for health (model load can take minutes)"
ok=0
for i in $(seq 1 180); do
  curl -sf "$URL/v1/models" >/dev/null 2>&1 && { ok=1; break; }
  sleep 10
done
[ "$ok" = 1 ] || { echo "[eval_model] ERROR: server never became healthy" >&2; exit 1; }

run_eval() {
  local name=$1 n=$2 temperature=$3 top_p=$4 seed=$5
  echo "[eval_model] $name: sampling + scoring"
  "$PY" eval_vllm_modal.py \
    --vllm-url "$URL" --model "$MODEL" \
    --prompts "${EVAL_PROMPTS:-eval-heldout80.jsonl}" \
    --output "$OUT/$name.metrics.json" \
    --workdir "$OUT/$name-work" \
    --n "$n" --temperature "$temperature" --top-p "$top_p" --seed "$seed"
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
