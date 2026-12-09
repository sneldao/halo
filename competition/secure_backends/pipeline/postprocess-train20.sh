#!/bin/bash
# Post-process one train20 adapter without modifying the canonical model.
# Usage: bash postprocess-train20.sh RUN_NAME CHECKPOINT VAL_PROMPTS REPORT_JSON WORKDIR
set -euo pipefail

RUN=${1:?"usage: bash postprocess-train20.sh RUN_NAME CHECKPOINT VAL_PROMPTS REPORT_JSON WORKDIR"}
CKPT=${2:?"missing checkpoint"}
VAL_PROMPTS=${3:?"missing validation prompts"}
REPORT=${4:?"missing report path"}
WORKDIR=${5:?"missing validation workdir"}
REPO=/Users/udingethe/Dev/halo-private
PY=/Users/udingethe/.local/venvs/modal/bin/python
R4=/Users/udingethe/secure-backends-runs/round4
MERGED=${RUN}-merged
export MODAL_PROFILE=papaandthejimjams

cd "$REPO"
mkdir -p "$R4/postprocess/$RUN" "$(dirname "$REPORT")" "$WORKDIR"

echo "[postprocess] syncing $RUN $CKPT to the Modal volume"
"$PY" competition/secure_backends/pipeline/modal_sync_adapter.py \
  --run-name "$RUN" --checkpoint "$CKPT" \
  > "$R4/postprocess/$RUN/sync.log" 2>&1

echo "[postprocess] merging round1 + round2 + $RUN -> $MERGED"
"$PY" competition/secure_backends/modal_merge_adapters.py \
  --adapters grpo-ministral3-8b-shaped-v3-lr5e6,grpo-ministral3-8b-shaped-v4-r2,"$RUN" \
  --output-name "$MERGED" \
  --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --base-revision none \
  --model-class image-text \
  > "$R4/postprocess/$RUN/merge.log" 2>&1

echo "[postprocess] validating merged checkpoint"
"$PY" competition/secure_backends/evaluate.py \
  --model "merged:$MERGED" \
  --output "$REPORT" \
  --prompts "$VAL_PROMPTS" \
  --workdir "$WORKDIR" \
  --temperature 0.6 --top-p 0.95 \
  --enforce-eager --limit-mm-images 0 \
  --gpu H100 \
  > "$R4/postprocess/$RUN/validation.log" 2>&1

echo "[postprocess] running deterministic general-capability probe"
mkdir -p "$R4/eval/general-probe/$RUN"
"$PY" competition/secure_backends/general_probe.py write-prompts \
  --output "$R4/eval/general-probe/$RUN/prompts.jsonl"
"$PY" competition/secure_backends/modal_sample.py \
  --model "/volume/models/$MERGED" --revision none \
  --prompts "$R4/eval/general-probe/$RUN/prompts.jsonl" \
  --output "$R4/eval/general-probe/$RUN/samples.jsonl" \
  --n 1 --temperature 0 --top-p 1.0 --seed 0 --max-tokens 1024 \
  --enforce-eager --limit-mm-images 0 --gpu H100 \
  > "$R4/postprocess/$RUN/general-probe-sample.log" 2>&1
"$PY" competition/secure_backends/general_probe.py score \
  --samples "$R4/eval/general-probe/$RUN/samples.jsonl" \
  --report "$R4/eval/general-probe/$RUN/report.json" \
  > "$R4/postprocess/$RUN/general-probe-score.log" 2>&1

echo "[postprocess] summary"
python3 - "$REPORT" "$R4/eval/general-probe/$RUN/report.json" <<'PY'
import json, sys
val=json.load(open(sys.argv[1]))
probe=json.load(open(sys.argv[2]))
print('validation sampled overall:', val['sampled']['overall'])
print('validation greedy overall:', val['greedy']['metrics']['overall'])
print('general probe:', {k: probe.get(k) for k in ['passed','total','accuracy','code_tag_leaks','by_category']})
PY

echo "[postprocess] complete; canonical model was not modified"
