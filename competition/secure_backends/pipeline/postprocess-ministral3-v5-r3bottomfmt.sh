#!/bin/bash
# Post-process the round-3 bottom-format HF Jobs adapter after training completes:
# sync adapter -> merge round1+round2+round3 in order -> validation eval ->
# general-capability probe. Does not upload or replace the canonical model.
# Usage: bash postprocess-ministral3-v5-r3bottomfmt.sh checkpoint-XXX
set -euo pipefail

CKPT=${1:?"usage: bash postprocess-ministral3-v5-r3bottomfmt.sh checkpoint-XXX"}
REPO=/Users/udingethe/Dev/halo-private
PY=/Users/udingethe/.local/venvs/modal/bin/python
R3=/Users/udingethe/secure-backends-runs/round3
RUN=grpo-ministral3-8b-shaped-v5-r3-bottomfmt
MERGED=${RUN}-merged
export MODAL_PROFILE=papaandthejimjams

cd "$REPO"
mkdir -p "$R3/postprocess"

echo "[postprocess] syncing $RUN $CKPT to the Modal volume"
"$PY" competition/secure_backends/pipeline/modal_sync_adapter.py \
  --run-name "$RUN" --checkpoint "$CKPT" \
  > "$R3/postprocess/sync-bottomfmt.log" 2>&1

echo "[postprocess] merging round1 + round2 + round3 adapters -> $MERGED"
"$PY" competition/secure_backends/modal_merge_adapters.py \
  --adapters grpo-ministral3-8b-shaped-v3-lr5e6,grpo-ministral3-8b-shaped-v4-r2,"$RUN" \
  --output-name "$MERGED" \
  --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --base-revision none \
  --model-class image-text \
  > "$R3/postprocess/merge-bottomfmt.log" 2>&1

echo "[postprocess] validating merged checkpoint on the 40-task validation split"
"$PY" competition/secure_backends/evaluate.py \
  --model "merged:$MERGED" \
  --output "$R3/eval/validation/v5-r3-bottomfmt.report.json" \
  --prompts /Users/udingethe/secure-backends-runs/round2-prep/prompts/val.jsonl \
  --workdir "$R3/eval/validation/v5-r3-bottomfmt" \
  --temperature 0.6 --top-p 0.95 \
  --enforce-eager --limit-mm-images 0 \
  --gpu H100 \
  > "$R3/postprocess/validation-bottomfmt.log" 2>&1

echo "[postprocess] running deterministic general-capability probe"
mkdir -p "$R3/eval/general-probe-bottomfmt"
"$PY" competition/secure_backends/general_probe.py write-prompts \
  --output "$R3/eval/general-probe-bottomfmt/prompts.jsonl"
"$PY" competition/secure_backends/modal_sample.py \
  --model "/volume/models/$MERGED" --revision none \
  --prompts "$R3/eval/general-probe-bottomfmt/prompts.jsonl" \
  --output "$R3/eval/general-probe-bottomfmt/samples.jsonl" \
  --n 1 --temperature 0 --top-p 1.0 --seed 0 --max-tokens 1024 \
  --enforce-eager --limit-mm-images 0 --gpu H100 \
  > "$R3/postprocess/general-probe-bottomfmt-sample.log" 2>&1
"$PY" competition/secure_backends/general_probe.py score \
  --samples "$R3/eval/general-probe-bottomfmt/samples.jsonl" \
  --report "$R3/eval/general-probe-bottomfmt/report.json" \
  > "$R3/postprocess/general-probe-bottomfmt-score.log" 2>&1

echo "[postprocess] summary"
python3 - <<'EOF'
import json
val=json.load(open('/Users/udingethe/secure-backends-runs/round3/eval/validation/v5-r3-bottomfmt.report.json'))
probe=json.load(open('/Users/udingethe/secure-backends-runs/round3/eval/general-probe-bottomfmt/report.json'))
print('validation sampled overall:', val['sampled']['overall'])
print('validation greedy overall:', val['greedy']['metrics']['overall'])
rep=(probe.get('reports') or [probe])[0]
print('general probe:', {k: rep.get(k) for k in ['passed','total','accuracy','code_tag_leaks','by_category']})
EOF

echo "[postprocess] complete; canonical model was not modified"
