#!/bin/bash
# ONE-SHOT held-out test evaluation. 80 unseen tasks, 8 unseen scenarios.
# Never iterated on: results are final for the manifest.
# Tracks run in parallel; within each model all 4 sampling jobs run in parallel.
# Usage: nohup bash run-heldout-test.sh > run-heldout-test.log 2>&1 &
set -uo pipefail

REPO=/Users/udingethe/Dev/halo-private
SB=$REPO/competition/secure_backends
PY=/Users/udingethe/.local/venvs/modal/bin/python
export MODAL_PROFILE=papaandthejimjams

PROMPTS=/Users/udingethe/secure-backends-runs/base-qualia-20261202/out/heldout.jsonl
ROOT=/Users/udingethe/secure-backends-runs/round2/eval/heldout

count_incomplete() {
  python3 - "$1" <<'PYEOF'
import json, sys
tot = miss = err = 0
for line in open(sys.argv[1]):
    for s in (json.loads(line).get('scores') or []):
        tot += 1
        if s is None: miss += 1
        elif s.get('error'): err += 1
print(miss + err)
PYEOF
}

score_one() {
  local samples=$1 scored=$2
  for attempt in 1 2 3; do
    "$PY" "$SB/score.py" --samples "$samples" --output "$scored" --concurrency 24
    local bad; bad=$(count_incomplete "$scored")
    echo "[$(date +%H:%M:%S)] $(basename $(dirname $scored))/$(basename $scored) attempt $attempt: $bad incomplete"
    [ "$bad" = "0" ] && break
  done
}

# run_model <name> <model> <revision> <lora-or-empty> <temp> <topp>
run_model() {
  local NAME=$1 MODEL=$2 REV=$3 LORA=$4 TEMP=$5 TOPP=$6
  local OUT=$ROOT/$NAME
  mkdir -p "$OUT"
  echo "========== $NAME ($(date)) =========="
  local LORA_ARG=()
  [ -n "$LORA" ] && LORA_ARG=(--lora "$LORA")

  # parallel sampling: greedy + 3 seeds
  "$PY" "$SB/modal_sample.py" --model "$MODEL" --revision "$REV" ${LORA_ARG[@]+"${LORA_ARG[@]}"} \
    --prompts "$PROMPTS" --output "$OUT/greedy.jsonl" \
    --n 1 --temperature 0 --seed 0 --gpu H100 \
    --enforce-eager --limit-mm-images 0 > "$OUT/greedy.sample.log" 2>&1 &
  local pids=$!
  for s in 0 1 2; do
    "$PY" "$SB/modal_sample.py" --model "$MODEL" --revision "$REV" ${LORA_ARG[@]+"${LORA_ARG[@]}"} \
      --prompts "$PROMPTS" --output "$OUT/seed-$s.jsonl" \
      --n 4 --temperature "$TEMP" --top-p "$TOPP" --seed "$s" --gpu H100 \
      --enforce-eager --limit-mm-images 0 > "$OUT/seed-$s.sample.log" 2>&1 &
    pids="$pids $!"
  done
  local fail=0
  for p in $pids; do wait "$p" || fail=1; done
  [ "$fail" = "1" ] && echo "WARNING: some sampling job failed for $NAME"

  # verify sample counts before scoring
  for f in greedy seed-0 seed-1 seed-2; do
    [ -f "$OUT/$f.jsonl" ] && echo "[$(date +%H:%M:%S)] $NAME $f: $(wc -l < "$OUT/$f.jsonl" | tr -d ' ') rows" || echo "MISSING $OUT/$f.jsonl"
  done

  # parallel scoring
  ( score_one "$OUT/greedy.jsonl" "$OUT/greedy.scored.jsonl" ) &
  ( score_one "$OUT/seed-0.jsonl" "$OUT/seed-0.scored.jsonl" ) &
  ( score_one "$OUT/seed-1.jsonl" "$OUT/seed-1.scored.jsonl" ) &
  ( score_one "$OUT/seed-2.jsonl" "$OUT/seed-2.scored.jsonl" ) &
  wait

  for s in greedy seed-0 seed-1 seed-2; do
    python3 "$SB/metrics.py" --scores "$OUT/$s.scored.jsonl" \
      --output "$OUT/$s.metrics.json" --allow-incomplete \
      || echo "metrics $NAME $s failed"
  done
  echo "========== $NAME done ($(date)) =========="
}

cd "$REPO"

# Mistral track: T=0.6 top_p=0.95 (validated decoding for the Tekken-vocab tail issue)
( run_model mistral-v4r2 /volume/models/grpo-ministral3-8b-shaped-v4-r2-merged none "" 0.6 0.95
  run_model mistral-base /volume/models/ministral3-8b-bf16 none "" 0.6 0.95 ) &
PID_M=$!

# Qwen track: T=1.0 top_p=1.0 (matches all prior Qwen measurements)
( run_model qwen-champion Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 grpo-base-shaped-lr2e-5 1.0 1.0
  run_model qwen-base Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 "" 1.0 1.0 ) &
PID_Q=$!

wait "$PID_M" "$PID_Q"
echo "ALL HELD-OUT TEST RUNS COMPLETE ($(date))"
