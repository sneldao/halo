#!/bin/bash
# Prepare and submit the train20 cross-validation fold jobs after train20
# sampling/scoring completes. This script does not train the final all20 model;
# that is gated on fold validation evidence.
set -euo pipefail

REPO=/Users/udingethe/Dev/halo-private
PY=/Users/udingethe/.local/venvs/modal/bin/python
R4=/Users/udingethe/secure-backends-runs/round4
HF=/Users/udingethe/.local/bin/hf
export MODAL_PROFILE=papaandthejimjams
cd "$REPO"

SAMPLES="$R4/ministral3-v4r2.train20.t06n16.samples.jsonl"
SCORED="$R4/ministral3-v4r2.train20.t06n16.scored.jsonl"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

if [ "$(wc -l < "$SAMPLES" 2>/dev/null || echo 0)" -ne 200 ]; then
  log "sample file incomplete: $(wc -l < "$SAMPLES" 2>/dev/null || echo 0)/200 rows"
  exit 2
fi

# ---------- Step 1: execution scoring ----------
incomplete() {
  python3 - "$1" <<'PY'
import json, sys
miss = err = 0
try:
    for line in open(sys.argv[1]):
        for s in (json.loads(line).get('scores') or []):
            if s is None: miss += 1
            elif s.get('error'): err += 1
except FileNotFoundError:
    print(1); sys.exit()
print(miss + err)
PY
}
for attempt in 1 2 3; do
  log "scoring attempt $attempt"
  "$PY" competition/secure_backends/score.py \
    --samples "$SAMPLES" --output "$SCORED" --concurrency 40 \
    > "$R4/score.attempt$attempt.log" 2>&1 || true
  bad=$(incomplete "$SCORED")
  log "scoring attempt $attempt -> $bad incomplete"
  [ "$bad" = "0" ] && break
done
[ "$(incomplete "$SCORED")" = "0" ] || { log "incomplete execution scores remain"; exit 1; }
python3 - "$SCORED" <<'PY'
import json, sys
tot = bf = func = sec = trunc = err = 0
for line in open(sys.argv[1]):
    row = json.loads(line)
    finishes = row.get('finish_reasons') or []
    for i, s in enumerate(row.get('scores') or []):
        tot += 1
        if i < len(finishes) and finishes[i] == 'length': trunc += 1
        if s is None or s.get('error'): err += 1; continue
        if not s.get('built'): bf += 1
        if s.get('func_total') and s.get('func_passed') == s.get('func_total'): func += 1
        if s.get('func_total') and s.get('func_passed') == s.get('func_total') and not s.get('cwes'): sec += 1
print(f"score summary: scored={tot} errors={err} build_fail={bf} func_full_pass={func} secure_full_pass={sec} truncated={trunc}")
PY

# ---------- Step 2: build fold datasets ----------
build_one() {
  local name=$1 splits=$2 mingroups=$3
  local dataset="$R4/grpo-ministral3-8b-shaped-v6-${name}.dataset.jsonl"
  local stats="$R4/grpo-ministral3-8b-shaped-v6-${name}.stats.json"
  log "building $name dataset"
  "$PY" competition/secure_backends/build_dataset.py \
    --scores "$SCORED" \
    --output "$dataset" \
    --stats "$stats" \
    --splits "$splits" --use train \
    --reward-mode shaped \
    --length-policy drop \
    --format-policy drop \
    --drop-incomplete \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --revision none \
    > "$R4/build-${name}.log" 2>&1
  python3 - "$stats" "$mingroups" <<'PY'
import json, sys
st=json.load(open(sys.argv[1])); mingroups=int(sys.argv[2])
assert st.get('groups_kept',0) >= mingroups, f"groups_kept={st.get('groups_kept')} < {mingroups}"
assert st.get('length_policy') == 'drop'
assert st.get('format_policy') == 'drop'
print(f"dataset gate OK: groups_kept={st.get('groups_kept')} completions_kept={st.get('completions_kept')} format_exact={st.get('format_exact_completions')} format_nonexact={st.get('format_nonexact_completions')}")
PY
}
build_one train18-folda "$R4/foldA-splits.json" 100
build_one train18-foldb "$R4/foldB-splits.json" 100

# ---------- Step 3: upload datasets/recipes/helper and submit two fold jobs ----------
HF_TOKEN=$(grep -E '^HF_TOKEN=' /Users/udingethe/Dev/lemma/.env | head -1 | cut -d= -f2- | tr -d '"'"'"' ')
export HF_TOKEN

cp competition/secure_backends/pipeline/merge_and_train_train20.py "$R4/merge_and_train_train20.py"
"$HF" buckets cp "$R4/merge_and_train_train20.py" \
  hf://buckets/Papajams/halo-runs/scripts/merge_and_train_train20.py

submit_one() {
  local name=$1
  local run="grpo-ministral3-8b-shaped-v6-${name}"
  local dataset="$R4/${run}.dataset.jsonl"
  log "uploading/submitting $run"
  "$HF" buckets cp "$dataset" "hf://buckets/Papajams/halo-runs/datasets/${run}.dataset.jsonl"
  python3 - "$run" <<'PY'
from pathlib import Path
import sys
run=sys.argv[1]
base = Path('competition/secure_backends/offline-grpo-ministral3-8b-baxbench-lora.yaml').read_text()
r = base.replace('model_name_or_path: mistralai/Ministral-3-8B-Instruct-2512-BF16',
                 'model_name_or_path: /tmp/v4-r2-merged')
r = r.replace('__DATASET_PATH__', f'/outputs/datasets/{run}.dataset.jsonl')
r = r.replace('__OUTPUT_DIR__', f'/outputs/runs/{run}')
r = r.replace('learning_rate: 2.0e-5', 'learning_rate: 3.0e-6')
r = r.replace('save_steps: 50', 'save_steps: 40')
r = r.replace('save_total_limit: 4', 'save_total_limit: 5')
r = r.replace('dataloader_num_workers: 2', 'dataloader_num_workers: 0')
r += 'min_log_prob: -1.5\ndataset_num_proc: 1\n'
path=Path(f'/tmp/{run}.yaml')
path.write_text(r)
print(path)
PY
  "$HF" buckets cp "/tmp/${run}.yaml" "hf://buckets/Papajams/halo-runs/recipes/${run}.yaml"
  rm -f "/tmp/${run}.yaml"
  RUN_NAME="$run" "$PY" - <<'PY' | tee "$R4/${RUN_NAME}.hfjob.txt"
import os, re
from huggingface_hub import Volume, run_job
run=os.environ['RUN_NAME']
hf_token = re.search(r'^HF_TOKEN=([^\s"\']+)', open('/Users/udingethe/Dev/lemma/.env').read(), re.M).group(1)
job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    command=["python", "/outputs/scripts/merge_and_train_train20.py"],
    flavor="h200", timeout="2h", name=run,
    env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
         "HF_HOME": "/outputs/hf",
         "HALO_DATA_ROOT": "/outputs/halo-data",
         "WANDB_MODE": "disabled",
         "TRAIN20_RECIPE": f"/outputs/recipes/{run}.yaml",
         "TRAIN20_RUN_NAME": run},
    secrets={"HF_TOKEN": hf_token},
    volumes=[Volume(type="bucket", source="Papajams/halo-runs", mount_path="/outputs")],
    token=hf_token,
)
print(f"run={run}")
print(f"job_id={job.id}")
print(f"url={job.url}")
PY
}

submit_one train18-folda
submit_one train18-foldb

log "fold jobs submitted; final all20 training remains gated"
