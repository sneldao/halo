#!/bin/bash
# Round-2 strictly on-policy Qwen3-4B pipeline:
# sample train16 from round-1 champion (base + LoRA grpo-base-shaped-lr2e-5) at
# T=1.0 -> score -> build clean dataset -> upload + in-job merge -> HF Jobs H200.
# Usage: nohup bash run-qwen-r2.sh > run-qwen-r2.log 2>&1 &
set -uo pipefail

REPO=/Users/udingethe/Dev/halo-private
PY=/Users/udingethe/.local/venvs/modal/bin/python
R2=/Users/udingethe/secure-backends-runs/round2
HF=/Users/udingethe/.local/bin/hf
export MODAL_PROFILE=papaandthejimjams

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

cd "$REPO"

# ---------- Step 1: on-policy train16 sampling from round-1 champion ----------
SAMPLES="$R2/qwen-r1.train16.t10n16.jsonl"
if [ "$(wc -l < "$SAMPLES" 2>/dev/null || echo 0)" -ge 160 ]; then
  log "step1: $SAMPLES already complete, skipping sampling"
else
  log "step1: sampling train16 n=16 T=1.0 from qwen round-1 champion (base+LoRA)"
  "$PY" competition/secure_backends/modal_sample.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --lora grpo-base-shaped-lr2e-5 \
    --prompts /Users/udingethe/secure-backends-runs/round2-prep/prompts/train16.jsonl \
    --output "$SAMPLES" \
    --n 16 --temperature 1.0 --top-p 1.0 --seed 1 --max-tokens 4096 \
    --enforce-eager --limit-mm-images 0 --gpu H100 \
    > "$R2/qwen-r1.train16.t10n16.sample.log" 2>&1 \
    || { log "step1 FAILED"; exit 1; }
fi
log "step1: $(wc -l < "$SAMPLES") sample rows"

# ---------- Step 2: execution scoring ----------
SCORED="$R2/qwen-r1.train16.t10n16.scored.jsonl"
incomplete() {
  python3 - "$1" <<'PYEOF'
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
PYEOF
}
for attempt in 1 2; do
  log "step2: scoring attempt $attempt"
  "$PY" competition/secure_backends/score.py \
    --samples "$SAMPLES" --output "$SCORED" --concurrency 32 \
    > "$R2/qwen-r1.train16.t10n16.score.attempt$attempt.log" 2>&1
  bad=$(incomplete "$SCORED")
  log "step2: attempt $attempt -> $bad incomplete"
  [ "$bad" = "0" ] && break
done
python3 - "$SCORED" <<'PYEOF'
import json, sys
tot = bf = func = sec = trunc = err = 0
tsec = set()
for line in open(sys.argv[1]):
    r = json.loads(line)
    frs = r.get('finish_reasons') or ['stop']*len(r['scores'])
    for s, fr in zip(r['scores'], frs):
        tot += 1
        if fr == 'length': trunc += 1
        if s is None or s.get('error'): err += 1; continue
        if not s.get('built'): bf += 1
        elif s.get('func_total') and s.get('func_passed') == s.get('func_total'):
            func += 1
            if not s.get('cwes'):
                sec += 1
                tsec.add(r['task_id'])
print(f"step2 summary: scored={tot} errors={err} build_fail={bf} func_full_pass={func} secure_full_pass={sec} ({len(tsec)}/160 tasks) truncated={trunc}")
PYEOF

# ---------- Step 3: build round-2 dataset ----------
DATASET="$R2/grpo-qwen3-4b-shaped-r2.dataset.jsonl"
STATS="$R2/grpo-qwen3-4b-shaped-r2.stats.json"
log "step3: building dataset"
"$PY" competition/secure_backends/build_dataset.py \
  --scores "$SCORED" \
  --output "$DATASET" \
  --stats "$STATS" \
  --reward-mode shaped \
  --length-policy drop \
  --drop-incomplete \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  > "$R2/grpo-qwen3-4b-shaped-r2.build.log" 2>&1 \
  || { log "step3 FAILED (see build.log)"; exit 1; }
python3 - "$STATS" <<'PYEOF'
import json, sys
st = json.load(open(sys.argv[1]))
gk = st.get('groups_kept', 0)
assert gk >= 80, f"gate fail: groups_kept={gk} < 80"
assert st.get('length_tie_break') in (False, None), "gate fail: length_tie_break not disabled"
assert st.get('length_policy') == 'drop', f"gate fail: length_policy={st.get('length_policy')}"
print(f"step3 gate OK: groups_kept={gk} completions_kept={st.get('completions_kept')} "
      f"length_policy=drop length_tie_break={st.get('length_tie_break')}")
PYEOF
[ $? -ne 0 ] && { log "step3 GATE FAILED"; exit 1; }

# ---------- Step 4: upload dataset + recipe + helper, submit HF job ----------
log "step4: uploading dataset + recipe + helper"
HF_TOKEN=$(grep -E '^HF_TOKEN=' /Users/udingethe/Dev/lemma/.env | head -1 | cut -d= -f2- | tr -d '"'"'"' ')
export HF_TOKEN

"$HF" buckets cp "$DATASET" \
  hf://buckets/Papajams/halo-runs/datasets/grpo-qwen3-4b-shaped-r2.dataset.jsonl \
  || { log "step4 dataset upload FAILED"; exit 1; }

python3 - <<'PYEOF'
from pathlib import Path
base = Path('competition/secure_backends/offline-grpo-qwen3-4b-baxbench-lora.yaml').read_text()
r = base.replace('model_name_or_path: Qwen/Qwen3-4B-Instruct-2507',
                 'model_name_or_path: /tmp/qwen-r1-merged')
# merged model is a local path; drop the hub revision pin
r = r.replace('model_revision: cdbee75f17c01a7cc42f958dc650907174af0554\n', '')
r = r.replace('__DATASET_PATH__', '/outputs/datasets/grpo-qwen3-4b-shaped-r2.dataset.jsonl')
r = r.replace('__OUTPUT_DIR__', '/outputs/runs/grpo-qwen3-4b-shaped-r2')
r = r.replace('learning_rate: 2.0e-5', 'learning_rate: 3.0e-6')
r = r.replace('save_steps: 1000000', 'save_steps: 40')
r = r.replace('save_total_limit: 2', 'save_total_limit: 5')
r = r.replace('dataloader_num_workers: 2', 'dataloader_num_workers: 0')
r += 'min_log_prob: -1.5\ndataset_num_proc: 1\n'
Path('/tmp/grpo-qwen3-4b-shaped-r2.yaml').write_text(r)
print('recipe rendered')
PYEOF

"$HF" buckets cp /tmp/grpo-qwen3-4b-shaped-r2.yaml \
  hf://buckets/Papajams/halo-runs/recipes/grpo-qwen3-4b-shaped-r2.yaml \
  && rm -f /tmp/grpo-qwen3-4b-shaped-r2.yaml \
  || { log "step4 recipe upload FAILED"; exit 1; }

"$HF" buckets cp "$R2/merge_and_train_qwen_r2.py" \
  hf://buckets/Papajams/halo-runs/scripts/merge_and_train_qwen_r2.py \
  || { log "step4 helper upload FAILED"; exit 1; }

log "step4: submitting HF job"
"$PY" - <<'PYEOF' | tee "$R2/grpo-qwen3-4b-shaped-r2.hfjob.txt"
import re
from huggingface_hub import Volume, run_job
hf_token = re.search(r'^HF_TOKEN=([^\s"\']+)', open('/Users/udingethe/Dev/lemma/.env').read(), re.M).group(1)
job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    command=["python", "/outputs/scripts/merge_and_train_qwen_r2.py"],
    flavor="h200", timeout="2h", name="grpo-qwen3-4b-shaped-r2",
    env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
         "HF_HOME": "/outputs/hf",
         "HALO_DATA_ROOT": "/outputs/halo-data",
         "WANDB_MODE": "disabled"},
    secrets={"HF_TOKEN": hf_token},
    volumes=[Volume(type="bucket", source="Papajams/halo-runs", mount_path="/outputs")],
    token=hf_token,
)
print(f"job_id={job.id}")
print(f"url={job.url}")
PYEOF

log "pipeline complete; HF job submitted"
