#!/bin/bash
# Round-3b strict-format-bottom training attempt. Reuses the already sampled
# and execution-scored round-3 rollouts; only the reward ordering changes.
set -euo pipefail
REPO=/Users/udingethe/Dev/halo-private
R3=/Users/udingethe/secure-backends-runs/round3
HF=/Users/udingethe/.local/bin/hf
PY=/Users/udingethe/.local/venvs/modal/bin/python
RUN=grpo-ministral3-8b-shaped-v5-r3-bottomfmt
cd "$REPO"
DATASET="$R3/${RUN}.dataset.jsonl"
STATS="$R3/${RUN}.stats.json"
[ -s "$DATASET" ] || { echo "missing dataset $DATASET" >&2; exit 1; }
python3 - "$STATS" <<'PY'
import json,sys
st=json.load(open(sys.argv[1]))
assert st.get('groups_kept',0) >= 80, st.get('groups_kept')
assert st.get('format_policy') == 'bottom'
assert st.get('length_policy') == 'drop'
assert st.get('reward_histogram',{}).get('<0',0) > 300
print('bottom-format dataset gate OK', st['groups_kept'], st['completions_kept'])
PY
HF_TOKEN=$(grep -E '^HF_TOKEN=' /Users/udingethe/Dev/lemma/.env | head -1 | cut -d= -f2- | tr -d '"'"'"' ')
export HF_TOKEN
"$HF" buckets cp "$DATASET" "hf://buckets/Papajams/halo-runs/datasets/${RUN}.dataset.jsonl"
python3 - <<'PY'
from pathlib import Path
run='grpo-ministral3-8b-shaped-v5-r3-bottomfmt'
base=Path('competition/secure_backends/offline-grpo-ministral3-8b-baxbench-lora.yaml').read_text()
r=base.replace('model_name_or_path: mistralai/Ministral-3-8B-Instruct-2512-BF16','model_name_or_path: /tmp/v4-r2-merged')
r=r.replace('__DATASET_PATH__',f'/outputs/datasets/{run}.dataset.jsonl')
r=r.replace('__OUTPUT_DIR__',f'/outputs/runs/{run}')
r=r.replace('learning_rate: 2.0e-5','learning_rate: 3.0e-6')
r=r.replace('save_steps: 50','save_steps: 40')
r=r.replace('save_total_limit: 4','save_total_limit: 5')
r=r.replace('dataloader_num_workers: 2','dataloader_num_workers: 0')
r += 'min_log_prob: -1.5\ndataset_num_proc: 1\n'
Path(f'/tmp/{run}.yaml').write_text(r)
PY
"$HF" buckets cp "/tmp/${RUN}.yaml" "hf://buckets/Papajams/halo-runs/recipes/${RUN}.yaml"
rm -f "/tmp/${RUN}.yaml"
"$HF" buckets cp competition/secure_backends/pipeline/merge_and_train_v5_r3bottomfmt.py hf://buckets/Papajams/halo-runs/scripts/merge_and_train_v5_r3bottomfmt.py
"$PY" - <<'PY' | tee "$R3/grpo-ministral3-8b-shaped-v5-r3-bottomfmt.hfjob.txt"
import re
from huggingface_hub import Volume, run_job
hf_token = re.search(r'^HF_TOKEN=([^\s"\']+)', open('/Users/udingethe/Dev/lemma/.env').read(), re.M).group(1)
run='grpo-ministral3-8b-shaped-v5-r3-bottomfmt'
job = run_job(
    image='public.ecr.aws/whitecircle/halo:hopper-1.3.0',
    command=['python', '/outputs/scripts/merge_and_train_v5_r3bottomfmt.py'],
    flavor='h200', timeout='2h', name=run,
    env={'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','HF_HOME':'/outputs/hf','HALO_DATA_ROOT':'/outputs/halo-data','WANDB_MODE':'disabled'},
    secrets={'HF_TOKEN':hf_token},
    volumes=[Volume(type='bucket', source='Papajams/halo-runs', mount_path='/outputs')],
    token=hf_token,
)
print(f'job_id={job.id}')
print(f'url={job.url}')
PY
