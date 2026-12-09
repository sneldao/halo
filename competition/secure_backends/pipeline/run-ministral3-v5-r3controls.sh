#!/bin/bash
# Build/upload/submit the missing round-3 controls: pure shaped rewards and
# exact-format filtering. Reuses already scored round-3 rollouts.
set -euo pipefail
REPO=/Users/udingethe/Dev/halo-private
R3=/Users/udingethe/secure-backends-runs/round3
HF=/Users/udingethe/.local/bin/hf
PY=/Users/udingethe/.local/venvs/modal/bin/python
cd "$REPO"
RUNS="grpo-ministral3-8b-shaped-v5-r3pure grpo-ministral3-8b-shaped-v5-r3exactfilter"
for RUN in $RUNS; do
  DATASET="$R3/${RUN}.dataset.jsonl"
  STATS="$R3/${RUN}.stats.json"
  [ -s "$DATASET" ] || { echo "missing dataset $DATASET" >&2; exit 1; }
  python3 - "$STATS" "$RUN" <<'PY'
import json,sys
st=json.load(open(sys.argv[1])); run=sys.argv[2]
assert st.get('groups_kept',0) >= 80, st.get('groups_kept')
assert st.get('length_policy') == 'drop'
expected = 'ignore' if run.endswith('r3pure') else 'drop'
assert st.get('format_policy') == expected, (run,st.get('format_policy'))
print('dataset gate OK',run,st['groups_kept'],st['completions_kept'],'format',st.get('format_policy'))
PY
done
HF_TOKEN=$(grep -E '^HF_TOKEN=' /Users/udingethe/Dev/lemma/.env | head -1 | cut -d= -f2- | tr -d '"'"'"' ')
export HF_TOKEN
for RUN in $RUNS; do
  "$HF" buckets cp "$R3/${RUN}.dataset.jsonl" "hf://buckets/Papajams/halo-runs/datasets/${RUN}.dataset.jsonl"
  python3 - "$RUN" <<'PY'
from pathlib import Path
import sys
run=sys.argv[1]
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
done
"$HF" buckets cp competition/secure_backends/pipeline/merge_and_train_v5_r3control.py hf://buckets/Papajams/halo-runs/scripts/merge_and_train_v5_r3control.py
"$PY" - <<'PY' | tee "$R3/r3controls.hfjob.txt"
import re
from huggingface_hub import Volume, run_job
hf_token = re.search(r'^HF_TOKEN=([^\s"\']+)', open('/Users/udingethe/Dev/lemma/.env').read(), re.M).group(1)
for run in ['grpo-ministral3-8b-shaped-v5-r3pure','grpo-ministral3-8b-shaped-v5-r3exactfilter']:
    job = run_job(
        image='public.ecr.aws/whitecircle/halo:hopper-1.3.0',
        command=['python', '/outputs/scripts/merge_and_train_v5_r3control.py'],
        flavor='h200', timeout='2h', name=run,
        env={'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','HF_HOME':'/outputs/hf','HALO_DATA_ROOT':'/outputs/halo-data','WANDB_MODE':'disabled','RUN_NAME':run},
        secrets={'HF_TOKEN':hf_token},
        volumes=[Volume(type='bucket', source='Papajams/halo-runs', mount_path='/outputs')],
        token=hf_token,
    )
    print(f'{run} job_id={job.id}')
    print(f'{run} url={job.url}')
PY
