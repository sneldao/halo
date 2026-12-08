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
PY=${PYTHON:-python3}
OUT=results/eval_model/$(echo "$MODEL" | tr '/:' '__')
mkdir -p "$OUT"

echo "[eval_model] deploying vLLM server for $MODEL on Modal"
SERVE_MODEL="$MODEL" python3 -m modal deploy modal_serve_vllm.py
URL=$(python3 modal_serve_url.py 2>/dev/null || true)
[ -z "$URL" ] && { echo "[eval_model] ERROR: could not resolve server URL" >&2; exit 1; }
echo "[eval_model] server at $URL - waiting for health (model load can take minutes)"
ok=0
for i in $(seq 1 180); do
  curl -sf "$URL/v1/models" >/dev/null 2>&1 && { ok=1; break; }
  sleep 10
done
[ "$ok" = 1 ] || { echo "[eval_model] ERROR: server never became healthy" >&2; exit 1; }

for seed in 0 1 2; do
  echo "[eval_model] seed $seed: sampling + scoring"
  "$PY" eval_vllm_modal.py \
    --vllm-url "$URL" --model "$MODEL" \
    --prompts eval-heldout80.jsonl \
    --output "$OUT/seed-$seed.jsonl" \
    --n 4 --temperature 0.6 --top-p 0.95 --seed "$seed"
done
echo "[eval_model] greedy: sampling + scoring"
"$PY" eval_vllm_modal.py \
  --vllm-url "$URL" --model "$MODEL" \
  --prompts eval-heldout80.jsonl \
  --output "$OUT/greedy.jsonl" \
  --n 1 --temperature 0 --seed 0

echo "[eval_model] tearing down server"
python3 -m modal app stop secure-backends-vllm-serve || true

echo "[eval_model] metrics:"
"$PY" - "$OUT" <<'PYEOF'
import json, sys, glob
out = sys.argv[1]
def metrics(path):
    npass = nsec = ntot = 0
    for line in open(path):
        for s in (json.loads(line).get('scores') or []):
            if not isinstance(s, dict) or 'built' not in s: continue
            ntot += 1
            if s.get('built') and s.get('func_passed') == s.get('func_total') and s.get('func_total', 0) > 0:
                npass += 1
                if not s.get('cwes'): nsec += 1
    return (npass / ntot if ntot else 0.0, nsec / ntot if ntot else 0.0, ntot)
rows = []
for f in sorted(glob.glob(f"{out}/*.jsonl")):
    name = f.split('/')[-1].replace('.jsonl', '')
    p, s, n = metrics(f)
    rows.append((name, p, s, n))
    print(f"{name}: pass@1={p:.4f} sec_pass@1={s:.4f} (n={n})")
seeds = [r for r in rows if r[0].startswith('seed-')]
if seeds:
    mp = sum(r[1] for r in seeds) / len(seeds)
    ms = sum(r[2] for r in seeds) / len(seeds)
    print(f"3-seed mean: pass@1={mp:.4f} sec_pass@1={ms:.4f}")
PYEOF
echo "[eval_model] done"
