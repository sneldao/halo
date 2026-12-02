#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: bash run_sampling.sh <outdir>" >&2
    exit 2
fi

outdir=$1
mkdir -p "$outdir"
outdir=$(cd "$outdir" && pwd)
exec > >(tee "$outdir/run_sampling.log") 2>&1

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
py=${PYTHON:-python3}

"$py" "$here/prepare.py" --output-dir "$outdir"
"$py" "$here/sample.py" \
    --prompts "$outdir/heldout.jsonl" \
    --output "$outdir/heldout_greedy.jsonl" \
    --n 1 --temperature 0 --seed 0
"$py" "$here/sample.py" \
    --prompts "$outdir/heldout.jsonl" \
    --output "$outdir/heldout_t1_n4.jsonl" \
    --n 4 --temperature 1.0 --seed 0
"$py" "$here/sample.py" \
    --prompts "$outdir/train.jsonl" \
    --output "$outdir/train_t1_n16.jsonl" \
    --n 16 --temperature 1.0 --seed 0
