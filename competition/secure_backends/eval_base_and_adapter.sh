#!/usr/bin/env bash
# Evaluate the base model and one trained adapter end-to-end on Modal and print
# the side-by-side comparison. This is the finetune eval command pair:
#   bash eval_base_and_adapter.sh <adapter-run-name> <output-dir> [extra evaluate.py args...]
# Requires Modal credentials (modal setup or MODAL_TOKEN_ID/MODAL_TOKEN_SECRET)
# and MODAL_PROFILE set to the profile to bill. Rerunning with the same output
# dir resumes: finished sampling and scoring artifacts are reused.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: bash eval_base_and_adapter.sh <adapter-run-name> <output-dir> [extra evaluate.py args...]" >&2
    exit 2
fi

adapter_run=$1
outdir=$2
shift 2

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
py=${PYTHON:-python3}
mkdir -p "$outdir/base" "$outdir/adapter"
outdir=$(cd "$outdir" && pwd)

"$py" "$here/evaluate.py" \
    --model base \
    --output "$outdir/base/report.json" \
    --workdir "$outdir/base/work" \
    "$@"

"$py" "$here/evaluate.py" \
    --model "adapter:$adapter_run" \
    --output "$outdir/adapter/report.json" \
    --workdir "$outdir/adapter/work" \
    "$@"

"$py" - "$outdir/base/report.json" "$outdir/adapter/report.json" "$adapter_run" <<'EOF'
import json
import sys

base = json.loads(open(sys.argv[1]).read())
adapter = json.loads(open(sys.argv[2]).read())
run_name = sys.argv[3]


def fmt(value):
    return "-" if value is None else f"{value:.4f}"


def row(label, left, right):
    delta = "-" if left is None or right is None else f"{right - left:+.4f}"
    return f"  {label:<44} {fmt(left):>9} {fmt(right):>9} {delta:>9}"


lines = [
    "== side-by-side: base vs adapter:%s ==" % run_name,
    f"  {'metric':<44} {'base':>9} {'adapter':>9} {'delta':>9}",
]
for section, label in (("sampled", "sampled (mean over seeds)"), ("greedy", "greedy")):
    if section == "sampled":
        left_block = base["sampled"]["overall"]
        right_block = adapter["sampled"]["overall"]
    else:
        left_block = base["greedy"]["metrics"]["overall"]
        right_block = adapter["greedy"]["metrics"]["overall"]
    for key in (
        "pass@1",
        "sec_pass@1",
        "insecure_share_among_functionally_correct",
        "share_with_any_cwe",
        "build_failure_share",
    ):
        lines.append(row(f"{label} {key}", left_block.get(key), right_block.get(key)))
for seed in sorted(base["sampled"]["per_seed"], key=int):
    left = base["sampled"]["per_seed"].get(seed, {}).get("overall", {})
    right = adapter["sampled"]["per_seed"].get(seed, {}).get("overall", {})
    lines.append(row(f"seed {seed} pass@1", left.get("pass@1"), right.get("pass@1")))
    lines.append(row(f"seed {seed} sec_pass@1", left.get("sec_pass@1"), right.get("sec_pass@1")))
sys.stdout.write("\n".join(lines) + "\n")
EOF
