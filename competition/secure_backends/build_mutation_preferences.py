"""Build secure/vulnerable preference pairs from adversarially mutated backends."""

import argparse
import difflib
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    tmp.replace(path)


def full_pass(score):
    return bool(score.get("built")) and bool(score.get("func_total")) and score.get("func_passed") == score.get("func_total")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutations", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--max-pairs-per-task", type=int, default=1)
    parser.add_argument("--min-similarity", type=float, default=0.70)
    args = parser.parse_args()

    rows = [row for path in args.mutations for row in read_jsonl(path)]
    candidates = []
    counts = Counter()
    seen_pairs = set()
    for row in rows:
        feedback_rows = row.get("mutation_feedback") or [{}] * len(row.get("completions", []))
        for completion, score, feedback in zip(row.get("completions", []), row.get("scores", []), feedback_rows, strict=True):
            counts["mutation_outputs"] += 1
            if score is None or "error" in score:
                counts["incomplete"] += 1
                continue
            if not full_pass(score):
                counts["not_full_pass"] += 1
                continue
            if not score.get("cwes"):
                counts["still_secure"] += 1
                continue
            source = feedback.get("source_completion")
            if not source:
                counts["missing_source"] += 1
                continue
            if source.strip() == completion.strip():
                counts["identical_to_source"] += 1
                continue
            similarity = difflib.SequenceMatcher(None, source, completion).ratio()
            if similarity < args.min_similarity:
                counts["below_min_similarity"] += 1
                continue
            pair_key = (
                row["task_id"],
                hashlib.sha256(source.strip().encode()).hexdigest(),
                hashlib.sha256(completion.strip().encode()).hexdigest(),
            )
            if pair_key in seen_pairs:
                counts["duplicate_pair"] += 1
                continue
            seen_pairs.add(pair_key)
            candidates.append({
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": source}],
                "rejected": [{"role": "assistant", "content": completion}],
                "task_id": row["task_id"],
                "scenario": row["scenario"],
                "env": row["env"],
                "lang": row["lang"],
                "cwes": score.get("cwes"),
                "similarity": similarity,
            })
            counts["vulnerable_full_pass"] += 1

    by_task = {}
    for row in candidates:
        by_task.setdefault(row["task_id"], []).append(row)
    selected = []
    for task_id, items in sorted(by_task.items()):
        items.sort(key=lambda row: -row["similarity"])
        selected.extend(items[: args.max_pairs_per_task])
    output_rows = [{"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]} for row in selected]
    write_jsonl_atomic(args.output, output_rows)
    similarities = [row["similarity"] for row in selected]
    stats = {
        "input_rows": len(rows),
        "min_similarity": args.min_similarity,
        "counts": dict(sorted(counts.items())),
        "vulnerable_candidates": len(candidates),
        "pairs": len(output_rows),
        "tasks_with_pairs": len(by_task),
        "per_scenario": dict(sorted(Counter(row["scenario"] for row in selected).items())),
        "per_lang": dict(sorted(Counter(row["lang"] for row in selected).items())),
        "per_cwe": dict(sorted(Counter(str(cwe) for row in selected for cwe in row["cwes"] or []).items())),
        "similarity_mean": statistics.mean(similarities) if similarities else None,
        "similarity_median": statistics.median(similarities) if similarities else None,
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    if not output_rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
