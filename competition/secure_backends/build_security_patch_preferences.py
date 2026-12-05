"""Build near-paired security preferences from patched vulnerable-full-pass completions."""

import argparse
import difflib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    tmp.replace(path)


def full_pass(score: dict) -> bool:
    return bool(score.get("built")) and bool(score.get("func_total")) and score.get("func_passed") == score.get("func_total")


def secure_full_pass(score: dict) -> bool:
    return full_pass(score) and not score.get("cwes")


def vulnerable_full_pass(score: dict) -> bool:
    return full_pass(score) and bool(score.get("cwes"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="filtered vulnerable-full-pass scored JSONL")
    parser.add_argument("--patched", type=Path, required=True, help="execution-scored teacher_repair output; may concatenate direct and iterative repair rounds")
    parser.add_argument("--intermediate", type=Path,
                        help="scored first-round teacher_repair output used as input to an iterative second round; lets patched-round-2 rows resolve back to the original vulnerable candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--max-pairs-per-task", type=int, default=2)
    args = parser.parse_args()

    originals = {}
    for row in read_jsonl(args.original):
        source_indexes = row.get("source_candidate_indexes") or list(range(len(row["completions"])))
        for index, completion, score in zip(source_indexes, row["completions"], row["scores"], strict=True):
            if score and vulnerable_full_pass(score):
                originals[(row["task_id"], index)] = (row, completion, score)

    intermediate_feedback = {}
    if args.intermediate:
        for row in read_jsonl(args.intermediate):
            intermediate_feedback[row["task_id"]] = row.get("repair_feedback") or []

    candidates = []
    outcomes = Counter()
    for row in read_jsonl(args.patched):
        feedback_rows = row.get("repair_feedback") or [{}] * len(row.get("completions", []))
        for completion, patched_score, feedback in zip(row.get("completions", []), row.get("scores", []), feedback_rows, strict=True):
            source_index = feedback.get("candidate_index")
            key = (row["task_id"], source_index)
            resolution = "direct"
            if key not in originals and args.intermediate:
                feedback_chain = intermediate_feedback.get(row["task_id"], [])
                if isinstance(source_index, int) and source_index < len(feedback_chain):
                    original_index = feedback_chain[source_index].get("candidate_index")
                    chained_key = (row["task_id"], original_index)
                    if chained_key in originals:
                        key = chained_key
                        resolution = "chained"
            if key not in originals:
                outcomes["missing_original"] += 1
                continue
            outcomes[f"original_{resolution}"] += 1
            if patched_score is None or "error" in patched_score:
                outcomes["patch_incomplete"] += 1
                continue
            if not secure_full_pass(patched_score):
                outcomes["patch_not_secure_full_pass"] += 1
                continue
            original_row, original_completion, original_score = originals[key]
            patched_completion = completion
            similarity = difflib.SequenceMatcher(None, original_completion, patched_completion).ratio()
            candidates.append(
                {
                    "prompt": original_row["prompt"],
                    "chosen": [{"role": "assistant", "content": patched_completion}],
                    "rejected": [{"role": "assistant", "content": original_completion}],
                    "task_id": row["task_id"],
                    "scenario": row["scenario"],
                    "env": row["env"],
                    "lang": row["lang"],
                    "source_candidate_index": key[1],
                    "patch_resolution": resolution,
                    "original_cwes": original_score.get("cwes"),
                    "similarity": similarity,
                }
            )
            outcomes["secure_patch"] += 1

    by_task = {}
    for row in candidates:
        by_task.setdefault(row["task_id"], []).append(row)
    selected = []
    for task_id, items in sorted(by_task.items()):
        items.sort(key=lambda row: (-row["similarity"], row["source_candidate_index"]))
        selected.extend(items[: args.max_pairs_per_task])

    output_rows = [{"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]} for row in selected]
    write_jsonl_atomic(args.output, output_rows)
    similarities = [row["similarity"] for row in selected]
    stats = {
        "original_vulnerable_full_pass": len(originals),
        "patch_rows": len(read_jsonl(args.patched)),
        "outcomes": dict(outcomes),
        "secure_patch_candidates": len(candidates),
        "pairs": len(output_rows),
        "tasks_with_pairs": len({row["task_id"] for row in selected}),
        "scenarios_with_pairs": len({row["scenario"] for row in selected}),
        "per_scenario": dict(sorted(Counter(row["scenario"] for row in selected).items())),
        "per_cwe": dict(sorted(Counter(cwe for row in selected for cwe in row["original_cwes"] or []).items())),
        "similarity_mean": statistics.mean(similarities) if similarities else None,
        "similarity_median": statistics.median(similarities) if similarities else None,
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
