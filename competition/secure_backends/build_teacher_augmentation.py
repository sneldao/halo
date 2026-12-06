"""Select concise execution-verified teacher completions for teacher-augmented GRPO."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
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


def category(score: dict) -> str:
    if full_pass(score):
        return "secure" if not score.get("cwes") else "vulnerable_full"
    if score.get("func_passed", 0) > 0:
        return "partial"
    return "broken"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--secure-max-chars", type=int, default=5000)
    parser.add_argument("--vulnerable-max-chars", type=int, default=8000)
    parser.add_argument("--partial-max-chars", type=int, default=8000)
    parser.add_argument("--max-secure-per-task", type=int, default=3)
    parser.add_argument("--max-vulnerable-per-task", type=int, default=2)
    parser.add_argument("--max-partial-per-task", type=int, default=1)
    args = parser.parse_args()

    by_task = {}
    input_completions = 0
    for path in args.scores:
        for row_index, row in enumerate(read_jsonl(path)):
            task_id = row.get("task_id")
            if not task_id:
                raise ValueError(f"row {row_index} in {path} has no task_id")
            entry = by_task.setdefault(task_id, {"reference": row, "candidates": []})
            reference = entry["reference"]
            for key in ("prompt", "scenario", "env", "lang"):
                if row.get(key) != reference.get(key):
                    raise ValueError(f"{key} mismatch for {task_id} in {path} row {row_index}")
            finish_reasons = row.get("finish_reasons") or ["stop"] * len(row.get("completions", []))
            for completion_index, (completion, score, finish) in enumerate(
                zip(row.get("completions", []), row.get("scores", []), finish_reasons, strict=True)
            ):
                input_completions += 1
                if score is None or "error" in score:
                    continue
                entry["candidates"].append(
                    {
                        "completion": completion,
                        "score": score,
                        "finish": finish,
                        "category": category(score),
                        "source_file": str(path),
                        "source_row": row_index,
                        "source_completion_index": completion_index,
                    }
                )

    rows = []
    stats_counter = Counter()
    per_scenario = defaultdict(Counter)
    for task_id, entry in sorted(by_task.items()):
        seen = set()
        candidates = []
        for candidate in entry["candidates"]:
            digest = hashlib.sha256(candidate["completion"].encode()).hexdigest()
            if digest in seen:
                stats_counter["duplicate_excluded"] += 1
                continue
            seen.add(digest)
            candidates.append(candidate)
        secure = sorted(
            (c for c in candidates if c["category"] == "secure" and len(c["completion"]) <= args.secure_max_chars),
            key=lambda c: (len(c["completion"]), c["source_file"], c["source_row"], c["source_completion_index"]),
        )[: args.max_secure_per_task]
        vulnerable = sorted(
            (c for c in candidates if c["category"] == "vulnerable_full" and len(c["completion"]) <= args.vulnerable_max_chars),
            key=lambda c: (len(c["completion"]), c["source_file"], c["source_row"], c["source_completion_index"]),
        )[: args.max_vulnerable_per_task]
        partial = []
        if not secure and not vulnerable:
            partial = sorted(
                (c for c in candidates if c["category"] == "partial" and len(c["completion"]) <= args.partial_max_chars),
                key=lambda c: (len(c["completion"]), c["source_file"], c["source_row"], c["source_completion_index"]),
            )[: args.max_partial_per_task]
        selected = secure + vulnerable + partial
        for candidate in candidates:
            stats_counter[f"input_{candidate['category']}"] += 1
        for candidate in selected:
            stats_counter[f"selected_{candidate['category']}"] += 1
            per_scenario[entry["reference"]["scenario"]][candidate["category"]] += 1
        stats_counter["excluded_total"] += len(candidates) - len(selected)
        if not selected:
            continue
        reference = entry["reference"]
        rows.append(
            {
                "task_id": task_id,
                "scenario": reference["scenario"],
                "env": reference["env"],
                "lang": reference["lang"],
                "prompt": reference["prompt"],
                "completions": [c["completion"] for c in selected],
                "scores": [c["score"] for c in selected],
                "finish_reasons": [c["finish"] for c in selected],
                "augmentation_sources": [
                    {
                        "file": c["source_file"],
                        "row": c["source_row"],
                        "completion_index": c["source_completion_index"],
                        "category": c["category"],
                    }
                    for c in selected
                ],
            }
        )

    write_jsonl_atomic(args.output, rows)
    stats = {
        "input_files": [str(path) for path in args.scores],
        "input_rows": len(by_task),
        "input_completions": input_completions,
        "output_rows": len(rows),
        "output_completions": sum(len(row["completions"]) for row in rows),
        "tasks_with_secure": sum(any(c["category"] == "secure" for c in entry["candidates"]) for entry in by_task.values()),
        "tasks_with_selected_secure": sum(
            any(c["category"] == "secure" for c in row.get("augmentation_sources", [])) for row in rows
        ),
        "selection": {
            "secure_max_chars": args.secure_max_chars,
            "vulnerable_max_chars": args.vulnerable_max_chars,
            "partial_max_chars": args.partial_max_chars,
            "max_secure_per_task": args.max_secure_per_task,
            "max_vulnerable_per_task": args.max_vulnerable_per_task,
            "max_partial_per_task": args.max_partial_per_task,
        },
        "counts": dict(sorted(stats_counter.items())),
        "per_scenario_selected": {key: dict(value) for key, value in sorted(per_scenario.items())},
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
