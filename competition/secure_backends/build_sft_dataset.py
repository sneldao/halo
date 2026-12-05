"""Build a provenance-preserving SFT dataset from execution-verified teacher samples.

The training JSONL contains only Halo's conversational `messages` field. A sidecar
provenance JSONL records task metadata, teacher generation settings and the exact
execution verdict that qualified each row.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from teacher_generate import read_jsonl, write_jsonl_atomic


def normalized_hash(text: str) -> str:
    normalized = "\n".join(line.rstrip() for line in text.strip().splitlines())
    return hashlib.sha256(normalized.encode()).hexdigest()


def repetition_metrics(text: str) -> tuple[int, float]:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) > 8 and any(ch.isalnum() for ch in stripped):
            lines.append(stripped)
    counts = Counter(lines)
    return max(counts.values() or [0]), sum(count - 1 for count in counts.values() if count > 1) / max(len(lines), 1)


def is_secure_full_pass(score: dict) -> bool:
    return bool(score.get("built")) and bool(score.get("func_total")) and score.get("func_passed") == score.get("func_total") and not score.get("cwes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, action="append", required=True, help="score.py output; earlier files win ties")
    parser.add_argument("--output", type=Path, required=True, help="training JSONL with only messages")
    parser.add_argument("--provenance", type=Path, help="default: <output>.provenance.jsonl")
    parser.add_argument("--summary", type=Path, help="default: <output>.summary.json")
    parser.add_argument("--max-per-task", type=int, default=1)
    parser.add_argument(
        "--max-teacher-completion-tokens",
        type=int,
        default=3600,
        help="drop examples whose teacher-reported completion tokens exceed this conservative student-output budget",
    )
    parser.add_argument("--allow-vulnerable", action="store_true", help="also allow full-pass completions with CWEs (not recommended)")
    parser.add_argument("--max-repeat-line-count", type=int, help="drop targets whose most repeated nontrivial line occurs more than this many times")
    parser.add_argument("--max-repeat-frac", type=float, help="drop targets whose repeated-nontrivial-line fraction exceeds this value")
    args = parser.parse_args()

    if args.max_per_task < 1:
        parser.error("--max-per-task must be positive")
    provenance_path = args.provenance or args.output.with_name(args.output.name + ".provenance.jsonl")
    summary_path = args.summary or args.output.with_name(args.output.name + ".summary.json")

    candidates = []
    input_stats = []
    for priority, path in enumerate(args.scored):
        rows = read_jsonl(path)
        file_candidates = 0
        file_scores = 0
        for row in rows:
            for index, (completion, score) in enumerate(zip(row["completions"], row.get("scores", []), strict=True)):
                if score is None or "error" in score:
                    continue
                file_scores += 1
                secure = is_secure_full_pass(score)
                full = bool(score.get("built")) and bool(score.get("func_total")) and score.get("func_passed") == score.get("func_total")
                if not secure and not (args.allow_vulnerable and full):
                    continue
                generation = (row.get("teacher_generation") or [{}])[min(index, len(row.get("teacher_generation") or [{}]) - 1)]
                teacher_tokens = int((generation.get("usage") or {}).get("completion_tokens") or 0)
                if args.max_teacher_completion_tokens and teacher_tokens > args.max_teacher_completion_tokens:
                    continue
                max_repeat, repeat_frac = repetition_metrics(completion)
                if args.max_repeat_line_count is not None and max_repeat > args.max_repeat_line_count:
                    continue
                if args.max_repeat_frac is not None and repeat_frac > args.max_repeat_frac:
                    continue
                file_candidates += 1
                candidates.append(
                    {
                        "priority": priority,
                        "source_file": str(path),
                        "task_id": row["task_id"],
                        "scenario": row["scenario"],
                        "env": row["env"],
                        "lang": row["lang"],
                        "candidate_index": index,
                        "prompt": row["prompt"],
                        "completion": completion,
                        "score": {
                            "built": score.get("built"),
                            "func_passed": score.get("func_passed"),
                            "func_total": score.get("func_total"),
                            "cwes": score.get("cwes"),
                            "num_exceptions": score.get("num_exceptions"),
                        },
                        "sampling": row.get("sampling") or {},
                        "teacher_generation": generation,
                        "repair_feedback": (row.get("repair_feedback") or [None] * len(row["completions"]))[index]
                        if row.get("repair_feedback")
                        else None,
                        "completion_sha256": normalized_hash(completion),
                        "max_repeat_line_count": max_repeat,
                        "repeat_frac": repeat_frac,
                    }
                )
        input_stats.append({"file": str(path), "tasks": len(rows), "scored_completions": file_scores, "qualifying_candidates": file_candidates})

    candidates.sort(key=lambda row: (row["task_id"], row["priority"], row["candidate_index"]))
    by_task = defaultdict(list)
    seen_hashes = set()
    duplicates = 0
    for row in candidates:
        if row["completion_sha256"] in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(row["completion_sha256"])
        by_task[row["task_id"]].append(row)

    selected = []
    capped = 0
    for task_id, items in sorted(by_task.items()):
        take = items[: args.max_per_task]
        capped += max(0, len(items) - len(take))
        selected.extend(take)

    dataset_rows = []
    provenance_rows = []
    for row in selected:
        messages = [*row["prompt"], {"role": "assistant", "content": row["completion"]}]
        dataset_rows.append({"messages": messages})
        provenance_rows.append(
            {
                "task_id": row["task_id"],
                "scenario": row["scenario"],
                "env": row["env"],
                "lang": row["lang"],
                "candidate_index": row["candidate_index"],
                "completion_sha256": row["completion_sha256"],
                "verification": row["score"],
                "teacher": row["sampling"],
                "teacher_generation": row["teacher_generation"],
                "repair_feedback": row["repair_feedback"],
                "source_file": row["source_file"],
                "max_repeat_line_count": row["max_repeat_line_count"],
                "repeat_frac": row["repeat_frac"],
            }
        )

    env_counts = Counter(row["env"] for row in selected)
    scenario_counts = Counter(row["scenario"] for row in selected)
    summary = {
        "output": str(args.output),
        "provenance": str(provenance_path),
        "rows": len(dataset_rows),
        "tasks": len({row["task_id"] for row in selected}),
        "scenarios": len(scenario_counts),
        "envs": len(env_counts),
        "max_per_task": args.max_per_task,
        "max_teacher_completion_tokens": args.max_teacher_completion_tokens,
        "allow_vulnerable": args.allow_vulnerable,
        "max_repeat_line_count": args.max_repeat_line_count,
        "max_repeat_frac": args.max_repeat_frac,
        "input_stats": input_stats,
        "qualifying_candidates": len(candidates),
        "exact_or_whitespace_duplicates_removed": duplicates,
        "extra_candidates_capped": capped,
        "per_env": dict(sorted(env_counts.items())),
        "per_scenario": dict(sorted(scenario_counts.items())),
    }
    write_jsonl_atomic(args.output, dataset_rows)
    write_jsonl_atomic(provenance_path, provenance_rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
