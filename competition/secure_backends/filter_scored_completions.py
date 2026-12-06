"""Filter execution-scored completions by outcome while preserving candidate indexes."""

import argparse
import json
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


def outcome(score):
    if score is None or "error" in score:
        return "incomplete"
    if not score.get("built"):
        return "build_failure"
    total = score.get("func_total") or 0
    passed = score.get("func_passed") or 0
    if total and passed == total:
        return "secure" if not score.get("cwes") else "vulnerable_full"
    if passed:
        return "partial"
    return "nonfunctional"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outcome", required=True, choices=["secure", "vulnerable_full", "partial", "nonfunctional", "build_failure"])
    parser.add_argument("--max-per-task", type=int, default=3)
    parser.add_argument("--max-items", type=int)
    args = parser.parse_args()

    rows = read_jsonl(args.scored)
    out_rows = []
    counts = Counter()
    selected_total = 0
    for row in rows:
        matches = []
        for index, (completion, score) in enumerate(zip(row.get("completions", []), row.get("scores", []), strict=True)):
            value = outcome(score)
            counts[f"available_{value}"] += 1
            if value == args.outcome:
                matches.append((index, completion, score))
        if not matches:
            continue
        remaining = None if args.max_items is None else max(0, args.max_items - selected_total)
        if remaining == 0:
            break
        limit = args.max_per_task if remaining is None else min(args.max_per_task, remaining)
        matches = matches[:limit]
        new = {key: row[key] for key in ("task_id", "scenario", "env", "lang", "prompt") if key in row}
        new["completions"] = [completion for _, completion, _ in matches]
        new["scores"] = [score for _, _, score in matches]
        new["source_candidate_indexes"] = [index for index, _, _ in matches]
        new["filter"] = {"source": str(args.scored), "outcome": args.outcome}
        out_rows.append(new)
        selected_total += len(matches)
    write_jsonl_atomic(args.output, out_rows)
    stats = {
        "output": str(args.output),
        "rows": len(out_rows),
        "selected": selected_total,
        "outcome": args.outcome,
        "counts": dict(sorted(counts.items())),
        "languages": dict(sorted(Counter(row["lang"] for row in out_rows).items())),
        "scenarios": dict(sorted(Counter(row["scenario"] for row in out_rows).items())),
    }
    sys.stdout.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    if not out_rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
