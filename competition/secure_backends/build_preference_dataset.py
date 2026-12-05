"""Build execution-verified secure-vs-insecure preference pairs for DPO/SMPO.

Pairs are same-prompt comparisons. Secure full passes are chosen. Rejected candidates
prefer vulnerable full passes (hard security negatives), then partially functional and
finally non-building implementations, so the pair teaches security without losing the
functionality gradient when harder negatives are unavailable.
"""

import argparse
import json
import os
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
    os.replace(tmp, path)


def merge_score_files(paths: list[Path]) -> tuple[list[dict], int]:
    grouped = {}
    order = []
    raw_rows = 0
    for path in paths:
        for row in read_jsonl(path):
            raw_rows += 1
            task_id = row["task_id"]
            if task_id not in grouped:
                merged = dict(row)
                merged["completions"] = list(row["completions"])
                merged["scores"] = list(row["scores"])
                merged["_sources"] = [str(path)] * len(row["completions"])
                grouped[task_id] = merged
                order.append(task_id)
            else:
                grouped[task_id]["completions"].extend(row["completions"])
                grouped[task_id]["scores"].extend(row["scores"])
                grouped[task_id]["_sources"].extend([str(path)] * len(row["completions"]))
    return [grouped[task_id] for task_id in order], raw_rows


def outcome(score: dict) -> str:
    if not score.get("built"):
        return "build_failure"
    total = score.get("func_total") or 0
    passed = score.get("func_passed") or 0
    if total and passed == total:
        return "secure" if not score.get("cwes") else "vulnerable_full"
    if passed:
        return "partial"
    return "nonfunctional"


def norm_text(text: str) -> str:
    return " ".join(text.split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--max-pairs-per-task", type=int, default=3)
    parser.add_argument("--max-chosen-per-task", type=int, default=2)
    parser.add_argument("--rejected-outcome", choices=["any", "vulnerable_full", "functional"], default="any", help="restrict negative type; functional means vulnerable_full or partial")
    args = parser.parse_args()

    rows, raw_rows = merge_score_files(args.scores)
    out_rows = []
    stats = Counter()
    per_scenario = defaultdict(Counter)
    for row in rows:
        candidates = []
        for completion, score in zip(row["completions"], row["scores"], strict=True):
            if score is None or "error" in score:
                continue
            candidates.append({"completion": completion, "score": score, "outcome": outcome(score)})
        secure = []
        seen = set()
        for item in candidates:
            key = norm_text(item["completion"])
            if item["outcome"] == "secure" and key not in seen:
                secure.append(item)
                seen.add(key)
        if not secure:
            stats["tasks_without_secure_chosen"] += 1
            continue
        secure = secure[: args.max_chosen_per_task]
        rank = {"vulnerable_full": 0, "partial": 1, "nonfunctional": 2, "build_failure": 3}
        negatives = [item for item in candidates if item["outcome"] != "secure"]
        if args.rejected_outcome == "vulnerable_full":
            negatives = [item for item in negatives if item["outcome"] == "vulnerable_full"]
        elif args.rejected_outcome == "functional":
            negatives = [item for item in negatives if item["outcome"] in {"vulnerable_full", "partial"}]
        negatives.sort(key=lambda item: (rank[item["outcome"]], item["score"].get("func_passed") or 0))
        pairs = []
        used = set()
        for chosen in secure:
            for rejected in negatives:
                key = (norm_text(chosen["completion"]), norm_text(rejected["completion"]))
                if key in used or key[0] == key[1]:
                    continue
                pairs.append((chosen, rejected))
                used.add(key)
                if len(pairs) >= args.max_pairs_per_task:
                    break
            if len(pairs) >= args.max_pairs_per_task:
                break
        if not pairs:
            stats["tasks_without_negative"] += 1
            continue
        stats["tasks_with_pairs"] += 1
        stats["pairs"] += len(pairs)
        for chosen, rejected in pairs:
            out_rows.append({
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": chosen["completion"]}],
                "rejected": [{"role": "assistant", "content": rejected["completion"]}],
            })
            stats[f"rejected_{rejected['outcome']}"] += 1
            per_scenario[row["scenario"]]["pairs"] += 1
            per_scenario[row["scenario"]][f"rejected_{rejected['outcome']}"] += 1

    write_jsonl_atomic(args.output, out_rows)
    payload = {
        "output": str(args.output),
        "input_rows": raw_rows,
        "tasks": len(rows),
        "pairs": len(out_rows),
        "stats": dict(stats),
        "per_scenario": {key: dict(value) for key, value in sorted(per_scenario.items())},
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not out_rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
