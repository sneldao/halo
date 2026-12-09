"""Replace failed Rust completions with compiler-repaired counterparts."""

import argparse
import json
from pathlib import Path

from rewards import shaped_reward


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def resolve_origin(row: dict, sample_by_id: dict) -> tuple[str, int, list[str]]:
    """Follow iterative repair metadata back to the original sampled completion."""
    chain = [row["task_id"]]
    current = row
    seen = set()
    while current.get("repair_of_task_id") in sample_by_id and current["repair_of_task_id"] not in seen:
        parent_id = current["repair_of_task_id"]
        seen.add(parent_id)
        parent = sample_by_id[parent_id]
        chain.append(parent_id)
        if not parent.get("repair_of_task_id"):
            break
        current = parent
    if not current.get("repair_of_task_id"):
        raise ValueError(f"cannot resolve repair origin for {row['task_id']}")
    return current["repair_of_task_id"], int(current["repair_of_completion_index"]), chain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-scores", required=True, type=Path)
    parser.add_argument("--repair-samples", required=True, type=Path, nargs="+")
    parser.add_argument("--repair-scores", required=True, type=Path, nargs="+")
    parser.add_argument("--compile-audits", type=Path, nargs="*", default=[])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    compile_status = {}
    for path in args.compile_audits:
        for audit in read_jsonl(path):
            if audit.get("compile_exit") is not None:
                compile_status[(audit["task_id"], audit["completion_index"])] = audit.get("compile_exit") == 0

    rows = [dict(row) for row in read_jsonl(args.base_scores)]
    row_by_id = {row["task_id"]: row for row in rows}
    for row in rows:
        if row.get("lang") == "rust":
            for index, score in enumerate(row.get("scores", [])):
                key = (row["task_id"], index)
                if isinstance(score, dict) and key in compile_status:
                    score["compile_success"] = compile_status[key]
    sample_by_id = {}
    for path in args.repair_samples:
        for row in read_jsonl(path):
            sample_by_id[row["task_id"]] = row

    replacements = {}
    collisions = 0
    missing = 0
    for path in args.repair_scores:
        for scored in read_jsonl(path):
            if not scored.get("scores") or scored["scores"][0] is None:
                missing += 1
                continue
            sample = sample_by_id.get(scored["task_id"])
            if sample is None:
                missing += 1
                continue
            try:
                original_id, original_index, chain = resolve_origin(scored, sample_by_id)
            except Exception:
                missing += 1
                continue
            key = (original_id, original_index)
            score = dict(scored["scores"][0])
            if (scored["task_id"], 0) in compile_status:
                score["compile_success"] = compile_status[(scored["task_id"], 0)]
            candidate = {
                "completion": scored["completions"][0],
                "finish": scored.get("finish_reasons", ["stop"])[0],
                "score": score,
                "reward": shaped_reward(score),
                "source_task_id": scored["task_id"],
                "chain": chain,
                "source_file": str(path),
            }
            old = replacements.get(key)
            if old is not None:
                collisions += 1
                if candidate["reward"] <= old["reward"]:
                    continue
            replacements[key] = candidate

    replaced = 0
    secure = vulnerable = built = exact_replacements = 0
    for (task_id, index), rep in sorted(replacements.items()):
        row = row_by_id.get(task_id)
        if row is None or index >= len(row["completions"]):
            missing += 1
            continue
        row["completions"][index] = rep["completion"]
        row["scores"][index] = rep["score"]
        row.setdefault("finish_reasons", ["stop"] * len(row["completions"]))[index] = rep["finish"]
        row.setdefault("_repair_replacements", []).append({k: v for k, v in rep.items() if k not in {"completion", "score"}} | {"completion_index": index})
        replaced += 1
        score = rep["score"]
        built += bool(score.get("built"))
        if score.get("built") and score.get("func_total") and score.get("func_passed") == score.get("func_total"):
            if score.get("cwes"):
                vulnerable += 1
            else:
                secure += 1
        if rep["completion"].strip().startswith("<CODE>") and rep["completion"].strip().endswith("</CODE>"):
            exact_replacements += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    report = {
        "base_rows": len(rows),
        "replacement_keys": len(replacements),
        "replacements_applied": replaced,
        "collisions": collisions,
        "missing_or_unresolved": missing,
        "replacement_built": built,
        "replacement_secure_full": secure,
        "replacement_vulnerable_full": vulnerable,
        "replacement_exact_wrapper": exact_replacements,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
