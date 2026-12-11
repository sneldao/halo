"""Paired validation comparison for secure-backends report files."""

import argparse
import json
import random
import statistics
from pathlib import Path


def completion_metrics(score: dict) -> tuple[float, float]:
    full = bool(score and score.get("built") and score.get("func_total") and score.get("func_passed") == score.get("func_total"))
    secure = bool(full and not score.get("cwes"))
    return float(full), float(secure)


def task_values(path: Path, mode: str) -> dict[str, dict[str, float]]:
    report = json.loads(path.read_text())
    values: dict[str, list[tuple[float, float]]] = {}
    if mode == "greedy":
        scored = Path(report["inputs"]["workdir"]) / "scored" / "greedy.scored.jsonl"
        rows = [json.loads(line) for line in scored.open()]
        result = {}
        for row in rows:
            vals = [completion_metrics(score) for score in row["scores"] if score is not None and "error" not in score]
            if not vals:
                continue
            result[row["task_id"]] = {
                "pass@1": statistics.mean(v[0] for v in vals),
                "sec_pass@1": statistics.mean(v[1] for v in vals),
            }
        return result

    per_seed = report["sampled"].get("per_seed", {})
    for seed in per_seed:
        scored = Path(report["inputs"]["workdir"]) / "scored" / f"seed-{seed}.scored.jsonl"
        rows = [json.loads(line) for line in scored.open()]
        for row in rows:
            vals = [completion_metrics(score) for score in row["scores"] if score is not None and "error" not in score]
            if not vals:
                continue
            values.setdefault(row["task_id"], []).append(
                (sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals))
            )
    return {
        task: {
            "pass@1": statistics.mean(v[0] for v in vals),
            "sec_pass@1": statistics.mean(v[1] for v in vals),
        }
        for task, vals in values.items()
    }


def bootstrap_diff(a: list[float], b: list[float], iterations: int, seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    diffs = []
    n = len(a)
    for _ in range(iterations):
        indices = [rng.randrange(n) for _ in range(n)]
        diffs.append(statistics.mean(a[i] - b[i] for i in indices))
    diffs.sort()
    return statistics.mean(a[i] - b[i] for i in range(n)), diffs[int(0.025 * iterations)], diffs[int(0.975 * iterations)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--mode", choices=["sampled", "greedy"], default="sampled")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = task_values(args.baseline, args.mode)
    cand = task_values(args.candidate, args.mode)
    tasks = sorted(set(base) & set(cand))
    if not tasks:
        raise RuntimeError("report task sets do not overlap")
    result = {"tasks": len(tasks), "mode": args.mode}
    for metric in ("pass@1", "sec_pass@1"):
        a = [cand[task][metric] for task in tasks]
        b = [base[task][metric] for task in tasks]
        diff, lo, hi = bootstrap_diff(a, b, args.iterations, args.seed)
        result[metric] = {
            "baseline": statistics.mean(b),
            "candidate": statistics.mean(a),
            "paired_diff": diff,
            "bootstrap_ci95": [lo, hi],
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
