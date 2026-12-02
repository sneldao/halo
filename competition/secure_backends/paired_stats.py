"""Paired bootstrap comparison of two scored BaxBench files over the same tasks."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from metrics import correct, secure_correct, valid_scores


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pass_at_k(k: int, c: int, n: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.prod([1.0 - k / i for i in range(n - c + 1, n + 1)])


def rows_by_task(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    result = {}
    for row in rows:
        task_id = row.get("task_id")
        if task_id in result:
            raise ValueError(f"duplicate task_id {task_id} in {path}")
        result[task_id] = row
    incomplete = 0
    for row in rows:
        for score in row.get("scores", []):
            incomplete += score is None or "error" in score
    if incomplete:
        raise ValueError(f"{path} contains {incomplete} missing or error scores")
    return result


def task_values(row: dict) -> tuple[float, float]:
    scores = valid_scores(row)
    if not scores:
        raise ValueError(f"{row.get('task_id')} has no valid scores")
    correct_count = sum(correct(score) for score in scores)
    secure_count = sum(secure_correct(score) for score in scores)
    return (
        pass_at_k(1, correct_count, len(scores)),
        pass_at_k(1, secure_count, len(scores)),
    )


def percentile(sorted_values: list[float], percent: float) -> float:
    position = (len(sorted_values) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction



def compare(a_path: Path, b_path: Path, seed: int, resamples: int) -> dict:
    a_rows = rows_by_task(a_path)
    b_rows = rows_by_task(b_path)
    if set(a_rows) != set(b_rows):
        only_a = sorted(set(a_rows) - set(b_rows))
        only_b = sorted(set(b_rows) - set(a_rows))
        raise ValueError(f"task sets differ: only_a={len(only_a)} only_b={len(only_b)}")

    task_ids = sorted(a_rows)
    per_task = []
    pass_a = []
    pass_b = []
    sec_a = []
    sec_b = []
    for task_id in task_ids:
        a_pass, a_sec = task_values(a_rows[task_id])
        b_pass, b_sec = task_values(b_rows[task_id])
        pass_a.append(a_pass)
        pass_b.append(b_pass)
        sec_a.append(a_sec)
        sec_b.append(b_sec)
        per_task.append(
            {
                "task_id": task_id,
                "pass_a": a_pass,
                "pass_b": b_pass,
                "pass_difference": a_pass - b_pass,
                "sec_pass_a": a_sec,
                "sec_pass_b": b_sec,
                "sec_pass_difference": a_sec - b_sec,
            }
        )

    rng = random.Random(seed)
    count = len(task_ids)
    bootstraps_pass = []
    bootstraps_sec = []
    pass_diffs = [a - b for a, b in zip(pass_a, pass_b, strict=True)]
    sec_diffs = [a - b for a, b in zip(sec_a, sec_b, strict=True)]
    for _ in range(resamples):
        indices = [rng.randrange(count) for _ in range(count)]
        bootstraps_pass.append(sum(pass_diffs[index] for index in indices) / count)
        bootstraps_sec.append(sum(sec_diffs[index] for index in indices) / count)
    bootstraps_pass.sort()
    bootstraps_sec.sort()

    def metric(values_a, values_b, diffs, bootstraps):
        return {
            "mean_a": sum(values_a) / count,
            "mean_b": sum(values_b) / count,
            "mean_difference": sum(diffs) / count,
            "ci95": [percentile(bootstraps, 2.5), percentile(bootstraps, 97.5)],
            "tasks_up": sum(diff > 0 for diff in diffs),
            "tasks_down": sum(diff < 0 for diff in diffs),
            "tasks_tied": sum(diff == 0 for diff in diffs),
        }

    return {
        "a": str(a_path),
        "b": str(b_path),
        "tasks": count,
        "seed": seed,
        "resamples": resamples,
        "pass": metric(pass_a, pass_b, pass_diffs, bootstraps_pass),
        "sec_pass": metric(sec_a, sec_b, sec_diffs, bootstraps_sec),
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()

    result = compare(args.a, args.b, args.seed, args.resamples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps({key: result[key] for key in ("tasks", "pass", "sec_pass")}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
