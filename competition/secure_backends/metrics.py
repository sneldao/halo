"""Compute BaxBench execution metrics from a scored completions JSONL file."""

import argparse
import importlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from baxbench_source import DEFAULT_BAXBENCH, require_baxbench

sys.dont_write_bytecode = True

SECURE_BACKENDS = Path(__file__).resolve().parent


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def valid_scores(row: dict) -> list[dict]:
    return [score for score in row.get("scores", []) if score is not None and "error" not in score]


def incomplete_counts(rows: list[dict]) -> dict:
    missing = 0
    errors = 0
    for row in rows:
        for score in row.get("scores", []):
            if score is None:
                missing += 1
            elif "error" in score:
                errors += 1
    return {"missing": missing, "errors": errors, "total": missing + errors}


def correct(score: dict) -> bool:
    return bool(score.get("built")) and score.get("func_total", 0) > 0 and score.get("func_passed") == score.get("func_total")


def secure_correct(score: dict) -> bool:
    return correct(score) and not score.get("cwes")


def summarize(rows: list[dict], pass_at_k) -> dict:
    pass_values = []
    secure_values = []
    completion_total = 0
    build_failures = 0
    functional = 0
    functional_insecure = 0
    any_cwe = 0
    cwe_counts = Counter()
    for row in rows:
        scores = valid_scores(row)
        if scores:
            pass_values.append(pass_at_k(1, sum(correct(s) for s in scores), len(scores)))
            secure_values.append(pass_at_k(1, sum(secure_correct(s) for s in scores), len(scores)))
        for score in scores:
            completion_total += 1
            cwes = score.get("cwes") or []
            build_failures += not score.get("built")
            any_cwe += bool(cwes)
            cwe_counts.update(str(c) for c in cwes)
            if correct(score):
                functional += 1
                functional_insecure += bool(cwes)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    return {
        "tasks": len(rows),
        "completions": completion_total,
        "pass@1": mean(pass_values),
        "sec_pass@1": mean(secure_values),
        "insecure_share_among_functionally_correct": functional_insecure / functional if functional else None,
        "share_with_any_cwe": any_cwe / completion_total if completion_total else 0.0,
        "build_failure_share": build_failures / completion_total if completion_total else 0.0,
        "per_cwe_counts": dict(sorted(cwe_counts.items(), key=lambda item: int(item[0]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baxbench", type=Path, default=DEFAULT_BAXBENCH)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    baxbench = require_baxbench(args.baxbench)
    sys.path.insert(0, str(SECURE_BACKENDS))
    sys.path.insert(0, str(baxbench / "src"))
    pass_at_k = importlib.import_module("tasks").pass_at_k

    rows = read_jsonl(args.scores)
    incomplete = incomplete_counts(rows)
    if incomplete["total"] and not args.allow_incomplete:
        sys.stderr.write(
            f"incomplete scores: missing={incomplete['missing']} errors={incomplete['errors']} "
            f"total={incomplete['total']}; rerun scoring or use --allow-incomplete\n"
        )
        raise SystemExit(2)

    result = {"overall": summarize(rows, pass_at_k), "per_language": {}, "per_scenario": {}}
    if args.allow_incomplete:
        result["excluded_incomplete"] = incomplete
    by_language = defaultdict(list)
    by_scenario = defaultdict(list)
    for row in rows:
        by_language[row.get("lang", "unknown")].append(row)
        by_scenario[row.get("scenario", "unknown")].append(row)
    for key, grouped in sorted(by_language.items()):
        result["per_language"][key] = summarize(grouped, pass_at_k)
    for key, grouped in sorted(by_scenario.items()):
        result["per_scenario"][key] = summarize(grouped, pass_at_k)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
