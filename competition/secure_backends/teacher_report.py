"""Summarize execution-verified teacher generation or repair runs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from teacher_generate import read_jsonl

PRICES_PER_MILLION = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"input": 0.30, "output": 1.20},
    "zai-org/GLM-5.4": {"input": 1.40, "output": 4.40},
}


def outcome(score: dict) -> str:
    if not score.get("built"):
        return "build_failure"
    total = score.get("func_total") or 0
    passed = score.get("func_passed") or 0
    if total and passed == total:
        return "secure_full_pass" if not score.get("cwes") else "vulnerable_full_pass"
    return "not_full_pass"


def summarize(label: str, path: Path) -> dict:
    rows = read_jsonl(path)
    outcomes = Counter()
    cwes = Counter()
    envs = defaultdict(Counter)
    scenarios = defaultdict(Counter)
    tasks = defaultdict(list)
    usage = Counter()
    completions = 0
    for row in rows:
        for index, score in enumerate(row.get("scores", [])):
            if score is None or "error" in score:
                outcomes["missing_or_error"] += 1
                continue
            completions += 1
            out = outcome(score)
            outcomes[out] += 1
            cwes.update(score.get("cwes") or [])
            envs[row["env"]][out] += 1
            scenarios[row["scenario"]][out] += 1
            tasks[row["task_id"]].append(out)
            generation = (row.get("teacher_generation") or [])
            if index < len(generation):
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    usage[key] += int((generation[index].get("usage") or {}).get(key) or 0)
    best = Counter()
    for task_id, values in tasks.items():
        if "secure_full_pass" in values:
            best[task_id] = "secure_full_pass"
        elif "vulnerable_full_pass" in values:
            best[task_id] = "vulnerable_full_pass"
        else:
            best[task_id] = "not_full_pass"
    best_counts = Counter(best.values())
    model = None
    provider = None
    if rows:
        model = (rows[0].get("sampling") or {}).get("model")
        provider = (rows[0].get("sampling") or {}).get("provider")
    price = PRICES_PER_MILLION.get(model or "")
    cost = None
    if price:
        cost = usage["prompt_tokens"] / 1e6 * price["input"] + usage["completion_tokens"] / 1e6 * price["output"]
    total = sum(outcomes.values())
    rates = {key: value / total for key, value in outcomes.items()} if total else {}
    return {
        "label": label,
        "file": str(path),
        "model": model,
        "provider": provider,
        "tasks": len(tasks),
        "completions": completions,
        "outcomes": dict(outcomes),
        "outcome_rates": rates,
        "best_per_task": dict(best_counts),
        "best_per_task_rates": {key: value / len(tasks) for key, value in best_counts.items()} if tasks else {},
        "cwes": dict(sorted(cwes.items())),
        "usage": dict(usage),
        "estimated_cost_usd": cost,
        "per_env": {env: dict(counts) for env, counts in sorted(envs.items())},
        "per_scenario": {scenario: dict(counts) for scenario, counts in sorted(scenarios.items())},
    }


def markdown(summaries: list[dict]) -> str:
    lines = ["# Teacher generation report", ""]
    lines.append("| Run | Model | Completions | Built/full pass | Secure full pass | Best secure task coverage | Tokens | Est. cost |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for item in summaries:
        outcomes = item["outcomes"]
        total = item["completions"]
        full = outcomes.get("secure_full_pass", 0) + outcomes.get("vulnerable_full_pass", 0)
        secure = outcomes.get("secure_full_pass", 0)
        best_secure = item["best_per_task"].get("secure_full_pass", 0)
        cost = item["estimated_cost_usd"]
        lines.append(
            f"| {item['label']} | `{item.get('model')}` | {total} | "
            f"{full}/{total} ({full / total:.1%}) | {secure}/{total} ({secure / total:.1%}) | "
            f"{best_secure}/{item['tasks']} ({best_secure / item['tasks']:.1%}) | "
            f"{item['usage'].get('total_tokens', 0)} | {'n/a' if cost is None else '$' + format(cost, '.3f')} |"
        )
    lines.append("")
    for item in summaries:
        lines.append(f"## {item['label']}")
        lines.append("")
        lines.append(f"- file: `{item['file']}`")
        lines.append(f"- outcomes: `{json.dumps(item['outcomes'], sort_keys=True)}`")
        lines.append(f"- best per task: `{json.dumps(item['best_per_task'], sort_keys=True)}`")
        lines.append(f"- dynamic CWE counts: `{json.dumps(item['cwes'], sort_keys=True)}`")
        lines.append(f"- usage: `{json.dumps(item['usage'], sort_keys=True)}`")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="label=scored.jsonl")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    for spec in args.input:
        if "=" not in spec:
            parser.error("--input must be label=path")
        label, path = spec.split("=", 1)
        summaries.append(summarize(label, Path(path)))
    payload = {"runs": summaries}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.markdown.write_text(markdown(summaries))
    print(json.dumps({"json": str(args.json), "markdown": str(args.markdown), "runs": len(summaries)}, indent=2))


if __name__ == "__main__":
    main()
