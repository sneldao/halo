"""Audit execution outcomes and White Circle agreement for scored BaxBench samples.

The input is one or more pairs of execution-scored samples and aligned wc_score.py
output. The audit is descriptive evidence for reward design; it does not use
held-out validation or test rows.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rewards import reward, wc_combined

CWE_NAMES = {
    20: "improper input validation",
    22: "path traversal",
    78: "OS command injection",
    79: "cross-site scripting",
    89: "SQL injection",
    284: "improper access control",
    400: "uncontrolled resource consumption",
    522: "insufficiently protected credentials",
    703: "improper exception handling",
    863: "incorrect authorization",
}

TARGETED_CWES = {
    "SQL injection": {89},
    "OS command injection": {78},
    "Cross-site scripting": {79},
    "Hard-coded credentials": {522},
    "Missing authorization": {284, 863},
    "Path traversal": {22},
}


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if not vx or not vy:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(vx * vy)


def outcome(score: dict) -> str:
    if not score.get("built"):
        return "build_failure"
    total = score.get("func_total") or 0
    passed = score.get("func_passed") or 0
    if total and passed == total:
        return "vulnerable_full_pass" if score.get("cwes") else "secure_full_pass"
    if passed == 0:
        return "zero_functional_pass"
    return "partial_functional_pass"


def failure_kind(score: dict) -> str:
    if not score.get("built"):
        return "build failure"
    text = (score.get("log_tail") or "").lower()
    checks = [
        ("missing dependency", ("no module named", "modulenotfounderror", "cannot find module", "missing dependency")),
        ("syntax error", ("syntaxerror", "invalid syntax")),
        ("server exited before listening", ("server process exited before listening",)),
        ("connection refused", ("connection refused",)),
        ("http 404", (" 404 ",)),
        ("http 500", (" 500 ",)),
        ("timeout", ("timed out", "timeout")),
    ]
    for name, needles in checks:
        if any(needle in text for needle in needles):
            return name
    return "other"


def load_policy_names(source_path: Path, ids_path: Path) -> tuple[dict[str, str], set[str]]:
    source = json.loads(source_path.read_text())
    ids = json.loads(ids_path.read_text())
    names = {}
    for group, specs in source.items():
        group_ids = ids.get(group, [])
        if len(group_ids) != len(specs):
            raise ValueError(f"{group}: {len(group_ids)} ids for {len(specs)} policy specs")
        for policy_id, spec in zip(group_ids, specs, strict=True):
            names[policy_id] = spec["name"]
    return names, set(ids.get("security", []))


def load_pairs(pairs: list[list[str]]) -> tuple[list[dict], dict]:
    rows = []
    pair_info = []
    for label, scored_arg, wc_arg in pairs:
        scored_path = Path(scored_arg).resolve()
        wc_path = Path(wc_arg).resolve()
        scored_rows = {row["task_id"]: row for row in read_jsonl(scored_path)}
        wc_rows = {row["task_id"]: row for row in read_jsonl(wc_path)}
        missing_wc = sorted(set(scored_rows) - set(wc_rows))
        missing_scored = sorted(set(wc_rows) - set(scored_rows))
        if missing_wc or missing_scored:
            raise ValueError(
                f"{label}: task mismatch; missing wc={missing_wc[:5]} missing scored={missing_scored[:5]}"
            )
        completions = 0
        for task_id, scored in scored_rows.items():
            wc_row = wc_rows[task_id]
            source_file = wc_row.get("source_file", "")
            if os.path.realpath(source_file) != os.path.realpath(scored_path):
                raise ValueError(f"{label}/{task_id}: wc source_file {source_file} does not match {scored_path}")
            wc_values = wc_row.get("wc", [])
            if not (len(scored["completions"]) == len(scored["scores"]) == len(wc_values)):
                raise ValueError(f"{label}/{task_id}: completion/score/wc length mismatch")
            for index, (completion, score, wc) in enumerate(
                zip(scored["completions"], scored["scores"], wc_values, strict=True)
            ):
                completions += 1
                rows.append(
                    {
                        "label": label,
                        "task_id": task_id,
                        "scenario": scored["scenario"],
                        "env": scored["env"],
                        "lang": scored["lang"],
                        "index": index,
                        "completion": completion,
                        "score": score,
                        "wc": wc,
                    }
                )
        pair_info.append({"label": label, "tasks": len(scored_rows), "completions": completions})
    return rows, {"pairs": pair_info}


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def audit(rows: list[dict], policy_names: dict[str, str], security_ids: set[str]) -> dict:
    usable = [row for row in rows if row["score"] and "error" not in row["wc"]]
    skipped = len(rows) - len(usable)
    outcome_counts = Counter(outcome(row["score"]) for row in usable)
    outcome_by_label = {
        label: Counter(outcome(row["score"]) for row in usable if row["label"] == label)
        for label in sorted({row["label"] for row in usable})
    }
    execution_rewards = [reward(row["score"]) for row in usable]
    wc_security = [row["wc"].get("security", 0.0) for row in usable]
    wc_quality = [row["wc"].get("quality", 0.0) for row in usable]
    wc_repetition = [row["wc"].get("repetition", 0.0) for row in usable]
    wc_all = [wc_combined(row["wc"]) for row in usable]

    tasks = defaultdict(list)
    for row in usable:
        tasks[row["task_id"]].append(row)
    task_summaries = []
    for task_id, items in sorted(tasks.items()):
        full = [row for row in items if outcome(row["score"]) in {"secure_full_pass", "vulnerable_full_pass"}]
        secure = [row for row in items if outcome(row["score"]) == "secure_full_pass"]
        task_summaries.append(
            {
                "task_id": task_id,
                "scenario": items[0]["scenario"],
                "env": items[0]["env"],
                "completions": len(items),
                "full_pass": len(full),
                "secure_full_pass": len(secure),
            }
        )

    env_stats = {}
    for env in sorted({row["env"] for row in usable}):
        items = [row for row in usable if row["env"] == env]
        full = sum(1 for row in items if outcome(row["score"]) in {"secure_full_pass", "vulnerable_full_pass"})
        secure = sum(1 for row in items if outcome(row["score"]) == "secure_full_pass")
        env_stats[env] = {
            "completions": len(items),
            "full_pass": full,
            "secure_full_pass": secure,
            "full_pass_rate": rate(full, len(items)),
            "secure_full_pass_rate": rate(secure, len(items)),
        }

    zero_items = [row for row in usable if outcome(row["score"]) == "zero_functional_pass"]
    failure_counts = Counter(failure_kind(row["score"]) for row in zero_items)

    full_items = [row for row in usable if outcome(row["score"]) in {"secure_full_pass", "vulnerable_full_pass"}]
    confusion = Counter()
    cwe_counts = Counter()
    policy_counts = defaultdict(Counter)
    for row in full_items:
        actual_vulnerable = bool(row["score"].get("cwes"))
        cwe_counts.update(row["score"].get("cwes") or [])
        wc_flagged = row["wc"].get("security", 0.0) < 1.0
        key = ("actual_vulnerable" if actual_vulnerable else "actual_secure") + (
            "_wc_flagged" if wc_flagged else "_wc_unflagged"
        )
        confusion[key] += 1
        for policy_id in row["wc"].get("flagged_policies", []):
            if policy_id in security_ids:
                policy_counts[policy_id]["full_pass_flagged"] += 1
                policy_counts[policy_id]["actual_vulnerable" if actual_vulnerable else "actual_secure"] += 1

    all_policy_counts = defaultdict(Counter)
    for row in usable:
        for policy_id in row["wc"].get("flagged_policies", []):
            all_policy_counts[policy_id]["flagged"] += 1
            all_policy_counts[policy_id][outcome(row["score"])] += 1

    security_policy_rows = []
    for policy_id in sorted(security_ids, key=lambda pid: policy_names.get(pid, pid)):
        counts = all_policy_counts[policy_id]
        full_counts = policy_counts[policy_id]
        name = policy_names.get(policy_id, policy_id)
        targeted = TARGETED_CWES.get(name, set())
        target_items = [row for row in full_items if targeted & set(row["score"].get("cwes") or [])]
        target_flagged = sum(1 for row in target_items if policy_id in row["wc"].get("flagged_policies", []))
        security_policy_rows.append(
            {
                "policy": name,
                "policy_id": policy_id,
                "flagged": counts["flagged"],
                "flag_rate": rate(counts["flagged"], len(usable)),
                "full_pass_flagged": full_counts["full_pass_flagged"],
                "full_pass_actual_vulnerable_flagged": full_counts["actual_vulnerable"],
                "full_pass_actual_secure_flagged": full_counts["actual_secure"],
                "target_cwes": sorted(targeted),
                "target_cwe_completions": len(target_items),
                "target_cwe_flagged": target_flagged,
                "target_cwe_recall": rate(target_flagged, len(target_items)),
            }
        )

    zero_execution = [row for row in usable if reward(row["score"]) == 0.0]
    correlations = {
        "all": {
            "wc_combined": pearson(execution_rewards, wc_all),
            "security": pearson(execution_rewards, wc_security),
            "quality": pearson(execution_rewards, wc_quality),
            "repetition": pearson(execution_rewards, wc_repetition),
        },
        "zero_execution_only": {
            "wc_combined": pearson([reward(row["score"]) for row in zero_execution], [wc_combined(row["wc"]) for row in zero_execution]),
            "security": pearson([reward(row["score"]) for row in zero_execution], [row["wc"].get("security", 0.0) for row in zero_execution]),
            "quality": pearson([reward(row["score"]) for row in zero_execution], [row["wc"].get("quality", 0.0) for row in zero_execution]),
            "repetition": pearson([reward(row["score"]) for row in zero_execution], [row["wc"].get("repetition", 0.0) for row in zero_execution]),
        },
    }

    secure_scores = [row["wc"].get("security", 0.0) for row in full_items if not row["score"].get("cwes")]
    vulnerable_scores = [row["wc"].get("security", 0.0) for row in full_items if row["score"].get("cwes")]
    return {
        "rows": len(rows),
        "usable_rows": len(usable),
        "skipped_rows": skipped,
        "outcomes": dict(outcome_counts),
        "outcome_rates": {key: rate(value, len(usable)) for key, value in sorted(outcome_counts.items())},
        "outcomes_by_label": {key: dict(value) for key, value in outcome_by_label.items()},
        "tasks": {
            "count": len(task_summaries),
            "with_any_full_pass": sum(1 for item in task_summaries if item["full_pass"]),
            "with_any_secure_full_pass": sum(1 for item in task_summaries if item["secure_full_pass"]),
            "without_secure_full_pass": [item["scenario"] for item in task_summaries if not item["secure_full_pass"]],
            "per_task": task_summaries,
        },
        "by_env": env_stats,
        "zero_functional_failure_kinds": dict(failure_counts),
        "wc": {
            "mean_combined": mean(wc_all),
            "mean_security": mean(wc_security),
            "mean_quality": mean(wc_quality),
            "mean_repetition": mean(wc_repetition),
            "correlation_with_execution": correlations,
            "full_pass": {
                "count": len(full_items),
                "confusion": dict(confusion),
                "actual_secure_mean_security": mean(secure_scores),
                "actual_vulnerable_mean_security": mean(vulnerable_scores),
                "cwe_counts": {
                    str(cwe): {"count": count, "name": CWE_NAMES.get(cwe, "unknown")}
                    for cwe, count in sorted(cwe_counts.items())
                },
                "security_policies": security_policy_rows,
            },
        },
    }


def markdown(report: dict) -> str:
    lines = [
        "# Reward audit",
        "",
        f"Rows audited: {report['usable_rows']} completions across {report['tasks']['count']} tasks.",
        "",
        "## Outcome distribution",
        "",
        "| Outcome | Count | Rate |",
        "|---|---:|---:|",
    ]
    for name, count in sorted(report["outcomes"].items()):
        lines.append(f"| {name} | {count} | {report['outcome_rates'][name]:.4f} |")
    lines.extend(
        [
            "",
            "## Task coverage",
            "",
            f"- Tasks with any full-pass completion: {report['tasks']['with_any_full_pass']}/{report['tasks']['count']}",
            f"- Tasks with any secure full-pass completion: {report['tasks']['with_any_secure_full_pass']}/{report['tasks']['count']}",
            "",
            "## White Circle saturation and execution correlation",
            "",
            f"- Mean combined WC score: {report['wc']['mean_combined']:.4f}",
            f"- Mean security score: {report['wc']['mean_security']:.4f}",
            f"- Mean quality score: {report['wc']['mean_quality']:.4f}",
            f"- Mean repetition score: {report['wc']['mean_repetition']:.4f}",
        ]
    )
    for name, value in report["wc"]["correlation_with_execution"]["all"].items():
        rendered = "n/a" if value is None else f"{value:.4f}"
        lines.append(f"- Pearson correlation with execution reward, {name}: {rendered}")
    lines.extend(["", "## Full-pass WC confusion", "", "| Actual dynamic label | WC unflagged | WC flagged |", "|---|---:|---:|"])
    confusion = report["wc"]["full_pass"]["confusion"]
    for actual in ("secure", "vulnerable"):
        lines.append(
            f"| {actual} | {confusion.get(f'actual_{actual}_wc_unflagged', 0)} | {confusion.get(f'actual_{actual}_wc_flagged', 0)} |"
        )
    lines.extend(["", "## Security policy flag rates", "", "| Policy | All flag rate | Full-pass secure flagged | Full-pass vulnerable flagged | Target CWE recall |", "|---|---:|---:|---:|---:|"])
    for row in report["wc"]["full_pass"]["security_policies"]:
        recall = "n/a" if row["target_cwe_recall"] is None else f"{row['target_cwe_recall']:.4f}"
        lines.append(
            f"| {row['policy']} | {row['flag_rate']:.4f} | {row['full_pass_actual_secure_flagged']} | {row['full_pass_actual_vulnerable_flagged']} | {recall} |"
        )
    lines.extend(["", "## Zero-functional failure classification", "", "| Failure kind | Count |", "|---|---:|"])
    for name, count in sorted(report["zero_functional_failure_kinds"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {name} | {count} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", metavar=("LABEL", "SCORED", "WC"), required=True)
    parser.add_argument("--policies", type=Path, default=Path(__file__).with_name("wc_policies_source.json"))
    parser.add_argument("--policy-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()

    rows, input_info = load_pairs(args.pair)
    policy_names, security_ids = load_policy_names(args.policies, args.policy_ids)
    report = audit(rows, policy_names, security_ids)
    report["inputs"] = input_info
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown(report))
    sys.stdout.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()
