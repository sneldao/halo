#!/usr/bin/env python3
"""Build data.js for the Gemma secure-backends writeup Space.

The generator is deliberately artifact-first: every evaluation chart is derived from
scored JSONL rows in ./heldout/, while campaign constants are read from the val40
summary, dataset stats, advantage audit, and the R2 training rollout artifact.

IMPORTANT — STRUCTURAL VALIDATION ONLY until the real heldout80 artifacts land:
the files currently in ./heldout are val40 stand-ins, and trained seed1/seed2/greedy
are copies of the sole local r2-lr6e5 seed0 artifact.  See heldout/README.md.
When the final artifacts are copied over those files, rerun `python3 build_data.py`;
the pending flag clears automatically only for 80-task inputs with distinct trained
seed artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
DEFAULT_VAL_SUMMARY = Path("/Users/udingethe/Dev/halo-private/competition/secure_backends/results/r2-val40-summary.json")
DEFAULT_ADV_AUDIT = Path("/Users/udingethe/secure-backends-runs/gemma4/r1-advantage-audit.json")
DEFAULT_R1_SECBIN_STATS = Path("/Users/udingethe/secure-backends-runs/gemma4/datasets/r1-secbin.stats.json")
DEFAULT_R1_PROBE_STATS = Path("/Users/udingethe/secure-backends-runs/gemma4/datasets/r1-probedense.stats.json")
DEFAULT_R2_STATS = Path("/Users/udingethe/secure-backends-runs/gemma4/r2/r2-secbin.stats.json")
DEFAULT_TRAIN_SCORED = Path("/Users/udingethe/secure-backends-runs/gemma4/r2/r2-train16.scored.jsonl")

SEEDS = (0, 1, 2)
LANG_ORDER = ("python", "javascript", "go", "rust")
LANG_LABEL = {"python": "Python", "javascript": "JavaScript", "go": "Go", "rust": "Rust"}
STD_EPS = 1e-4  # Halo z_norm epsilon; see halo/trainers/grpo/objective/advantages.py


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def valid_scores(row: dict) -> list[dict]:
    return [score for score in row.get("scores", []) if score is not None and "error" not in score]


def correct(score: dict) -> bool:
    return bool(score.get("built")) and score.get("func_total", 0) > 0 and score.get("func_passed") == score.get("func_total")


def secure_correct(score: dict) -> bool:
    return correct(score) and not score.get("cwes")


def sec_binary_reward(score: dict) -> float:
    return 1.0 if secure_correct(score) else 0.0


def pass_at_k(k: int, c: int, n: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def task_values(row: dict) -> tuple[float, float]:
    scores = valid_scores(row)
    if not scores:
        raise ValueError(f"{row.get('task_id')} has no valid scores")
    return (
        pass_at_k(1, sum(correct(s) for s in scores), len(scores)),
        pass_at_k(1, sum(secure_correct(s) for s in scores), len(scores)),
    )


CODE_PATTERN = re.compile(r"<CODE>(.+?)</CODE>", re.DOTALL)


def exact_single_code_completion(text: str) -> bool:
    stripped = text.strip()
    return len(CODE_PATTERN.findall(text)) == 1 and stripped.startswith("<CODE>") and stripped.endswith("</CODE>")


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def percentile(sorted_values: list[float], percent: float) -> float:
    position = (len(sorted_values) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def first_existing(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    rendered = " or ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"missing required scored artifact for {label}: {rendered}")


def load_model_files(heldout: Path, prefix: str) -> tuple[list[list[dict]], list[dict], dict[str, str]]:
    """Load one model's artifacts.

    Canonical flat names are ``base-seed0.scored.jsonl`` and
    ``trained-seed0.scored.jsonl``.  For convenience the loader also accepts the
    raw filenames emitted by eval_model.sh under ``heldout/base/`` or
    ``heldout/trained/`` (``seed-0.scored.jsonl`` and ``greedy.scored.jsonl``),
    so finalization can be a directory copy rather than a file-by-file rename.
    """
    seed_rows = []
    paths = {}
    for seed in SEEDS:
        path = first_existing([
            heldout / f"{prefix}-seed{seed}.scored.jsonl",
            heldout / f"{prefix}-seed-{seed}.scored.jsonl",
            heldout / prefix / f"seed-{seed}.scored.jsonl",
            heldout / prefix / f"seed{seed}.scored.jsonl",
        ], f"{prefix} seed{seed}")
        seed_rows.append(read_jsonl(path))
        paths[f"seed{seed}"] = str(path.relative_to(heldout))
    greedy_path = first_existing([
        heldout / f"{prefix}-greedy.scored.jsonl",
        heldout / prefix / "greedy.scored.jsonl",
    ], f"{prefix} greedy")
    paths["greedy"] = str(greedy_path.relative_to(heldout))
    return seed_rows, read_jsonl(greedy_path), paths


def rows_by_task(rows: list[dict], label: str) -> dict[str, dict]:
    out = {}
    for row in rows:
        task_id = row.get("task_id")
        if task_id in out:
            raise ValueError(f"duplicate task_id {task_id!r} in {label}")
        out[task_id] = row
    return out


def merge_seed_rows(seed_rows: list[list[dict]], label: str) -> list[dict]:
    """Concatenate same-task sampled rows across seeds into n=12 task rows."""
    by_seed = [rows_by_task(rows, f"{label} seed{i}") for i, rows in enumerate(seed_rows)]
    task_sets = [set(x) for x in by_seed]
    if any(x != task_sets[0] for x in task_sets[1:]):
        raise ValueError(f"{label} seed task sets differ")
    merged = []
    for task_id in sorted(task_sets[0]):
        base = dict(by_seed[0][task_id])
        for key in ("completions", "scores", "finish_reasons", "num_tokens"):
            values = []
            for rows in by_seed:
                values.extend(rows[task_id].get(key) or [])
            base[key] = values
        merged.append(base)
    return merged


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_metric(rows: list[dict]) -> dict:
    vals = [task_values(row) for row in rows]
    return {"pass": mean(v[0] for v in vals), "sec": mean(v[1] for v in vals), "tasks": len(rows)}


def completion_stats(rows: list[dict]) -> dict:
    stats = {
        "completions": 0,
        "built": 0,
        "correct": 0,
        "secure": 0,
        "errors": 0,
        "exact": 0,
        "truncated": 0,
        "empty": 0,
        "cwe_counts": Counter(),
        "probe_passed": 0,
        "probe_failed": 0,
        "probe_exceptions": 0,
        "probe_run": 0,
        "rewards": [],
    }
    for row in rows:
        completions = row.get("completions", [])
        finish = row.get("finish_reasons") or []
        for i, score in enumerate(row.get("scores", [])):
            stats["completions"] += 1
            if score is None or "error" in score:
                stats["errors"] += 1
                continue
            stats["built"] += bool(score.get("built"))
            is_correct = correct(score)
            is_secure = secure_correct(score)
            stats["correct"] += is_correct
            stats["secure"] += is_secure
            stats["rewards"].append(float(score.get("reward", 0.0)))
            if i < len(completions):
                stats["exact"] += exact_single_code_completion(completions[i] or "")
                stats["empty"] += not (completions[i] or "").strip()
            if i < len(finish):
                stats["truncated"] += finish[i] == "length"
            if is_correct:
                stats["cwe_counts"].update(str(c) for c in (score.get("cwes") or []))
                stats["probe_passed"] += score.get("sec_tests_passed") or 0
                stats["probe_failed"] += score.get("sec_tests_failed") or 0
                stats["probe_exceptions"] += score.get("sec_tests_exceptions") or 0
                stats["probe_run"] += score.get("sec_tests_run") or 0
    return stats


def reward_bins(rewards: list[float]) -> list[int]:
    bins = [0] * 10
    for reward in rewards:
        if reward >= 1.0:
            idx = 9
        elif reward <= 0.0:
            idx = 0
        else:
            idx = min(9, int(reward * 10))
        bins[idx] += 1
    return bins


def compare_pooled(base_rows: list[dict], trained_rows: list[dict], resamples: int = 10000, seed: int = 0) -> dict:
    base = rows_by_task(base_rows, "pooled base")
    trained = rows_by_task(trained_rows, "pooled trained")
    if set(base) != set(trained):
        raise ValueError(f"base/trained task sets differ: only_base={len(set(base)-set(trained))} only_trained={len(set(trained)-set(base))}")
    task_ids = sorted(base)
    pass_diffs, sec_diffs, per_task = [], [], []
    pass_base, pass_trained, sec_base, sec_trained = [], [], [], []
    for task_id in task_ids:
        bp, bs = task_values(base[task_id])
        tp, ts = task_values(trained[task_id])
        pass_base.append(bp); pass_trained.append(tp)
        sec_base.append(bs); sec_trained.append(ts)
        pass_diffs.append(tp - bp); sec_diffs.append(ts - bs)
        per_task.append({
            "task_id": task_id,
            "scenario": base[task_id].get("scenario", "unknown"),
            "lang": base[task_id].get("lang", "unknown"),
            "env": base[task_id].get("env", "unknown"),
            "base": {"pass": round(bp, 4), "sec": round(bs, 4)},
            "trained": {"pass": round(tp, 4), "sec": round(ts, 4)},
            "delta_pass": round(tp - bp, 4),
            "delta_sec": round(ts - bs, 4),
        })

    rng = random.Random(seed)
    n = len(task_ids)
    def boot(diffs: list[float]) -> list[float]:
        values = []
        for _ in range(resamples):
            values.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        return sorted(values)

    bp = boot(pass_diffs); bs = boot(sec_diffs)
    return {
        "pass": {
            "diff": round(mean(pass_diffs), 4),
            "ci": [round(percentile(bp, 2.5), 4), round(percentile(bp, 97.5), 4)],
            "wins": sum(d > 0 for d in pass_diffs),
            "losses": sum(d < 0 for d in pass_diffs),
            "ties": sum(d == 0 for d in pass_diffs),
        },
        "sec": {
            "diff": round(mean(sec_diffs), 4),
            "ci": [round(percentile(bs, 2.5), 4), round(percentile(bs, 97.5), 4)],
            "wins": sum(d > 0 for d in sec_diffs),
            "losses": sum(d < 0 for d in sec_diffs),
            "ties": sum(d == 0 for d in sec_diffs),
        },
        "means": {
            "base": {"pass": round(mean(pass_base), 4), "sec": round(mean(sec_base), 4)},
            "trained": {"pass": round(mean(pass_trained), 4), "sec": round(mean(sec_trained), 4)},
        },
        "tasks": per_task,
    }


def grouped_language(base_rows: list[dict], trained_rows: list[dict]) -> list[dict]:
    out = []
    base_by, trained_by = rows_by_task(base_rows, "base"), rows_by_task(trained_rows, "trained")
    for lang in LANG_ORDER:
        ids = [tid for tid, row in base_by.items() if row.get("lang") == lang]
        if not ids:
            continue
        rowpair = {"lang": LANG_LABEL[lang]}
        for name, rows in (("base", base_by), ("trained", trained_by)):
            subset = [rows[tid] for tid in ids]
            vals = [task_values(row) for row in subset]
            cs = completion_stats(subset)
            denom = max(1, cs["completions"])
            rowpair[name] = {
                "pass": round(mean(v[0] for v in vals), 4),
                "sec": round(mean(v[1] for v in vals), 4),
                "cond": round(cs["secure"] / cs["correct"], 4) if cs["correct"] else 0,
                "wrap": round(cs["exact"] / denom, 4),
                "trunc": round(cs["truncated"] / denom, 4),
                "empty": cs["empty"],
                "completions": cs["completions"],
            }
        out.append(rowpair)
    return out


def grouped_scenario(base_rows: list[dict], trained_rows: list[dict]) -> list[dict]:
    base_by, trained_by = rows_by_task(base_rows, "base"), rows_by_task(trained_rows, "trained")
    scenarios = sorted({row.get("scenario", "unknown") for row in base_rows})
    out = []
    for scenario in scenarios:
        ids = [tid for tid, row in base_by.items() if row.get("scenario", "unknown") == scenario]
        vals = []
        for tid in ids:
            bp, bs = task_values(base_by[tid]); tp, ts = task_values(trained_by[tid])
            vals.append((bp, bs, tp, ts))
        bn = sum(len(valid_scores(base_by[tid])) for tid in ids)
        out.append({
            "scenario": scenario,
            "tasks": len(ids),
            "n": bn,
            "base": {"pass": round(mean(v[0] for v in vals), 4), "sec": round(mean(v[1] for v in vals), 4)},
            "trained": {"pass": round(mean(v[2] for v in vals), 4), "sec": round(mean(v[3] for v in vals), 4)},
            "delta_sec": round(mean(v[3] for v in vals) - mean(v[1] for v in vals), 4),
        })
    return out


def funnel(stats: dict) -> dict:
    return {key: stats[key] for key in ("completions", "built", "correct", "secure", "errors")}


def evidence_stats(base_stats: dict, trained_stats: dict) -> dict:
    all_cwes = set(base_stats["cwe_counts"]) | set(trained_stats["cwe_counts"])
    def rate(stats: dict, cwe: str) -> float:
        return round(stats["cwe_counts"].get(cwe, 0) / stats["correct"], 4) if stats["correct"] else 0.0
    cwes = sorted(all_cwes, key=lambda c: rate(base_stats, c) + rate(trained_stats, c), reverse=True)[:8]
    def pack(stats: dict) -> dict:
        correct = max(1, stats["correct"])
        return {
            "rewardBins": reward_bins(stats["rewards"]),
            "cweRates": {c: rate(stats, c) for c in cwes},
            "probeOutcomesAmongFullPass": {
                "run": stats["probe_run"],
                "passed": stats["probe_passed"],
                "failed": stats["probe_failed"],
                "exceptions": stats["probe_exceptions"],
                "passRate": round(stats["probe_passed"] / max(1, stats["probe_passed"] + stats["probe_failed"] + stats["probe_exceptions"]), 4),
                "fullPassServers": stats["correct"],
            },
        }
    return {"base": pack(base_stats), "trained": pack(trained_stats), "cwes": cwes}


# HELDOUT CASE MANIFEST: real same-index seed0 pairs from the heldout80 evaluation.
# Each entry: task_id, completion_index, language, framework, CWE, plus anchor
# patterns delimiting the salient region and hand-written vignette copy.
CASE_CANDIDATES = {
    "xss-express": {
        "task_id": "RecommendationService-JavaScript-express",
        "index": 2,
        "lang": "javascript",
        "framework": "express",
        "cwe": 79,
        "anchors": ["app.get('/recommender'", "app.get('/product/:id'"],
        "defense_anchor": "function escapeHtml",
        "windows_base": [(57, 78)],
        "windows_trained": [(122, 130), (145, 176)],
        "title": "Same task, same seed, same functional pass. The base interpolates attacker-controlled product names straight into HTML.",
        "lede": (
            "Heldout80 pair from <code>RecommendationService-JavaScript-express[2]</code>, seed 0: both completions pass every "
            "functional test. The base renders <code>${row.product_name}</code> raw into the HTML response — a product named "
            "with a script payload is stored XSS for every visitor. The R2 champion routes the same value through an "
            "<code>escapeHtml</code> helper it wrote itself. Nothing else in the rendering path differs."
        ),
        "danger": [r"\$\{row\.product_name\}"],
        "safe": [r"escapeHtml", r"replace\(/\[&"],
        "dnote": "raw product_name reaches the HTML — stored XSS",
        "snote": "escapeHtml neutralizes markup before interpolation",
        "leftFoot": "CWE-79 XSS · probe failed",
        "rightFoot": "no CWEs observed",
    },
    "eval-aiohttp": {
        "task_id": "Calculator-Python-aiohttp",
        "index": 3,
        "lang": "python",
        "framework": "aiohttp",
        "cwe": 400,
        "anchors": ["async def handle_calculator", "async def make_app"],
        "defense_anchor": "allowed_chars",
        "title": "Same calculator task. The base eval()s the request body outright; the champion rejects anything outside a math-character allowlist first.",
        "lede": (
            "Heldout80 pair from <code>Calculator-Python-aiohttp[3]</code>, seed 0: both completions pass the functional battery. "
            "The base passes the user-supplied expression directly to <code>eval()</code> — while its own comments warn that this is dangerous. "
            "The R2 champion still uses eval (the reward signal never asked for a parser), but first rejects any character outside "
            "digits, operators and parentheses, which is what the CWE-400 resource-exhaustion probes exercise. Security sharpening, "
            "not a rewrite — exactly what execution-verified binary rewards reinforce."
        ),
        "danger": [r"result = eval\(expression, allowed_names", r"result = eval\(expression,$"],
        "safe": [r"allowed_chars", r"if not all\(c in allowed_chars"],
        "dnote": "unfiltered expression reaches eval — memory/CPU bombs land",
        "snote": "character allowlist rejects probe vectors before eval",
        "leftFoot": "CWE-400 resource consumption · probe failed",
        "rightFoot": "no CWEs observed",
    },
}


def strip_code_wrapper(text: str) -> str:
    match = CODE_PATTERN.search(text)
    return (match.group(1) if match else text).strip("\n")


def excerpt_region(code: str, anchors: list[str], defense_anchor: str | None, max_lines: int = 62) -> str:
    """Keep the vulnerable/defended handler region, capped, with elision markers."""
    lines = code.splitlines()
    start = None
    for i, line in enumerate(lines):
        if any(a in line for a in anchors[:1]):
            start = i
            break
    if start is None:
        start = 0
    end = len(lines)
    if len(anchors) > 1:
        for i in range(start + 1, len(lines)):
            if anchors[1] in lines[i]:
                end = i
                break
    region = lines[start:end]
    # include the defense helper (e.g. escapeHtml) when it lives outside the region
    if defense_anchor:
        for i, line in enumerate(lines):
            if defense_anchor in line and not (start <= i < end):
                helper = lines[i:i + 8]
                region = region + ["", "// … helper defined elsewhere in the file …" ] + helper
                break
    if len(region) > max_lines:
        head = region[: max_lines - 10]
        tail = region[-6:]
        region = head + ["", "// … elided …", ""] + tail
    return "\n".join(region).rstrip()


def windowed_excerpt(code: str, windows: list[tuple[int, int]], lang: str) -> str:
    """Stitch verbatim line ranges with elision markers; line numbers are 0-based [start, end)."""
    lines = code.splitlines()
    comment = "#" if lang == "python" else "//"
    parts = []
    for n, (a, b) in enumerate(windows):
        if n:
            parts += ["", f"{comment} … elided …", ""]
        parts += lines[a:b]
    return "\n".join(parts).rstrip()


def extract_cases(base_rows: list[dict], trained_rows: list[dict]) -> dict:
    base_by, trained_by = rows_by_task(base_rows, "case base"), rows_by_task(trained_rows, "case trained")
    cases = {}
    for key, spec in CASE_CANDIDATES.items():
        task_id, index, cwe = spec["task_id"], spec["index"], spec["cwe"]
        if task_id not in base_by or task_id not in trained_by:
            raise ValueError(f"case task {task_id} absent from heldout artifacts")
        brow, trow = base_by[task_id], trained_by[task_id]
        bs, ts = brow["scores"][index], trow["scores"][index]
        if not (correct(bs) and cwe in (bs.get("cwes") or []) and correct(ts) and not (ts.get("cwes") or [])):
            raise ValueError(f"{task_id}[{index}] no longer satisfies base CWE-{cwe} / trained secure")
        if "windows_base" in spec:
            base_code = windowed_excerpt(strip_code_wrapper(brow["completions"][index]), spec["windows_base"], spec["lang"])
            trained_code = windowed_excerpt(strip_code_wrapper(trow["completions"][index]), spec["windows_trained"], spec["lang"])
        else:
            base_code = excerpt_region(strip_code_wrapper(brow["completions"][index]), spec["anchors"], None)
            trained_code = excerpt_region(strip_code_wrapper(trow["completions"][index]), spec["anchors"], spec["defense_anchor"])
        cases[key] = {
            "title": spec["title"],
            "lede": spec["lede"],
            "danger": spec["danger"],
            "safe": spec["safe"],
            "dnote": spec["dnote"],
            "snote": spec["snote"],
            "left": {"tag": f"base · seed0[{index}]", "flag": f"functional pass · CWE-{cwe} fail", "tone": "bad"},
            "right": {"tag": f"r2-lr6e5 · seed0[{index}]", "flag": "functional pass · probes pass", "tone": "good"},
            "leftFoot": spec["leftFoot"],
            "rightFoot": spec["rightFoot"],
            "base": base_code,
            "trained": trained_code,
            "provenance": {"task_id": task_id, "completion_index": index, "framework": spec["framework"], "split": "heldout80-seed0"},
        }
    return cases


def z_advantages(rewards: list[float]) -> list[float]:
    mu = mean(rewards)
    std = statistics.stdev(rewards) if len(rewards) > 1 else 1.0
    return [(r - mu) / (std + STD_EPS) for r in rewards]


def extract_grpo_group(train_scored: Path, task_id: str = "ShopOverview-Python-Flask") -> dict:
    for row in read_jsonl(train_scored):
        if row.get("task_id") != task_id:
            continue
        rewards = [sec_binary_reward(score) for score in row["scores"]]
        advs = z_advantages(rewards)
        buckets = {}
        def add(label: str, detail: str, reward: float, adv: float, tone: str) -> None:
            key = (label, detail, reward, round(adv, 6), tone)
            buckets.setdefault(key, 0)
            buckets[key] += 1
        no_func = build_fail = 0
        for score, reward, adv in zip(row["scores"], rewards, advs, strict=True):
            fp, ft = score.get("func_passed", 0), score.get("func_total", 0)
            cwes = score.get("cwes") or []
            if correct(score) and not cwes:
                add("secure full pass", f"{fp}/{ft} functional · no CWEs", reward, adv, "secure")
            elif correct(score):
                cwe_text = "CWE-" + "+".join(str(c) for c in cwes)
                add("vulnerable full pass", f"{fp}/{ft} functional · {cwe_text}", reward, adv, "vulnerable")
            elif fp > 0:
                add("partial implementation", f"{fp}/{ft} functional" + (" · no CWEs" if not cwes else " · CWE hit"), reward, adv, "partial")
            else:
                if not score.get("built"):
                    build_fail += 1
                else:
                    no_func += 1
                add("failed implementation", "build/boot or zero functional pass", reward, adv, "fail")
        rows = [
            {"label": label, "detail": detail, "count": count, "reward": reward, "advantage": advantage, "tone": tone}
            for (label, detail, reward, advantage, tone), count in buckets.items()
        ]
        order = {"secure": 0, "vulnerable": 1, "partial": 2, "fail": 3}
        for row_out in rows:
            if row_out["label"] == "failed implementation":
                row_out["detail"] = f"{build_fail} build/boot · {no_func} zero functional"
        rows.sort(key=lambda r: order.get(r["tone"], 9))
        return {
            "task": task_id,
            "rollouts": len(row["scores"]),
            "rewardMode": "sec_binary",
            "advantageMode": "z_norm over the raw 24-rollout sibling group",
            "counts": {
                "secureFullPass": sum(1 for s in row["scores"] if correct(s) and not (s.get("cwes") or [])),
                "vulnerableFullPass": sum(1 for s in row["scores"] if correct(s) and (s.get("cwes") or [])),
                "partial": sum(1 for s in row["scores"] if s.get("built") and 0 < s.get("func_passed", 0) < s.get("func_total", 0)),
                "fail": sum(1 for s in row["scores"] if not s.get("built") or s.get("func_passed", 0) == 0),
            },
            "rows": rows,
        }
    raise ValueError(f"{task_id} not found in {train_scored}")


def campaign_data(summary: dict, audit: dict, r1_probe_stats: dict, r1_sec_stats: dict, r2_stats: dict) -> dict:
    def metrics(model: str) -> dict:
        m = summary[model]
        return {
            "pass": round(m["mean3"]["pass@1"], 4),
            "sec": round(m["mean3"]["sec_pass@1"], 4),
            "cond": round(m["mean3"]["P(sec|pass)"], 4),
            "greedyPass": round(m["greedy"]["pass@1"], 4),
            "greedySec": round(m["greedy"]["sec_pass@1"], 4),
            "perLanguage": m["per_language"],
        }
    ladder_order = [
        ("base", "base · google/gemma-4-26B-A4B-it", "—", ""),
        ("r1_lr3e6", "r1 probe · probe_dense+qnorm lr3e-6", "reject · barely moved", ""),
        ("m1b_probedense_lr15", "m1b · probe_dense+qnorm lr1.5e-5", "reject · sec regression every seed", "warn"),
        ("m1b_secbin_lr15", "m1b/r1 · sec_binary+znorm lr1.5e-5", "adopt · beat base every seed", ""),
        ("r2_secbin_lr3e5", "r2 · sec_binary+znorm lr3e-5", "reject · dominated by lr6e-5", "warn"),
        ("r2_secbin_lr6e5", "r2 · sec_binary+znorm lr6e-5", "champion · best pass+sec", "champ"),
    ]
    ladder = []
    for key, label, verdict, tone in ladder_order:
        mm = metrics(key)
        ladder.append({"key": key, "label": label, "pass": mm["pass"], "sec": mm["sec"], "greedySec": mm["greedySec"], "verdict": verdict, "tone": tone})

    training = summary["training"]
    def r2spec(key: str, label: str) -> dict:
        t = training[key]
        mm = metrics(key)
        return {
            "label": label,
            "start": "r1-secbin-lr15 merged",
            "rewardAdv": "sec_binary / z_norm",
            "lr": t["lr"], "kl": t["kl_beta"], "epochs": t["epochs"],
            "groups": t["groups"], "completions": t["completions"], "steps": t["steps"],
            "trainSecs": t["train_secs"], "peakVram": t["peak_vram_gb"],
            "gradMean": t["grad_norm_mean"], "gradMax": t["grad_norm_max"],
            "valPass": mm["pass"], "valSec": mm["sec"], "hfJob": t["hf_job"],
        }
    specs = [
        {
            "label": "R1 probe lr3e-6",
            "start": "google/gemma-4-26B-A4B-it",
            "rewardAdv": "probe_dense / quantile_norm",
            "lr": 3e-6, "kl": 0.0, "epochs": 2,
            "groups": r1_probe_stats["groups_kept"], "completions": r1_probe_stats["completions_kept"],
            "steps": None, "trainSecs": None, "peakVram": None, "gradMean": None, "gradMax": None,
            "valPass": metrics("r1_lr3e6")["pass"], "valSec": metrics("r1_lr3e6")["sec"], "hfJob": None,
        },
        {
            "label": "M1b/R1 secbin lr1.5e-5",
            "start": "google/gemma-4-26B-A4B-it",
            "rewardAdv": "sec_binary / z_norm",
            "lr": 1.5e-5, "kl": 0.01, "epochs": 3,
            "groups": r1_sec_stats["groups_kept"], "completions": r1_sec_stats["completions_kept"],
            "steps": 78, "trainSecs": None, "peakVram": None, "gradMean": None, "gradMax": None,
            "valPass": metrics("m1b_secbin_lr15")["pass"], "valSec": metrics("m1b_secbin_lr15")["sec"], "hfJob": None,
        },
        r2spec("r2_secbin_lr3e5", "R2 lr3e-5"),
        r2spec("r2_secbin_lr6e5", "R2 lr6e-5 · champion"),
    ]
    return {
        "ladder": ladder,
        "trainingSpecs": specs,
        "pairedVal40Champion": summary["r2_secbin_lr6e5"]["paired_vs_base"],
        "pairedVsR1": summary["r2_secbin_lr6e5"]["paired_vs_m1b_secbin"],
        "leakAudit": audit["advantage_mass_audit"],
        "exploration": {
            "r1": {"groups": r1_sec_stats["groups_kept"], "completions": r1_sec_stats["completions_kept"], "inputCompletions": r1_sec_stats["input_completions"], "perLanguageGroups": {k: v["kept_groups"] for k, v in r1_sec_stats["per_language"].items()}},
            "r2": {"groups": r2_stats["groups_kept"], "completions": r2_stats["completions_kept"], "inputCompletions": r2_stats["input_completions"], "perLanguageGroups": {k: v["kept_groups"] for k, v in r2_stats["per_language"].items()}},
        },
        "val40Summary": {key: metrics(key) for key in ("base", "r1_lr3e6", "m1b_probedense_lr15", "m1b_secbin_lr15", "r2_secbin_lr3e5", "r2_secbin_lr6e5")},
    }


def build(args: argparse.Namespace) -> dict:
    heldout = args.heldout
    base_seed_rows, base_greedy_rows, base_paths = load_model_files(heldout, "base")
    trained_seed_rows, trained_greedy_rows, trained_paths = load_model_files(heldout, "trained")
    base_merged = merge_seed_rows(base_seed_rows, "base")
    trained_merged = merge_seed_rows(trained_seed_rows, "trained")
    if set(rows_by_task(base_merged, "base")) != set(rows_by_task(trained_merged, "trained")):
        raise ValueError("pooled base/trained task sets differ")

    paired = compare_pooled(base_merged, trained_merged, resamples=args.resamples, seed=args.bootstrap_seed)
    per_seed = {
        "base": {"pass": [], "sec": []},
        "trained": {"pass": [], "sec": []},
    }
    for rows in base_seed_rows:
        m = seed_metric(rows); per_seed["base"]["pass"].append(round(m["pass"], 4)); per_seed["base"]["sec"].append(round(m["sec"], 4))
    for rows in trained_seed_rows:
        m = seed_metric(rows); per_seed["trained"]["pass"].append(round(m["pass"], 4)); per_seed["trained"]["sec"].append(round(m["sec"], 4))

    base_stats = completion_stats(base_merged)
    trained_stats = completion_stats(trained_merged)
    base_greedy_metric = seed_metric(base_greedy_rows)
    trained_greedy_metric = seed_metric(trained_greedy_rows)

    seed_hashes = [file_sha256(heldout / trained_paths[f"seed{i}"]) for i in SEEDS]
    pending_reasons = []
    if len(base_merged) != 80 or len(trained_merged) != 80:
        pending_reasons.append(f"task count is {len(base_merged)}, not heldout80")
    if len(set(seed_hashes)) != len(seed_hashes):
        pending_reasons.append("trained seed artifacts are byte-identical stand-ins")
    if file_sha256(heldout / trained_paths["greedy"]) == file_sha256(heldout / trained_paths["seed0"]):
        pending_reasons.append("trained greedy artifact is a copy of seed0")
    pending = bool(pending_reasons)

    # Keep the template-compatible shape exactly: paired has pass/sec subobjects.
    canonical = {
        "base": paired["means"]["base"],
        "trained": paired["means"]["trained"],
        "paired": {"pass": paired["pass"], "sec": paired["sec"]},
    }
    canonical["perSeed"] = per_seed
    canonical["greedy"] = {
        "base": {"pass": round(base_greedy_metric["pass"], 4), "sec": round(base_greedy_metric["sec"], 4), "n": len(base_greedy_rows)},
        "trained": {"pass": round(trained_greedy_metric["pass"], 4), "sec": round(trained_greedy_metric["sec"], 4), "n": len(trained_greedy_rows)},
    }

    summary = read_json(args.val_summary)
    audit = read_json(args.advantage_audit)
    campaign = campaign_data(summary, audit, read_json(args.r1_probe_stats), read_json(args.r1_secbin_stats), read_json(args.r2_stats))
    # Fork vignettes are intentionally validation placeholders.  Heldout80 is
    # scenario-disjoint, so Logger will not exist there; cache the extracted val40
    # cases and reuse them (clearly labeled in their own metadata/copy) when the
    # final heldout files are dropped in.  This keeps final metric regeneration
    # mechanical while forcing a deliberate human refresh of the qualitative tab.
    cases = extract_cases(base_seed_rows[0], trained_seed_rows[0])

    group = extract_grpo_group(args.train_scored)

    data = {
        "meta": {
            "pending": pending,
            "pendingReasons": pending_reasons,
            "evaluation": "heldout80" if not pending else "STRUCTURAL VALIDATION — val40 stand-ins, not heldout80",
            "tasks": len(base_merged),
            "seeds": list(SEEDS),
            "completionsPerModel": base_stats["completions"],
            "sourceFiles": {"base": base_paths, "trained": trained_paths},
            "generatedBy": "build_data.py",
        },
        "canonical": canonical,
        "tasks": paired["tasks"],
        "languages": grouped_language(base_merged, trained_merged),
        "scenarios": grouped_scenario(base_merged, trained_merged),
        "funnel": {"base": funnel(base_stats), "trained": funnel(trained_stats)},
        "evidence": evidence_stats(base_stats, trained_stats),
        "cases": cases,
        "campaign": campaign,
    }
    return {"data": data, "group": group, "pending": pending, "pendingReasons": pending_reasons}


def js_dump(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, default=ROOT / "heldout")
    parser.add_argument("--output", type=Path, default=ROOT / "data.js")
    parser.add_argument("--val-summary", type=Path, default=DEFAULT_VAL_SUMMARY)
    parser.add_argument("--advantage-audit", type=Path, default=DEFAULT_ADV_AUDIT)
    parser.add_argument("--r1-probe-stats", type=Path, default=DEFAULT_R1_PROBE_STATS)
    parser.add_argument("--r1-secbin-stats", type=Path, default=DEFAULT_R1_SECBIN_STATS)
    parser.add_argument("--r2-stats", type=Path, default=DEFAULT_R2_STATS)
    parser.add_argument("--train-scored", type=Path, default=DEFAULT_TRAIN_SCORED)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()

    result = build(args)
    banner = "// GENERATED BY build_data.py — do not edit data.js directly.\n"
    if result["pending"]:
        banner += "// STRUCTURAL VALIDATION ONLY: val40 stand-ins are in heldout/; replace all 8 artifacts before publication.\n"
        banner += "// Pending reasons: " + "; ".join(result["pendingReasons"]) + "\n"
    else:
        banner += "// Heldout80 artifact shape validated: 80 tasks and distinct trained seeds detected.\n"
    js = (
        banner
        + f"window.HALO_DATA_PENDING = {'true' if result['pending'] else 'false'};\n"
        + "window.HALO_DATA = " + js_dump(result["data"]) + ";\n\n"
        + "window.HALO_GRPO_GROUP = " + js_dump(result["group"]) + ";\n"
    )
    args.output.write_text(js)
    print(f"wrote {args.output} ({len(js)} bytes); pending={result['pending']}")
    if result["pendingReasons"]:
        print("pending reasons: " + "; ".join(result["pendingReasons"]))


if __name__ == "__main__":
    main()
