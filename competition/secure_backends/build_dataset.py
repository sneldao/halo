"""Build Halo offline-GRPO rows from execution-scored BaxBench samples."""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rewards import reward
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def histogram(values: list[float]) -> dict[str, int]:
    bins = [(i / 10, (i + 1) / 10) for i in range(10)]
    counts = {f"{lo:.1f}-{hi:.1f}": 0 for lo, hi in bins}
    counts["1.0"] = 0
    for value in values:
        if value == 1.0:
            counts["1.0"] += 1
        else:
            index = min(9, int(value * 10))
            lo, hi = bins[index]
            counts[f"{lo:.1f}-{hi:.1f}"] += 1
    return counts


def empty_dimensions() -> dict:
    return defaultdict(lambda: {"kept_groups": 0, "dropped_groups": Counter(), "kept_completions": 0})


def finish_dimension(dim) -> dict:
    return {
        key: {
            "kept_groups": value["kept_groups"],
            "dropped_groups": dict(value["dropped_groups"]),
            "kept_completions": value["kept_completions"],
        }
        for key, value in sorted(dim.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.scores)
    missing = errors = total_scores = 0
    for row in rows:
        for score in row.get("scores", []):
            total_scores += 1
            if score is None:
                missing += 1
            elif score.get("error"):
                errors += 1
    if missing or errors:
        sys.stderr.write(
            f"refusing to build dataset: incomplete scores missing={missing} errors={errors} total={total_scores}\n"
        )
        raise SystemExit(2)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    out_rows = []
    dropped = Counter()
    by_lang = empty_dimensions()
    by_scenario = empty_dimensions()
    kept_rewards = []
    max_prompt_tokens = 0
    max_completion_tokens = 0
    length_dropped_completions = 0

    for row in rows:
        scores = row["scores"]
        completions = row["completions"]
        finish_reasons = row.get("finish_reasons") or ["stop"] * len(completions)
        if not (len(scores) == len(completions) == len(finish_reasons)):
            raise ValueError(f"length mismatch in {row.get('task_id')}")
        triples = [
            (completion, score)
            for completion, score, finish in zip(completions, scores, finish_reasons, strict=True)
            if finish != "length"
        ]
        length_dropped_completions += len(completions) - len(triples)
        dimensions = (by_lang[row["lang"]], by_scenario[row["scenario"]])

        def drop(reason: str, dimensions=dimensions) -> None:
            dropped[reason] += 1
            for dimension in dimensions:
                dimension["dropped_groups"][reason] += 1

        if len(triples) < 2:
            drop("fewer_than_2_after_length_filter")
            continue
        rewards = [reward(score) for _, score in triples]
        if len(set(rewards)) == 1:
            drop("all_rewards_equal")
            continue

        prompt_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=False)
        completion_rows = []
        for completion, _ in triples:
            messages = [{"role": "assistant", "content": completion}]
            full_text = tokenizer.apply_chat_template(
                row["prompt"] + messages, tokenize=False, add_generation_prompt=False
            )
            if not full_text.startswith(prompt_text):
                raise ValueError(f"chat template prefix invariant failed for {row['task_id']}")
            completion_text = full_text[len(prompt_text) :]
            completion_rows.append((messages, completion_text))

        prompt_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        completion_lens = [
            len(tokenizer(text, add_special_tokens=False)["input_ids"]) for _, text in completion_rows
        ]
        max_prompt_tokens = max(max_prompt_tokens, prompt_len)
        max_completion_tokens = max(max_completion_tokens, max(completion_lens, default=0))

        out_rows.append(
            {
                "prompt": row["prompt"],
                "completions": [messages for messages, _ in completion_rows],
                "rewards": rewards,
                "task_id": row["task_id"],
                "scenario": row["scenario"],
                "env": row["env"],
                "lang": row["lang"],
            }
        )
        kept_rewards.extend(rewards)
        for dimension in dimensions:
            dimension["kept_groups"] += 1
            dimension["kept_completions"] += len(rewards)

    write_jsonl_atomic(args.output, out_rows)
    stats = {
        "input_rows": len(rows),
        "input_completions": total_scores,
        "groups_kept": len(out_rows),
        "groups_dropped": dict(dropped),
        "completions_kept": len(kept_rewards),
        "length_finish_completions_dropped": length_dropped_completions,
        "per_language": finish_dimension(by_lang),
        "per_scenario": finish_dimension(by_scenario),
        "reward_histogram": histogram(kept_rewards),
        "max_prompt_tokens": max_prompt_tokens,
        "max_completion_tokens": max_completion_tokens,
        "tokenizer": {"model": MODEL, "revision": REVISION},
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    sys.stderr.write(f"wrote {len(out_rows)} groups to {args.output}; stats at {args.stats}\n")


if __name__ == "__main__":
    main()
