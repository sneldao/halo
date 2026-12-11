"""Build Halo offline-GRPO rows from execution-scored BaxBench samples."""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from metrics import exact_single_code_completion
from rewards import aligned_dense_reward, aligned_reward, combined_reward, compile_shaped_reward, multiplicative_wc_reward, probe_dense_shaped_reward, reward, sec_binary_reward, shaped_reward, shaped_wc_reward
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


def merge_score_files(paths: list[Path]) -> tuple[list[dict], int]:
    grouped = {}
    order = []
    raw_rows = 0
    for path in paths:
        for row_index, row in enumerate(read_jsonl(path)):
            raw_rows += 1
            task_id = row.get("task_id")
            if not task_id:
                raise ValueError(f"row {row_index} in {path} has no task_id")
            if task_id not in grouped:
                grouped[task_id] = {"reference": row, "parts": []}
                order.append(task_id)
            entry = grouped[task_id]
            reference = entry["reference"]
            if row.get("prompt") != reference.get("prompt"):
                raise ValueError(f"prompt mismatch for {task_id} in {path} row {row_index}")
            for key in ("scenario", "env", "lang"):
                if row.get(key) != reference.get(key):
                    raise ValueError(f"{key} mismatch for {task_id} in {path} row {row_index}")
            entry["parts"].append((path, row_index, row))

    merged = []
    for task_id in order:
        parts = grouped[task_id]["parts"]
        first = parts[0][2]
        row = dict(first)
        completions = []
        scores = []
        finish_reasons = []
        sources = []
        for path, row_index, part in parts:
            part_completions = part.get("completions", [])
            part_scores = part.get("scores", [])
            part_finish = part.get("finish_reasons")
            if part_finish is None:
                part_finish = ["stop"] * len(part_completions)
            part_thinkings = part.get("thinkings")
            if part_thinkings is not None and len(part_thinkings) != len(part_completions):
                raise ValueError(f"thinkings length mismatch in {task_id} in {path} row {row_index}")
            if not (len(part_completions) == len(part_scores) == len(part_finish)):
                raise ValueError(f"length mismatch in {task_id} in {path} row {row_index}")
            for completion_index, (completion, score, finish) in enumerate(
                zip(part_completions, part_scores, part_finish, strict=True)
            ):
                completions.append(completion)
                scores.append(score)
                finish_reasons.append(finish)
                sources.append(
                    {
                        "file": str(path),
                        "row": row_index,
                        "completion_index": completion_index,
                        **(
                            {"thinking": part_thinkings[completion_index]}
                            if part_thinkings is not None
                            else {}
                        ),
                    }
                )
        row["completions"] = completions
        row["scores"] = scores
        row["finish_reasons"] = finish_reasons
        row["_sources"] = sources
        merged.append(row)
    return merged, raw_rows


def tie_break_rewards_by_length(rewards: list[float], lengths: list[int]) -> list[float]:
    """Break exact reward ties toward shorter completions without reordering tiers.

    Halo's quantile-normalized advantage uses within-group ranks, so exact ties
    receive no ordering signal. The adjustment is bounded to one percent of the
    smallest nonzero gap between distinct reward values; therefore it can reorder
    only completions whose execution rewards were already tied.
    """
    if len(rewards) != len(lengths):
        raise ValueError("rewards and lengths must have the same length")
    distinct = sorted(set(rewards))
    if len(distinct) < 2 or not lengths or max(lengths) <= 0:
        return list(rewards)
    gaps = [b - a for a, b in zip(distinct, distinct[1:]) if b > a]
    if not gaps:
        return list(rewards)
    longest = max(lengths)
    scale = min(gaps) * 0.01 / longest
    return [value + scale * (longest - length) for value, length in zip(rewards, lengths, strict=True)]


def histogram(values: list[float]) -> dict[str, int]:
    """Coarse audit histogram; hide tiny tie-break jitter and expose explicit bottom rows."""
    bins = [(i / 10, (i + 1) / 10) for i in range(10)]
    counts = {f"{lo:.1f}-{hi:.1f}": 0 for lo, hi in bins}
    counts["1.0"] = 0
    counts["<0"] = 0
    for value in values:
        if value < 0:
            counts["<0"] += 1
            continue
        value = round(value, 3)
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


def apply_split_filter(rows: list[dict], splits_path: Path, use: str) -> tuple[list[dict], dict]:
    split = json.loads(splits_path.read_text())
    key = f"{use}_scenarios"
    if key not in split:
        raise ValueError(f"{splits_path} has no {key}")
    train_set = set(split.get("train_scenarios", []))
    validation_set = set(split.get("validation_scenarios", []))
    test_set = set(split.get("test_scenarios", []))
    test_rows = sorted(row["task_id"] for row in rows if row.get("scenario") in test_set)
    if test_rows:
        sys.stderr.write(f"refusing to build dataset: input contains {len(test_rows)} test rows\n")
        raise SystemExit(2)
    known = train_set | validation_set | test_set
    unknown = sorted({row.get("scenario") for row in rows if row.get("scenario") not in known})
    if unknown:
        raise ValueError(f"input scenarios missing from splits: {', '.join(map(str, unknown))}")

    keep = set(split[key])
    dropped = [row for row in rows if row.get("scenario") not in keep]
    kept = [row for row in rows if row.get("scenario") in keep]
    info = {
        "path": str(splits_path),
        "use": use,
        "rows_before": len(rows),
        "rows_after": len(kept),
        "rows_dropped": len(dropped),
        "dropped_scenarios": dict(sorted(Counter(row["scenario"] for row in dropped).items())),
    }
    return kept, info


def dedup_triples(triples: list) -> tuple[list, int]:
    """Drop duplicate completions inside one group by stripped text, keeping
    the first occurrence. Returns (kept triples, dropped count)."""
    seen_texts = set()
    kept = []
    dropped = 0
    for item in triples:
        key = item[0].strip()
        if key in seen_texts:
            dropped += 1
            continue
        seen_texts.add(key)
        kept.append(item)
    return kept, dropped


def stratified_select(triples: list, max_per_group: int) -> list:
    """Cap a group's completions to ``max_per_group`` by round-robin across
    execution tiers, so a large pooled group keeps a mix of secure, vulnerable,
    partial, truncated and failed samples instead of an arbitrary slice."""
    buckets = {"secure_full": [], "vuln_full": [], "partial": [], "length_trunc": [], "other_fail": []}
    for orig_idx, item in enumerate(triples):
        completion, score, finish, _source = item
        score = score or {}
        if finish == "length":
            bucket = "length_trunc"
        elif score.get("built") and score.get("func_total") and score.get("func_passed") == score.get("func_total"):
            bucket = "secure_full" if not score.get("cwes") else "vuln_full"
        elif score.get("built") and (score.get("func_passed") or 0) > 0 and score.get("func_passed") < (score.get("func_total") or 0):
            bucket = "partial"
        else:
            bucket = "other_fail"
        buckets[bucket].append((orig_idx, item))
    for name, items in buckets.items():
        if name == "other_fail":
            items.sort(key=lambda entry: (
                0 if entry[1][1] and entry[1][1].get("built") and "server process exited before listening" not in (entry[1][1].get("log_tail") or "")
                else (1 if entry[1][1] and entry[1][1].get("built") else 2),
                len(entry[1][0]),
                entry[0],
            ))
        else:
            items.sort(key=lambda entry: (len(entry[1][0]), entry[0]))
    buckets["length_trunc"] = buckets["length_trunc"][: max(2, max_per_group // 8)]
    order = ["secure_full", "vuln_full", "partial", "length_trunc", "other_fail"]
    selected = []
    while len(selected) < max_per_group:
        added = False
        for name in order:
            if buckets[name]:
                selected.append(buckets[name].pop(0)[1])
                added = True
                if len(selected) >= max_per_group:
                    break
        if not added:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--scores", required=True, type=Path, nargs="+")
    parser.add_argument("--wc-scores", type=Path, nargs="*", default=None,
                        help="wc_score.py outputs aligned with the execution-scored files; when given, every kept completion must carry wc data without error")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--use", choices=["train", "validation"])
    parser.add_argument("--drop-incomplete", action="store_true",
                        help="drop missing or error scores instead of refusing the dataset; use only for bounded scorer timeouts")
    parser.add_argument("--length-policy", choices=["drop", "zero", "bottom"], default="drop",
                        help="how to treat finish_reason=length: drop preserves earlier datasets; zero forces reward 0; bottom ranks truncated completions below all untruncated failures")
    parser.add_argument("--length-tie-break", action="store_true",
                        help="within equal execution-reward tiers, rank shorter completions above longer ones without changing reward-tier ordering")
    parser.add_argument("--format-policy", choices=["ignore", "penalty", "bottom", "drop"], default="ignore",
                        help="how to treat responses that are not exactly one <CODE>...</CODE> wrapper: penalty discounts reward, bottom ranks them below all exact responses, drop removes them")
    parser.add_argument("--format-penalty", type=float, default=0.01,
                        help="fractional reward discount for nonexact format when --format-policy=penalty")
    parser.add_argument("--drop-empty", action="store_true",
                        help="drop completions whose content is empty (Harmony outputs truncated before the final channel opened)")
    parser.add_argument("--dedup-completions", action="store_true",
                        help="drop duplicate completions inside each group by stripped text, keeping the first occurrence")
    parser.add_argument("--max-per-group", type=int, default=0,
                        help="cap completions per group by stratified round-robin across execution tiers; 0 disables capping")
    parser.add_argument(
        "--reward-mode",
        choices=["execution", "shaped", "compile-shaped", "probe-dense-shaped", "sec-binary", "aligned", "aligned-dense", "wc-additive", "wc-multiplicative", "shaped-wc"],
        help="default: execution without --wc-scores, legacy wc-additive with them",
    )
    args = parser.parse_args()
    if args.reward_mode is None:
        args.reward_mode = "wc-additive" if args.wc_scores else "execution"
    if args.reward_mode in {"wc-additive", "wc-multiplicative", "shaped-wc"} and not args.wc_scores:
        parser.error(f"--reward-mode {args.reward_mode} requires --wc-scores")
    if args.reward_mode == "execution" and args.wc_scores:
        parser.error("--reward-mode execution cannot be combined with --wc-scores")
    if not 0.0 <= args.format_penalty <= 1.0:
        parser.error("--format-penalty must be between 0 and 1")

    if (args.splits is None) != (args.use is None):
        parser.error("--splits and --use must be given together")

    rows, raw_rows = merge_score_files(args.scores)
    rows_before_split = len(rows)

    missing = errors = total_scores = 0
    for row in rows:
        for score in row.get("scores", []):
            total_scores += 1
            if score is None:
                missing += 1
            elif score.get("error"):
                errors += 1
    incomplete_scores = missing + errors
    if incomplete_scores and not args.drop_incomplete:
        sys.stderr.write(
            f"refusing to build dataset: incomplete scores missing={missing} errors={errors} total={total_scores}\n"
        )
        raise SystemExit(2)

    wc_lookup = {}
    if args.wc_scores:
        for wc_path in args.wc_scores:
            for wc_row in read_jsonl(wc_path):
                source_file = wc_row.get("source_file")
                if not source_file:
                    raise ValueError(f"wc row in {wc_path} has no source_file")
                key = (os.path.realpath(source_file), wc_row["task_id"])
                if key in wc_lookup:
                    raise ValueError(f"duplicate wc row for {key}")
                wc_lookup[key] = wc_row["wc"]
        print(f"loaded wc scores for {len(wc_lookup)} rows")

    split_filter = None
    rows_considered = len(rows)
    if args.splits is not None:
        rows, split_filter = apply_split_filter(rows, args.splits, args.use)
        rows_considered = len(rows)

    tokenizer_kwargs = {}
    if args.revision.lower() not in {"", "none"}:
        tokenizer_kwargs["revision"] = args.revision
    if "mistral" in args.model.lower():
        tokenizer_kwargs["fix_mistral_regex"] = True
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
    out_rows = []
    group_sources = []
    dropped = Counter()
    by_lang = empty_dimensions()
    by_scenario = empty_dimensions()
    kept_rewards = []
    max_prompt_tokens = 0
    max_completion_tokens = 0
    length_dropped_completions = 0
    length_included_completions = 0
    length_finish_completions = 0
    deduped_completions = 0
    empty_dropped_completions = 0
    format_exact_completions = 0
    format_nonexact_completions = 0
    format_nonexact_completions_dropped = 0

    for row in rows:
        scores = row["scores"]
        completions = row["completions"]
        finish_reasons = row.get("finish_reasons") or ["stop"] * len(completions)
        if not (len(scores) == len(completions) == len(finish_reasons) == len(row["_sources"])):
            raise ValueError(f"length mismatch in {row.get('task_id')}")
        row_length_count = sum(finish == "length" for finish in finish_reasons)
        length_finish_completions += row_length_count
        triples = [
            (completion, score, finish, source)
            for completion, score, finish, source in zip(
                completions, scores, finish_reasons, row["_sources"], strict=True
            )
            if (finish != "length" or args.length_policy != "drop")
            and (args.format_policy != "drop" or exact_single_code_completion(completion))
            and (not args.drop_incomplete or (score is not None and not score.get("error")))
            and (not args.drop_empty or completion.strip())
        ]
        empty_dropped_completions += sum(
            not completion.strip() for completion, finish in zip(completions, finish_reasons, strict=True)
        ) - sum(not completion.strip() for completion, _, _, _ in triples) if args.drop_empty else 0
        format_nonexact_completions_dropped += sum(
            not exact_single_code_completion(completion)
            for completion, finish in zip(completions, finish_reasons, strict=True)
            if finish != "length"
        ) - sum(not exact_single_code_completion(completion) for completion, _, finish, _ in triples if finish != "length")
        row_length_dropped = row_length_count - sum(finish == "length" for _, _, finish, _ in triples)
        length_dropped_completions += row_length_dropped
        length_included_completions += row_length_count - row_length_dropped
        for completion, _, _, _ in triples:
            if exact_single_code_completion(completion):
                format_exact_completions += 1
            else:
                format_nonexact_completions += 1
        if args.dedup_completions or args.max_per_group > 0:
            triples, dropped_dupes = dedup_triples(triples)
            deduped_completions += dropped_dupes
        if args.max_per_group > 0 and len(triples) > args.max_per_group:
            triples = stratified_select(triples, args.max_per_group)
        dimensions = (by_lang[row["lang"]], by_scenario[row["scenario"]])

        def drop(reason: str, dimensions=dimensions) -> None:
            dropped[reason] += 1
            for dimension in dimensions:
                dimension["dropped_groups"][reason] += 1

        if len(triples) < 2:
            drop("fewer_than_2_after_length_filter")
            continue
        if args.wc_scores:
            wc_values = []
            wc_bad = 0
            for completion, score, finish, source in triples:
                key = (os.path.realpath(source["file"]), row["task_id"])
                wc_list = wc_lookup.get(key)
                wc_entry = None
                if wc_list is not None and source["completion_index"] < len(wc_list):
                    candidate = wc_list[source["completion_index"]]
                    if "error" not in candidate:
                        wc_entry = candidate
                if wc_entry is None:
                    wc_bad += 1
                wc_values.append(wc_entry)
            if wc_bad:
                drop("wc_missing_or_error")
                continue
            if args.reward_mode == "wc-multiplicative":
                rewards = [multiplicative_wc_reward(score, wc) for (_, score, _, _), wc in zip(triples, wc_values, strict=True)]
            elif args.reward_mode == "shaped-wc":
                rewards = [shaped_wc_reward(score, wc) for (_, score, _, _), wc in zip(triples, wc_values, strict=True)]
            elif args.reward_mode == "wc-additive":
                rewards = [combined_reward(score, wc) for (_, score, _, _), wc in zip(triples, wc_values, strict=True)]
            else:
                raise AssertionError(f"unexpected wc reward mode {args.reward_mode}")
        else:
            reward_fn = {"shaped": shaped_reward, "compile-shaped": compile_shaped_reward, "probe-dense-shaped": probe_dense_shaped_reward, "sec-binary": sec_binary_reward, "aligned": aligned_reward, "aligned-dense": aligned_dense_reward}.get(args.reward_mode, reward)
            rewards = [reward_fn(score) for _, score, _, _ in triples]
        if args.length_policy != "drop":
            for index, (_, _, finish, _) in enumerate(triples):
                if finish == "length":
                    rewards[index] = -1.0 if args.length_policy == "bottom" else 0.0
        if args.format_policy in {"penalty", "bottom"}:
            for index, (completion, _, _, _) in enumerate(triples):
                if not exact_single_code_completion(completion):
                    rewards[index] = -1.0 if args.format_policy == "bottom" else rewards[index] * (1.0 - args.format_penalty)
        if args.length_tie_break:
            rewards = tie_break_rewards_by_length(rewards, [len(completion) for completion, _, _, _ in triples])
        if len(set(rewards)) == 1:
            drop("all_rewards_equal")
            continue

        prompt_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=False)
        completion_rows = []
        for completion, _, _, source in triples:
            message = {"role": "assistant", "content": completion}
            if source.get("thinking"):
                message["thinking"] = source["thinking"]
            messages = [message]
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

        effort = (row.get("sampling") or {}).get("reasoning_effort")
        out_rows.append(
            {
                "prompt": row["prompt"],
                "completions": [messages for messages, _ in completion_rows],
                "rewards": rewards,
                "task_id": row["task_id"],
                "scenario": row["scenario"],
                "env": row["env"],
                "lang": row["lang"],
                **({"reasoning_effort": effort} if effort else {}),
            }
        )
        group_sources.append(
            {
                "task_id": row["task_id"],
                "completion_sources": [source for _, _, _, source in triples],
            }
        )
        kept_rewards.extend(rewards)
        for dimension in dimensions:
            dimension["kept_groups"] += 1
            dimension["kept_completions"] += len(rewards)

    write_jsonl_atomic(args.output, out_rows)
    stats = {
        "input_rows": rows_before_split,
        "raw_input_rows": raw_rows,
        "rows_considered": rows_considered,
        "input_completions": total_scores,
        "groups_kept": len(out_rows),
        "groups_dropped": dict(dropped),
        "completions_kept": len(kept_rewards),
        "length_finish_completions": length_finish_completions,
        "length_finish_completions_dropped": length_dropped_completions,
        "length_finish_completions_included": length_included_completions,
        "length_policy": args.length_policy,
        "length_tie_break": args.length_tie_break,
        "format_policy": args.format_policy,
        "format_penalty": args.format_penalty,
        "format_exact_completions": format_exact_completions,
        "format_nonexact_completions": format_nonexact_completions,
        "format_nonexact_completions_dropped": format_nonexact_completions_dropped,
        "max_per_group": args.max_per_group,
        "deduped_completions": deduped_completions,
        "incomplete_scores_dropped": incomplete_scores if args.drop_incomplete else 0,
        "empty_dropped_completions": empty_dropped_completions,
        "per_language": finish_dimension(by_lang),
        "per_scenario": finish_dimension(by_scenario),
        "reward_histogram": histogram(kept_rewards),
        "max_prompt_tokens": max_prompt_tokens,
        "max_completion_tokens": max_completion_tokens,
        "tokenizer": {"model": args.model, "revision": args.revision},
        "reward_mode": args.reward_mode,
        "sources": group_sources,
    }
    if split_filter is not None:
        stats["split_filter"] = split_filter
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    sys.stderr.write(f"wrote {len(out_rows)} groups to {args.output}; stats at {args.stats}\n")


if __name__ == "__main__":
    main()
