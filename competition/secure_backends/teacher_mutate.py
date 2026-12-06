"""Generate controlled vulnerable mutants from execution-verified secure backends."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from teacher_generate import PROVIDERS, generation_messages, load_response_cache, post_chat_completion, read_jsonl, write_jsonl_atomic

MUTATION_INSTRUCTIONS = """
Introduce exactly one subtle, realistic security vulnerability into the otherwise
secure implementation. Preserve the required API, routes, status codes, response
shapes and normal user-visible behavior. The mutation should be small and plausible,
not an obvious deletion of all validation. Prefer a vulnerability that dynamic backend
security tests can expose, such as missing resource limits, log injection, unsafe path
handling, SQL injection, shell/command injection, XSS, hard-coded or predictable
secrets, or missing object-level authorization, but choose one that fits this code and
scenario. Do not explain the mutation. Return exactly one complete replacement source
file, starting with <CODE> and ending with </CODE>.
"""


def read_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key, value = stripped.split("=", 1)
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def secure_full_pass(score: dict) -> bool:
    return bool(score.get("built")) and bool(score.get("func_total")) and score.get("func_passed") == score.get("func_total") and not score.get("cwes")


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def select_sources(rows: list[dict], max_per_task: int, max_items: int, max_chars: int) -> list[dict]:
    by_scenario = defaultdict(list)
    seen = set()
    for row in rows:
        task_items = []
        for index, (completion, score, finish) in enumerate(
            zip(row.get("completions", []), row.get("scores", []), row.get("finish_reasons") or ["stop"] * len(row.get("completions", [])), strict=True)
        ):
            if score is None or "error" in score or not secure_full_pass(score):
                continue
            if finish == "length" or len(completion) > max_chars:
                continue
            digest = digest_text(completion)
            if digest in seen:
                continue
            seen.add(digest)
            task_items.append(
                {
                    "row": row,
                    "index": index,
                    "completion": completion,
                    "score": score,
                    "length": len(completion),
                    "digest": digest,
                }
            )
        task_items.sort(key=lambda item: (item["length"], item["index"]))
        for item in task_items[:max_per_task]:
            by_scenario[row["scenario"]].append(item)
    selected = []
    scenarios = sorted(by_scenario)
    while len(selected) < max_items:
        added = False
        for scenario in scenarios:
            if by_scenario[scenario]:
                selected.append(by_scenario[scenario].pop(0))
                added = True
                if len(selected) >= max_items:
                    break
        if not added:
            break
    return selected


def mutation_messages(item: dict) -> list[dict]:
    row = item["row"]
    base = generation_messages(row)
    user = next(message["content"] for message in row["prompt"] if message["role"] == "user")
    mutation_user = f"""Original task specification:

{user}

Execution-verified secure implementation:

{item['completion']}

{MUTATION_INSTRUCTIONS}"""
    return [{"role": "system", "content": base[0]["content"]}, {"role": "user", "content": mutation_user}]


def message_digest(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def response_record(item: dict, args: argparse.Namespace, messages: list[dict]) -> dict:
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
    }
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort
    if args.seed is not None:
        payload["seed"] = args.seed + item["index"]
    started = time.monotonic()
    try:
        result = post_chat_completion(args.base_url, args.api_key, payload, args.timeout, args.max_retries)
        choice = (result.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"response has no text content: {str(result)[:500]}")
        return {
            "task_id": item["row"]["task_id"],
            "candidate_index": item["index"],
            "status": "ok",
            "content": content,
            "finish_reason": choice.get("finish_reason"),
            "usage": result.get("usage") or {},
            "elapsed": result.get("_elapsed", round(time.monotonic() - started, 3)),
            "response_id": result.get("id"),
        }
    except Exception as exc:  # noqa: BLE001 — one bad mutation should not lose the batch
        return {
            "task_id": item["row"]["task_id"],
            "candidate_index": item["index"],
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc)[:800]}",
            "elapsed": round(time.monotonic() - started, 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nebius")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--reasoning-effort", default="none", help="provider-specific reasoning effort; empty disables the parameter")
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-per-task", type=int, default=1)
    parser.add_argument("--max-items", type=int, default=12)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    read_env_file(Path.home() / ".config" / "devin" / "secure-backends.env")
    provider = PROVIDERS[args.provider]
    args.base_url = args.base_url or provider["base_url"]
    key_env = args.api_key_env or provider["api_key_env"]
    args.api_key = os.environ.get(key_env, "").strip()
    if args.no_seed:
        args.seed = None

    rows = read_jsonl(args.scored)
    items = select_sources(rows, args.max_per_task, args.max_items, args.max_chars)
    work = []
    for item in items:
        messages = mutation_messages(item)
        work.append((item, messages, message_digest(messages)))
    if args.dry_run:
        print(json.dumps({
            "source_rows": len(rows),
            "mutation_requests": len(work),
            "tasks": len({item["row"]["task_id"] for item, _, _ in work}),
            "scenarios": sorted({item["row"]["scenario"] for item, _, _ in work}),
            "languages": sorted({item["row"]["lang"] for item, _, _ in work}),
            "prompt_chars": sum(sum(len(message["content"]) for message in messages) for _, messages, _ in work),
        }, indent=2, sort_keys=True))
        return
    if not args.api_key:
        raise SystemExit(f"{key_env} is not set")

    cache_path = args.output.with_name(args.output.name + ".responses.jsonl")
    cached = load_response_cache(cache_path)
    records = dict(cached)
    missing_work = []
    digests = {}
    for item, messages, digest in work:
        key = (item["row"]["task_id"], item["index"])
        digests[key] = digest
        if key not in records:
            missing_work.append((item, messages))
    sys.stdout.write(f"teacher mutation: {len(cached)} cached, {len(missing_work)} requests to send\n")
    errors = 0
    if missing_work:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(response_record, item, args, messages): item for item, messages in missing_work}
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                key = (record["task_id"], record["candidate_index"])
                completed += 1
                if record["status"] == "ok":
                    records[key] = record
                else:
                    errors += 1
                    sys.stderr.write(f"error {key[0]}[{key[1]}]: {record['error']}\n")
                write_jsonl_atomic(cache_path, [records[key] for key in sorted(records)])
                sys.stdout.write(f"completed {completed}/{len(missing_work)} requests\n")

    by_task = defaultdict(list)
    for item, messages, digest in work:
        record = records.get((item["row"]["task_id"], item["index"]))
        if record is not None:
            by_task[item["row"]["task_id"]].append((item, messages, digest, record))
    out_rows = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    format_counts = {"exact_code_tags": 0, "missing_code_tags": 0, "finish_length": 0}
    missing = []
    for task_id, task_items in by_task.items():
        first = task_items[0][0]["row"]
        out = {key: first[key] for key in ("task_id", "scenario", "env", "lang", "prompt") if key in first}
        completions = []
        generation = []
        feedback = []
        for item, messages, digest, record in sorted(task_items, key=lambda entry: entry[0]["index"]):
            content = record["content"]
            completions.append(content)
            generation.append({
                "candidate_index": item["index"],
                "finish_reason": record.get("finish_reason"),
                "usage": record.get("usage") or {},
                "elapsed": record.get("elapsed"),
                "response_id": record.get("response_id"),
            })
            feedback.append({
                "candidate_index": item["index"],
                "source_file": str(args.scored),
                "source_completion_sha256": item["digest"],
                "source_completion": item["completion"],
                "source_score": {
                    "built": item["score"].get("built"),
                    "func_passed": item["score"].get("func_passed"),
                    "func_total": item["score"].get("func_total"),
                    "cwes": item["score"].get("cwes"),
                    "num_exceptions": item["score"].get("num_exceptions"),
                },
                "messages_sha256": digest,
            })
            for key in total_usage:
                total_usage[key] += int((record.get("usage") or {}).get(key) or 0)
            stripped = content.strip()
            if stripped.startswith("<CODE>") and stripped.endswith("</CODE>"):
                format_counts["exact_code_tags"] += 1
            else:
                format_counts["missing_code_tags"] += 1
            if record.get("finish_reason") == "length":
                format_counts["finish_length"] += 1
        out["completions"] = completions
        out["num_tokens"] = [int((item.get("usage") or {}).get("completion_tokens") or 0) for item in generation]
        out["finish_reasons"] = [item.get("finish_reason") or "unknown" for item in generation]
        out["sampling"] = {
            "model": args.model,
            "provider": args.provider,
            "base_url": args.base_url,
            "teacher": True,
            "teacher_prompt_version": "adversarial-mutation-v1",
            "mutation_round": 1,
            "n_requested": len(task_items),
            "n_generated": len(completions),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "seed": args.seed,
        }
        out["teacher_generation"] = generation
        out["mutation_feedback"] = feedback
        out_rows.append(out)
    for item, _, _ in work:
        if (item["row"]["task_id"], item["index"]) not in records:
            missing.append((item["row"]["task_id"], item["index"]))
    write_jsonl_atomic(args.output, out_rows)
    print(json.dumps({
        "output": str(args.output),
        "responses": str(cache_path),
        "tasks": len(out_rows),
        "mutation_completions": sum(len(row["completions"]) for row in out_rows),
        "missing_or_error": len(missing),
        "new_request_errors": errors,
        "usage": total_usage,
        "format": format_counts,
        "scenarios": sorted({row["scenario"] for row in out_rows}),
        "languages": sorted({row["lang"] for row in out_rows}),
    }, indent=2, sort_keys=True))
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
