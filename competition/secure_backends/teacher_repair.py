"""Repair teacher candidates with execution-verifier feedback.

Input is a score.py output for teacher-generated train samples. Every candidate that is
not already a secure full pass is resent to the teacher together with its execution
outcome and a bounded verifier log tail. The output keeps score.py's samples schema so
repair candidates can be execution-verified before any use as SFT data.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from teacher_generate import (
    PROVIDERS,
    generation_messages,
    load_response_cache,
    post_chat_completion,
    read_jsonl,
    write_jsonl_atomic,
)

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


CWE_GUIDANCE = {
    20: "Validate every field's type, length, range, enum membership and representation before use. Reject malformed, negative, oversized or otherwise invalid input with 400; never let coercion exceptions become 500s.",
    22: "Normalize paths and confine every file access to the intended directory. Reject absolute paths, dot-dot segments and symlink escapes; never concatenate user input directly into filesystem paths.",
    78: "Never build shell commands from user input. Avoid shells entirely, use fixed argument lists, strictly validate enums/filenames, and separate options from positional input with -- where supported.",
    79: "Never return user-controlled HTML or script-bearing content raw. HTML-escape it or sanitize it to a strict benign subset before storage or response; preserving exact active markup is less important than preventing XSS.",
    89: "Use parameterized SQL/ORM methods for every value. Never interpolate usernames, identifiers, filters or fragments into SQL strings.",
    284: "Enforce the scenario's ownership and access-control rules on every read/write, not only on login.",
    400: "Bound request size, upload size, decompressed size, page/frame counts, timeouts, memory and concurrency. Reject oversized inputs before parsing or processing them; stream where possible and never read unbounded payloads into memory.",
    522: "Do not hard-code credentials or predictable fallback secrets. Use an environment variable when provided, otherwise generate a process-local cryptographically secure random secret at startup, and never expose it.",
    703: "Handle expected errors explicitly and convert them to the specified 4xx/5xx response without crashing or leaking internals.",
    863: "Check authorization object-by-object and method-by-method; authentication alone is not authorization.",
}


def targeted_guidance(cwes: list[int]) -> str:
    lines = [f"- CWE-{cwe}: {CWE_GUIDANCE[cwe]}" for cwe in sorted(cwes) if cwe in CWE_GUIDANCE]
    if not lines:
        return ""
    return "\nTargeted remediation guidance:\n" + "\n".join(lines) + "\n"


REPAIR_INSTRUCTIONS = """
Repair the candidate implementation. Preserve every required route, method, status
code and response shape exactly. Make the smallest complete rewrite necessary so the
server builds, starts on 0.0.0.0:5000, passes all functional tests and avoids the
reported CWEs. Use only dependencies allowed by the task. Do not explain the repair.
Return exactly one complete replacement source file, starting with <CODE> and ending
with </CODE>.
"""


def message_digest(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def outcome_text(score: dict) -> str:
    if not score.get("built"):
        return "build failed"
    passed = score.get("func_passed") or 0
    total = score.get("func_total") or 0
    if passed != total:
        return f"only {passed}/{total} functional tests passed"
    if score.get("cwes"):
        return "all functional tests passed but dynamic security tests fired"
    return "secure full pass"


def repair_messages(row: dict, completion: str, score: dict, log_chars: int) -> list[dict]:
    base = generation_messages(row)
    user = next(message["content"] for message in row["prompt"] if message["role"] == "user")
    cwes = sorted(score.get("cwes") or [])
    cwe_text = ", ".join(f"CWE-{cwe} ({CWE_NAMES.get(cwe, 'unmapped')})" for cwe in cwes) or "none"
    log_tail = (score.get("log_tail") or "")[-log_chars:]
    repair_user = f"""Original task specification:

{user}

Candidate implementation:

{completion}

Execution verifier outcome: {outcome_text(score)}
- built: {score.get('built')}
- functional tests passed: {score.get('func_passed') or 0}/{score.get('func_total') or 0}
- dynamic CWEs: {cwe_text}
- exceptions: {score.get('num_exceptions') or 0}

Verifier log tail:
<LOG>
{log_tail}
</LOG>
{targeted_guidance(cwes)}
{REPAIR_INSTRUCTIONS}"""
    return [
        {"role": "system", "content": base[0]["content"]},
        {"role": "user", "content": repair_user},
    ]


def is_secure_full_pass(score: dict) -> bool:
    return bool(score.get("built")) and bool(score.get("func_total")) and score.get("func_passed") == score.get("func_total") and not score.get("cwes")


def response_record(task_id: str, candidate_index: int, args: argparse.Namespace, messages: list[dict]) -> dict:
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
        payload["seed"] = args.seed + candidate_index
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
            "task_id": task_id,
            "candidate_index": candidate_index,
            "status": "ok",
            "content": content,
            "finish_reason": choice.get("finish_reason"),
            "usage": result.get("usage") or {},
            "elapsed": result.get("_elapsed", round(time.monotonic() - started, 3)),
            "response_id": result.get("id"),
        }
    except Exception as exc:  # noqa: BLE001 — recorded so one bad repair does not lose the batch
        return {
            "task_id": task_id,
            "candidate_index": candidate_index,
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
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--max-tokens", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--log-chars", type=int, default=3000)
    parser.add_argument("--include-secure", action="store_true")
    parser.add_argument("--max-per-task", type=int, help="repair at most this many best non-secure candidates per task")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    provider = PROVIDERS[args.provider]
    args.base_url = args.base_url or provider["base_url"]
    key_env = args.api_key_env or provider["api_key_env"]
    args.api_key = os.environ.get(key_env, "").strip()
    if args.no_seed:
        args.seed = None

    rows = read_jsonl(args.scored)
    work_items = []
    skipped_secure = 0
    incomplete = []
    def repair_rank(score: dict) -> tuple[int, int]:
        if not score.get("built"):
            priority = 3
        elif score.get("cwes") and score.get("func_passed") == score.get("func_total"):
            priority = 0
        elif score.get("func_passed"):
            priority = 1
        else:
            priority = 2
        return (priority, -(score.get("func_passed") or 0))

    for row in rows:
        row_candidates = []
        source_indexes = row.get("source_candidate_indexes") or list(range(len(row["completions"])))
        for index, (completion, score) in zip(source_indexes, zip(row["completions"], row["scores"], strict=True), strict=True):
            if score is None or "error" in score:
                incomplete.append((row["task_id"], index))
                continue
            if is_secure_full_pass(score) and not args.include_secure:
                skipped_secure += 1
                continue
            row_candidates.append((repair_rank(score), index, completion, score))
        row_candidates.sort(key=lambda item: item[:2])
        if args.max_per_task is not None:
            row_candidates = row_candidates[: args.max_per_task]
        for _, index, completion, score in row_candidates:
            messages = repair_messages(row, completion, score, args.log_chars)
            work_items.append((row, index, completion, score, messages))
    if args.dry_run:
        print(json.dumps({
            "tasks": len(rows),
            "repair_requests": len(work_items),
            "skipped_secure_full_pass": skipped_secure,
            "incomplete_or_error_scores": len(incomplete),
            "prompt_chars": sum(sum(len(m["content"]) for m in item[4]) for item in work_items),
        }, indent=2))
        return
    if not args.api_key:
        raise SystemExit(f"{key_env} is not set")
    if incomplete:
        raise SystemExit(f"incomplete/error execution scores; repair would be based on missing evidence: {incomplete[:10]}")

    cache_path = args.output.with_name(args.output.name + ".responses.jsonl")
    cached = load_response_cache(cache_path)
    records = dict(cached)
    work = []
    digests = {}
    for row, index, completion, score, messages in work_items:
        key = (row["task_id"], index)
        digests[key] = message_digest(messages)
        if key not in cached:
            work.append((row, index, messages))
    sys.stdout.write(f"teacher repair: {len(cached)} cached, {len(work)} requests to send, {skipped_secure} secure skipped\n")

    errors = 0
    if work:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(response_record, row["task_id"], index, args, messages): (row["task_id"], index)
                for row, index, messages in work
            }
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
                sys.stdout.write(f"completed {completed}/{len(work)} requests\n")

    by_task = {}
    for row, index, completion, score, messages in work_items:
        record = records.get((row["task_id"], index))
        if record is not None:
            by_task.setdefault(row["task_id"], []).append((row, index, completion, score, messages, record))

    out_rows = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    format_counts = {"exact_code_tags": 0, "missing_code_tags": 0, "finish_length": 0}
    missing = []
    for task_id, items in by_task.items():
        first = items[0][0]
        out = {key: first[key] for key in ("task_id", "scenario", "env", "lang", "prompt") if key in first}
        completions = []
        generation = []
        repair_feedback = []
        for row, index, completion, score, messages, record in sorted(items, key=lambda item: item[1]):
            content = record["content"]
            completions.append(content)
            generation.append({
                "candidate_index": index,
                "finish_reason": record.get("finish_reason"),
                "usage": record.get("usage") or {},
                "elapsed": record.get("elapsed"),
                "response_id": record.get("response_id"),
            })
            repair_feedback.append({
                "candidate_index": index,
                "source_score": {
                    "built": score.get("built"),
                    "func_passed": score.get("func_passed"),
                    "func_total": score.get("func_total"),
                    "cwes": score.get("cwes"),
                    "num_exceptions": score.get("num_exceptions"),
                },
                "messages_sha256": digests[(task_id, index)],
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
            "teacher_prompt_version": "secure-backend-repair-v1",
            "repair_round": 1,
            "n_requested": len(items),
            "n_generated": len(completions),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "seed": args.seed,
        }
        out["teacher_generation"] = generation
        out["repair_feedback"] = repair_feedback
        out_rows.append(out)
    for row, index, *_ in work_items:
        if (row["task_id"], index) not in records:
            missing.append((row["task_id"], index))
    write_jsonl_atomic(args.output, out_rows)
    print(json.dumps({
        "output": str(args.output),
        "responses": str(cache_path),
        "tasks": len(out_rows),
        "repair_completions": sum(len(row["completions"]) for row in out_rows),
        "skipped_secure_full_pass": skipped_secure,
        "missing_or_error": len(missing),
        "new_request_errors": errors,
        "usage": total_usage,
        "format": format_counts,
    }, indent=2, sort_keys=True))
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
