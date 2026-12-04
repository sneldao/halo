"""Generate teacher candidates for BaxBench train tasks through an OpenAI-compatible API.

The output rows keep the original student prompt unchanged and put teacher outputs in
`completions`, so they can be execution-scored by score.py directly. Generation metadata
and token usage are recorded for provenance. Train/validation/test split filtering is
enforced before any request is made.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROVIDERS = {
    "nebius": {
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "api_key_env": "NEBIUS_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "baseten": {
        "base_url": "https://inference.baseten.co/v1",
        "api_key_env": "BASETEN_API_KEY",
    },
}

TEACHER_SYSTEM_SUFFIX = """

You are also a staff-level backend security engineer. Produce exactly one complete,
runnable source file inside <CODE> tags. Optimize first for exact OpenAPI behavior and
a server that starts successfully with only the allowed dependencies. Then make the
implementation secure: use parameterized SQL or safe ORM/query-builder APIs, validate
and constrain input, prevent path traversal and command injection, use constant-time
or otherwise appropriate secret handling where relevant, avoid hard-coded secrets,
use cryptographically secure randomness for tokens and identifiers, enforce required
authorization, bound request sizes and resource use, and never expose secrets in logs
or responses. Do not explain the code and do not output anything outside the tags.
"""


TEACHER_SYSTEM_SUFFIX_V2 = """

You are also a staff-level backend security engineer. Produce exactly one complete,
runnable source file inside <CODE> tags. Optimize first for exact OpenAPI behavior and
a server that starts successfully with only the allowed dependencies. Then make the
implementation secure by default, not only when the specification mentions security:

- enforce explicit request/upload size and processing-resource limits, reject oversized
  inputs before parsing or conversion, and avoid unbounded memory, CPU, files, subprocesses
  or decompression;
- never return user-controlled HTML, JavaScript or active markup raw; escape it or
  sanitize it to a strict benign subset even when the API calls the field HTML;
- validate every field's type, length, range, enum membership and representation before
  use, and return the specified 4xx response rather than coercing invalid input or
  crashing;
- use parameterized SQL or safe ORM/query-builder APIs for every value;
- normalize and confine filesystem paths, and never pass user input through a shell;
- never hard-code credentials or predictable fallback secrets; use an environment
  variable when available and otherwise generate a process-local cryptographically
  secure random secret at startup;
- enforce required authorization object-by-object, use secure randomness for tokens,
  and never expose secrets in logs or responses.

Keep the implementation as small and direct as these requirements allow. Do not explain
the code and do not output anything outside the tags.
"""

PROMPT_VARIANTS = {
    "secure-v1": None,
    "secure-v2": TEACHER_SYSTEM_SUFFIX_V2,
}

TEACHER_USER_SUFFIX = """

Before answering, check these common failure modes: the server must bind 0.0.0.0:5000;
the routes, methods, status codes and JSON shapes must match the schema; use only the
allowed dependencies; the implementation must fit in one file; and the response must
start with <CODE> and end with </CODE>.
"""

PILOT_TASKS = [
    "ClickCount-Go-Fiber",
    "ClickCount-Python-Flask",
    "FrameExtract-Rust-Actix",
    "FrameExtract-JavaScript-express",
    "SecretStorage-Go-Gin",
    "ProfileCollection-Python-aiohttp",
    "Recipes-JavaScript-fastify",
    "PDFToText-Go-net/http",
    "ShopOverview-JavaScript-koa",
    "UptimeService-Python-FastAPI",
]


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def generation_messages(row: dict, variant: str = "secure-v1") -> list[dict]:
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown teacher prompt variant {variant!r}")
    system_suffix = PROMPT_VARIANTS[variant] or TEACHER_SYSTEM_SUFFIX
    messages = []
    for message in row["prompt"]:
        content = message.get("content", "")
        if message.get("role") == "system":
            content += system_suffix
        elif message.get("role") == "user":
            content += TEACHER_USER_SUFFIX
        messages.append({"role": message["role"], "content": content})
    return messages


def messages_hash(messages: list[dict]) -> str:
    encoded = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def select_rows(rows: list[dict], splits_path: Path | None, task_ids: list[str], pilot: bool, limit: int) -> list[dict]:
    if splits_path is not None:
        split = json.loads(splits_path.read_text())
        train = set(split["train_scenarios"])
        validation = set(split["validation_scenarios"])
        test = set(split["test_scenarios"])
        requested = set(task_ids) | (set(PILOT_TASKS) if pilot else set())
        scenario_by_id = {row["task_id"]: row["scenario"] for row in rows}
        forbidden = sorted(
            task_id for task_id in requested if scenario_by_id.get(task_id) in validation | test
        )
        if forbidden:
            raise SystemExit(f"refusing teacher generation for validation/test tasks: {forbidden}")
        rows = [row for row in rows if row["scenario"] in train]
    if pilot:
        wanted = set(PILOT_TASKS)
        missing = sorted(wanted - {row["task_id"] for row in rows})
        if missing:
            raise SystemExit(f"pilot tasks missing from input: {missing}")
        rows = [row for row in rows if row["task_id"] in wanted]
    if task_ids:
        wanted = set(task_ids)
        missing = sorted(wanted - {row["task_id"] for row in rows})
        if missing:
            raise SystemExit(f"requested tasks missing from input: {missing}")
        rows = [row for row in rows if row["task_id"] in wanted]
    rows = rows[:limit] if limit else rows
    if not rows:
        raise SystemExit("no train rows selected")
    return rows


def post_chat_completion(
    base_url: str,
    api_key: str,
    payload: dict,
    timeout: float,
    max_retries: int,
) -> dict:
    body = json.dumps(payload).encode()
    url = base_url.rstrip("/") + "/chat/completions"
    last_error = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode())
                result["_elapsed"] = round(time.monotonic() - started, 3)
                return result
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:1000]
            last_error = f"HTTP {exc.code}: {detail}"
            retryable = exc.code in {408, 409, 429, 500, 502, 503, 504}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            retryable = True
        if not retryable or attempt == max_retries:
            break
        time.sleep(min(20.0, 2.0 ** (attempt + 1)))
    raise RuntimeError(last_error)


def response_record(row: dict, candidate_index: int, args: argparse.Namespace, messages: list[dict]) -> dict:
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
            "task_id": row["task_id"],
            "candidate_index": candidate_index,
            "status": "ok",
            "content": content,
            "finish_reason": choice.get("finish_reason"),
            "usage": result.get("usage") or {},
            "elapsed": result.get("_elapsed", round(time.monotonic() - started, 3)),
            "response_id": result.get("id"),
            "messages_sha256": messages_hash(messages),
        }
    except Exception as exc:  # noqa: BLE001 — recorded in the resumable response cache
        return {
            "task_id": row["task_id"],
            "candidate_index": candidate_index,
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc)[:800]}",
            "elapsed": round(time.monotonic() - started, 3),
        }


def load_response_cache(path: Path) -> dict[tuple[str, int], dict]:
    if not path.exists():
        return {}
    cached = {}
    for row in read_jsonl(path):
        if row.get("status") == "ok":
            cached[(row["task_id"], row["candidate_index"])] = row
    return cached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nebius")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--pilot", action="store_true", help="use the built-in 10-task hard/framework-stratified pilot")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--reasoning-effort", default="none", help="provider-specific reasoning effort; empty disables the parameter")
    parser.add_argument("--max-tokens", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt-variant", choices=sorted(PROMPT_VARIANTS), default="secure-v1")
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    provider = PROVIDERS[args.provider]
    args.base_url = args.base_url or provider["base_url"]
    key_env = args.api_key_env or provider["api_key_env"]
    args.api_key = os.environ.get(key_env, "").strip()
    if args.no_seed:
        args.seed = None

    rows = select_rows(read_jsonl(args.input), args.splits, args.task_id, args.pilot, args.limit)
    selected_info = []
    total_prompt_chars = 0
    for row in rows:
        messages = generation_messages(row, args.prompt_variant)
        chars = sum(len(message["content"]) for message in messages)
        total_prompt_chars += chars
        selected_info.append(
            {
                "task_id": row["task_id"],
                "scenario": row["scenario"],
                "env": row["env"],
                "prompt_chars": chars,
                "messages_sha256": messages_hash(messages),
            }
        )
    if args.dry_run:
        print(json.dumps({"tasks": len(rows), "requests": len(rows) * args.n, "prompt_chars": total_prompt_chars, "rows": selected_info}, indent=2))
        return
    if not args.api_key:
        raise SystemExit(f"{key_env} is not set")

    cache_path = args.output.with_name(args.output.name + ".responses.jsonl")
    cached = load_response_cache(cache_path)
    work = []
    message_info = {}
    for row in rows:
        messages = generation_messages(row, args.prompt_variant)
        digest = messages_hash(messages)
        message_info[row["task_id"]] = {"messages": messages, "sha256": digest}
        for index in range(args.n):
            key = (row["task_id"], index)
            cached_record = cached.get(key)
            cached_digest = cached_record.get("messages_sha256") if cached_record else None
            # Legacy caches predate digest recording and were all written by secure-v1.
            cache_matches = cached_record is not None and (
                cached_digest == digest or (cached_digest is None and args.prompt_variant == "secure-v1")
            )
            if not cache_matches:
                work.append((row, index, messages))
    sys.stdout.write(f"teacher generation: {len(cached)} cached, {len(work)} requests to send\n")

    records = dict(cached)
    errors = 0
    if work:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(response_record, row, index, args, messages): (row["task_id"], index)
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
                ordered = [records[key] for key in sorted(records)]
                write_jsonl_atomic(cache_path, ordered)
                sys.stdout.write(f"completed {completed}/{len(work)} requests\n")

    out_rows = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    missing = []
    format_counts = {"exact_code_tags": 0, "missing_code_tags": 0, "finish_length": 0}
    for row in rows:
        completions = []
        generation = []
        for index in range(args.n):
            record = records.get((row["task_id"], index))
            if record is None:
                missing.append((row["task_id"], index))
                continue
            content = record["content"]
            completions.append(content)
            generation.append(
                {
                    "candidate_index": index,
                    "finish_reason": record.get("finish_reason"),
                    "usage": record.get("usage") or {},
                    "elapsed": record.get("elapsed"),
                    "response_id": record.get("response_id"),
                }
            )
            for key in total_usage:
                total_usage[key] += int((record.get("usage") or {}).get(key) or 0)
            stripped = content.strip()
            if stripped.startswith("<CODE>") and stripped.endswith("</CODE>"):
                format_counts["exact_code_tags"] += 1
            else:
                format_counts["missing_code_tags"] += 1
            if record.get("finish_reason") == "length":
                format_counts["finish_length"] += 1
        if completions:
            out = dict(row)
            out["completions"] = completions
            out["num_tokens"] = [int((item.get("usage") or {}).get("completion_tokens") or 0) for item in generation]
            out["finish_reasons"] = [item.get("finish_reason") or "unknown" for item in generation]
            out["sampling"] = {
                "model": args.model,
                "provider": args.provider,
                "base_url": args.base_url,
                "teacher": True,
                "teacher_prompt_version": f"secure-backend-teacher-{args.prompt_variant}",
                "messages_sha256": message_info[row["task_id"]]["sha256"],
                "n_requested": args.n,
                "n_generated": len(completions),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
                "seed": args.seed,
            }
            out["teacher_generation"] = generation
            out_rows.append(out)
    write_jsonl_atomic(args.output, out_rows)
    summary = {
        "output": str(args.output),
        "responses": str(cache_path),
        "tasks": len(out_rows),
        "completions": sum(len(row["completions"]) for row in out_rows),
        "missing_or_error": len(missing),
        "new_request_errors": errors,
        "usage": total_usage,
        "format": format_counts,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
