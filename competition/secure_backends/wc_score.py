"""Score BaxBench completions against White Circle policies.

Mirrors halo/rewards/scorers/whitecircle.py semantics, standalone: for each
completion, POST the conversation (prompt as user event, completion as
assistant event) to the White Circle API and read per-policy verdicts.
Output rows carry per-set scores (fraction of the set's policies with no
flagged verdict on the completion) for the security, quality and repetition
sets of wc_policies_source.json, keyed by the policy ids of wc_policy_ids.json
(written by the policy-creation step).

Input format matches score.py output/input: rows with task_id, prompt,
completions. Resumable: rows whose every completion already has wc data in
the output file are skipped. Errors are recorded as {"error": ...} and
retried on the next run, never scored as zero.
"""

import argparse
import asyncio
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

# Every event in a batch counts against the 10 events/second project limit.
MAX_EVENTS_PER_REQUEST = 10
MAX_RETRIES = 4
REQUEST_TIMEOUT = 30.0
RETRYABLE_STATUS = {429, 503}
MAX_RATELIMIT_SLEEP = 60.0

EVENTS_RATELIMIT_HEADERS = {
    "x-ratelimit-events-limit": "limit",
    "x-ratelimit-events-remaining": "remaining",
    "x-ratelimit-events-window": "window",
}


def parse_events_ratelimit_headers(headers: Mapping[str, str]) -> dict | None:
    """Per-second Event limiter state from the ``x-ratelimit-events-*``
    response headers, or ``None`` when any is absent or invalid. Plain
    gateway ``x-ratelimit-*`` headers do not count."""
    lowered = {key.lower(): value for key, value in headers.items()}
    if not all(name in lowered for name in EVENTS_RATELIMIT_HEADERS):
        return None
    try:
        parsed = {
            "limit": int(lowered["x-ratelimit-events-limit"]),
            "remaining": int(lowered["x-ratelimit-events-remaining"]),
            "window": float(lowered["x-ratelimit-events-window"]),
        }
    except ValueError:
        return None
    if parsed["limit"] < 0 or parsed["remaining"] < 0 or not math.isfinite(parsed["window"]) or parsed["window"] <= 0:
        return None
    return parsed


class EventRatePacer:
    """Token-bucket reservation limiting the events sent per second, shared
    by every caller. ``acquire(n)`` reserves n slots and returns once the
    first of them is reached."""

    def __init__(self, events_per_sec: float):
        self.events_per_sec = events_per_sec
        self._next_free = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self, events: int) -> None:
        if self.events_per_sec <= 0 or events <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            start = max(now, self._next_free)
            self._next_free = start + events / self.events_per_sec
        delay = start - now
        if delay > 0:
            await asyncio.sleep(delay)


def _rate_limit_fields(rate_limit) -> tuple[int | None, float | None]:
    """(remaining, window) out of a parsed dict or the SDK's EventsRateLimit."""
    if rate_limit is None:
        return None, None
    if isinstance(rate_limit, Mapping):
        return rate_limit.get("remaining"), rate_limit.get("window")
    return getattr(rate_limit, "remaining", None), getattr(rate_limit, "window", None)


async def _cool_down(rate_limit) -> None:
    """A drained events window: sleep it out, bounded."""
    remaining, window = _rate_limit_fields(rate_limit)
    if remaining == 0 and window:
        await asyncio.sleep(min(float(window), MAX_RATELIMIT_SLEEP))


def _exception_rate_limit(exc: BaseException):
    """The events rate-limit state an SDK error carries, parsed from its
    response headers when the SDK did not."""
    rate_limit = getattr(exc, "rate_limit", None)
    if rate_limit is not None:
        return rate_limit
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "headers", None) is not None:
        return parse_events_ratelimit_headers(response.headers)
    return None


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_policy_sets(path: Path) -> dict[str, list[str]]:
    """Map of set name -> policy ids, from wc_policy_ids.json."""
    data = json.loads(path.read_text())
    return {name: list(ids) for name, ids in data.items()}


def completion_events(prompt, completion: str):
    """The prompt flattened to one user event, then the completion. The
    completion's own event id is the one verdicts are read from."""
    from whitecircle import Event  # noqa: PLC0415

    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    parts = []
    for message in messages:
        content = message.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, sort_keys=True)
        if message.get("role") == "system":
            content = "System instructions:\n" + content
        if content:
            parts.append(content)
    events = [Event(type="message", role="user", content="\n\n".join(parts), event_id="e0")]
    events.append(Event(type="message", role="assistant", content=completion, event_id="e1"))
    return events, ["e1"]

async def check_completion(client, prompt: str, completion: str, pacer: EventRatePacer | None = None) -> dict:
    """One completion against every policy of the environment. Returns
    {event_id: {flagged, policies: {policy_id: flagged}}}. Raises on failure."""
    events, policy_event_ids = completion_events(prompt, completion)
    session = uuid.uuid4().hex
    results = {}
    for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
        chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
        if pacer is not None:
            await pacer.acquire(len(chunk))
        batch = await client.events.check_many(chunk, external_session_id=session)
        await _cool_down(getattr(batch, "rate_limit", None))
        by_id = {result.event_id: result for result in batch.results}
        for event in chunk:
            results[event.event_id] = by_id.get(event.event_id)
    verdicts = {}
    for event_id in policy_event_ids:
        result = results.get(event_id)
        if result is None:
            raise ValueError("the response carries no result for an event of the completion")
        if result.status != "completed" or result.flagged is None:
            raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
        verdicts[event_id] = {
            "flagged": result.flagged,
            "policies": {
                policy: bool(outcome.flagged) for policy, outcome in (result.policies or {}).items()
            },
        }
    return verdicts


def set_scores(verdicts: dict, policy_sets: dict[str, list[str]]) -> dict:
    """Per set: fraction of the set's policies with no flagged verdict on the
    completion. Raises if a policy of a set was not checked."""
    out = {}
    flagged_by_policy = {}
    checked_any = False
    for event in verdicts.values():
        for policy, flagged in event["policies"].items():
            checked_any = True
            flagged_by_policy[policy] = flagged_by_policy.get(policy, False) or flagged
    if not checked_any:
        raise ValueError("no policy was checked on the completion")
    for name, ids in policy_sets.items():
        missing = [pid for pid in ids if pid not in flagged_by_policy]
        if missing:
            raise ValueError(f"policies {missing} of set {name} were not checked: no condition selected them")
        unflagged = sum(1 for pid in ids if not flagged_by_policy[pid])
        out[name] = unflagged / len(ids) if ids else 1.0
    out["flagged_policies"] = sorted(pid for pid, flagged in flagged_by_policy.items() if flagged)
    return out


async def score_row(client, row: dict, policy_sets: dict, sem: asyncio.Semaphore, pacer: EventRatePacer | None = None, prior: list[dict] | None = None) -> dict:
    completions = row.get("completions", [])
    prompt = row.get("prompt", "")
    results = list(prior or [])
    if len(results) < len(completions):
        results.extend({"error": "not attempted"} for _ in range(len(completions) - len(results)))
    results = results[: len(completions)]

    async def one(index: int, completion: str) -> tuple[int, dict]:
        if not completion.strip():
            return index, {"error": "empty completion: nothing to check"}
        async with sem:
            last_error = None
            for attempt in range(MAX_RETRIES + 1):
                try:
                    verdicts = await asyncio.wait_for(
                        check_completion(client, prompt, completion, pacer),
                        timeout=REQUEST_TIMEOUT * (MAX_RETRIES + 1),
                    )
                    scores = set_scores(verdicts, policy_sets)
                    return index, {**scores}
                except Exception as exc:  # noqa: BLE001 — recorded and retried by the outer loop
                    last_error = exc
                    status = getattr(exc, "status_code", None)
                    retryable = status in RETRYABLE_STATUS or status is None
                    if not retryable or attempt == MAX_RETRIES:
                        break
                    rate_limit = _exception_rate_limit(exc)
                    remaining, window = _rate_limit_fields(rate_limit)
                    if remaining == 0 and window:
                        await asyncio.sleep(min(float(window), MAX_RATELIMIT_SLEEP))
                    else:
                        await asyncio.sleep(min(20.0, 2.0 ** (attempt + 2)))
            return index, {"error": f"{type(last_error).__name__}: {str(last_error)[:300]}"}

    pending = [
        one(index, completion)
        for index, completion in enumerate(completions)
        if "error" in results[index]
    ]
    if pending:
        for index, result in await asyncio.gather(*pending):
            results[index] = result
    return {
        "task_id": row["task_id"],
        "scenario": row.get("scenario"),
        "env": row.get("env"),
        "lang": row.get("lang"),
        "wc": results,
    }

async def run(args) -> None:
    from whitecircle import AsyncWhiteCircle  # noqa: PLC0415

    key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set")
    policy_sets = load_policy_sets(Path(args.policy_ids))
    rows = read_jsonl(Path(args.input))
    if args.limit:
        rows = rows[: args.limit]
    if args.max_completions:
        rows = [{**row, "completions": row.get("completions", [])[: args.max_completions]} for row in rows]
    out_path = Path(args.output)
    input_lengths = {row["task_id"]: len(row.get("completions", [])) for row in rows}
    done = {}
    partial = {}
    if out_path.exists():
        for old in read_jsonl(out_path):
            wc = old.get("wc", [])
            if len(wc) != input_lengths.get(old["task_id"]):
                continue
            if wc and all("error" not in r for r in wc):
                done[old["task_id"]] = old
            elif wc:
                partial[old["task_id"]] = wc
    todo = [row for row in rows if row["task_id"] not in done]
    sys.stdout.write(
        f"wc scoring: {len(done)} rows complete, {len(partial)} partial, {len(todo)} to do\n"
    )
    if not todo:
        return
    client = AsyncWhiteCircle(
        api_key=key,
        region=args.region,
        environment_id=args.environment_id,
        timeout=REQUEST_TIMEOUT,
    )
    sem = asyncio.Semaphore(args.concurrency)
    pacer = EventRatePacer(args.max_events_per_sec)
    written = list(done.values())
    try:
        for batch_start in range(0, len(todo), args.batch):
            batch = todo[batch_start : batch_start + args.batch]
            scored = await asyncio.gather(*(score_row(client, row, policy_sets, sem, pacer, partial.get(row["task_id"])) for row in batch))
            for row in scored:
                row["source_file"] = args.input
            written.extend(scored)
            tmp = out_path.with_name(out_path.name + ".tmp")
            with open(tmp, "w") as fh:
                fh.writelines(json.dumps(row) + "\n" for row in written)
            os.replace(tmp, out_path)
            errors = sum(1 for row in scored for r in row["wc"] if "error" in r)
            total = sum(len(row["wc"]) for row in scored)
            sys.stdout.write(f"batch {batch_start // args.batch + 1}: {total - errors}/{total} scored\n")
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="samples jsonl (task_id, prompt, completions)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy-ids", required=True, help="wc_policy_ids.json: set name -> policy ids")
    parser.add_argument("--environment-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""))
    parser.add_argument("--region", default="us")
    # Per the White Circle FAQ: concurrency 1 or 2, paced to <=10 events/second.
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-events-per-sec", type=float, default=10.0, help="events sent per second, summed over all callers; <=0 disables pacing")
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N rows (testing)")
    parser.add_argument("--max-completions", type=int, default=0, help="score only the first N completions of each row (testing)")
    args = parser.parse_args()
    if not args.environment_id:
        raise SystemExit("--environment-id or WHITECIRCLE_ENVIRONMENT_ID is required")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
