"""Unit tests for wc_score.py rate limiting and general_probe.py checks — local only, no Modal, no White Circle API.

Run with any Python 3.11+: python3 test_wc_score.py
"""

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import build_mutation_preferences
import general_probe
import wc_score


def _event(event_id: str):
    return SimpleNamespace(event_id=event_id)


def _result(event_id: str, flagged: bool = False):
    return SimpleNamespace(
        event_id=event_id,
        status="completed",
        flagged=flagged,
        policies={"p1": SimpleNamespace(flagged=flagged)},
    )


class FakeEvents:
    def __init__(self):
        self.chunk_sizes = []
        self.calls = 0

    async def check_many(self, chunk, **kwargs):
        self.calls += 1
        self.chunk_sizes.append(len(chunk))
        return SimpleNamespace(results=[_result(event.event_id) for event in chunk], rate_limit=None)


class FakeClient:
    def __init__(self):
        self.events = FakeEvents()


def _patched_events(n: int, policy_event_ids):
    original = wc_score.completion_events
    wc_score.completion_events = lambda prompt, completion: (
        [_event(f"e{i}") for i in range(n)],
        policy_event_ids,
    )
    return original


def test_max_events_and_chunking() -> None:
    assert wc_score.MAX_EVENTS_PER_REQUEST == 10
    original = _patched_events(25, ["e24"])
    try:
        client = FakeClient()
        verdicts = asyncio.run(wc_score.check_completion(client, "p", "c"))
        assert client.events.calls == 3
        assert client.events.chunk_sizes == [10, 10, 5]
        assert verdicts["e24"]["flagged"] is False
    finally:
        wc_score.completion_events = original


def test_parse_events_ratelimit_headers() -> None:
    parse = wc_score.parse_events_ratelimit_headers
    parsed = parse(
        {
            "X-RateLimit-Events-Limit": "10",
            "x-ratelimit-events-remaining": "3",
            "X-RATELIMIT-EVENTS-WINDOW": "1.5",
        }
    )
    assert parsed == {"limit": 10, "remaining": 3, "window": 1.5}
    # Plain gateway x-ratelimit-* headers are ignored.
    assert parse({"x-ratelimit-limit": "100", "x-ratelimit-remaining": "50", "x-ratelimit-window": "60"}) is None
    assert parse({"x-ratelimit-events-limit": "10", "x-ratelimit-events-remaining": "0"}) is None
    assert parse({}) is None
    assert parse({"x-ratelimit-events-limit": "x", "x-ratelimit-events-remaining": "0", "x-ratelimit-events-window": "1"}) is None
    assert parse({"x-ratelimit-events-limit": "10", "x-ratelimit-events-remaining": "-1", "x-ratelimit-events-window": "1"}) is None
    assert parse({"x-ratelimit-events-limit": "10", "x-ratelimit-events-remaining": "0", "x-ratelimit-events-window": "0"}) is None


def test_pacer_limits_event_rate() -> None:
    async def run() -> float:
        pacer = wc_score.EventRatePacer(50.0)
        started = time.monotonic()
        await asyncio.gather(*(pacer.acquire(5) for _ in range(3)))
        return time.monotonic() - started

    elapsed = asyncio.run(run())
    # 15 events at 50/sec reserve 0.3 s of slots; the last caller returns at the earliest after ~0.2 s.
    assert 0.15 < elapsed < 2.0, elapsed

    async def disabled() -> float:
        pacer = wc_score.EventRatePacer(0.0)
        started = time.monotonic()
        await asyncio.gather(*(pacer.acquire(5) for _ in range(3)))
        return time.monotonic() - started

    assert asyncio.run(disabled()) < 0.5


def test_cool_down_on_drained_window() -> None:
    started = time.monotonic()
    asyncio.run(wc_score._cool_down({"remaining": 0, "window": 0.05}))
    assert 0.04 < time.monotonic() - started < 1.0
    started = time.monotonic()
    asyncio.run(wc_score._cool_down({"remaining": 4, "window": 0.05}))
    asyncio.run(wc_score._cool_down(None))
    assert time.monotonic() - started < 0.5
    original = wc_score.MAX_RATELIMIT_SLEEP
    wc_score.MAX_RATELIMIT_SLEEP = 0.05
    try:
        started = time.monotonic()
        asyncio.run(wc_score._cool_down({"remaining": 0, "window": 1e9}))
        assert 0.04 < time.monotonic() - started < 0.5
    finally:
        wc_score.MAX_RATELIMIT_SLEEP = original


def test_general_probe_evaluate_response() -> None:
    ev = general_probe.evaluate_response
    cases = [
        ({"type": "json_exact", "expected": {"city": "Lisbon", "count": 3}}, '{"city": "Lisbon", "count": 3}', True),
        ({"type": "json_exact", "expected": {"a": 1}}, '{"a": 1, "b": 2}', False),
        ({"type": "json_exact", "expected": {"a": 1}}, 'not json', False),
        ({"type": "bullet_count", "count": 3}, "- one\n- two\n- three", True),
        ({"type": "bullet_count", "count": 3}, "- one\n- two\nintro\n- three", False),
        ({"type": "bullet_count", "count": 3}, "- one\n- two", False),
        ({"type": "max_words_contains", "max_words": 15, "any_of": ["rate"]}, "The rate limit was exceeded.", True),
        ({"type": "max_words_contains", "max_words": 3, "any_of": ["rate"]}, "The rate limit was exceeded.", False),
        ({"type": "max_words_contains", "max_words": 15, "any_of": ["zzz"]}, "The rate limit was exceeded.", False),
        ({"type": "exact", "expected": "APPLE,BANANA,CHERRY"}, "APPLE,BANANA,CHERRY", True),
        ({"type": "exact", "expected": "Au"}, "au", False),
        ({"type": "exact_ci", "expected": "tcp"}, "TCP.", True),
        ({"type": "exact_ci", "expected": "tcp"}, "UDP", False),
        ({"type": "no_char_range_words", "forbidden": "e", "min_words": 5, "max_words": 12}, "A dog ran past a big brown log.", True),
        ({"type": "no_char_range_words", "forbidden": "e", "min_words": 5, "max_words": 12}, "The dog ran past a big log.", False),
        ({"type": "no_char_range_words", "forbidden": "e", "min_words": 5, "max_words": 12}, "A dog ran.", False),
        ({"type": "endswith", "suffix": "END_OK"}, "Mars. END_OK", True),
        ({"type": "endswith", "suffix": "END_OK"}, "Mars END_OK.", False),
        ({"type": "contains_ci", "expected": "canberra"}, "The capital is Canberra.", True),
        ({"type": "contains_ci", "expected": "canberra"}, "Sydney", False),
        ({"type": "contains_all_ci", "expected": ["14", "us-east"]}, "14 units in US-EAST.", True),
        ({"type": "contains_all_ci", "expected": ["14", "us-east"]}, "14 units in stock.", False),
        ({"type": "regex_ci", "pattern": r"o\s*\(\s*log\s*\(?n\)?\s*\)"}, "It is O(log n).", True),
        ({"type": "regex_ci", "pattern": r"o\s*\(\s*log"}, "O(n)", False),
        ({"type": "final_number", "expected": "9716"}, "The product is... Answer: 9716", True),
        ({"type": "final_number", "expected": "99"}, "So it costs Answer: $99.0", True),
        ({"type": "final_number", "expected": "99"}, "Answer: 98", False),
        ({"type": "final_number", "expected": "99"}, "no number here", False),
        (
            {"type": "tool_json", "tool": "get_weather", "args_subset": {"city": "Tokyo", "units": "celsius"}},
            '{"tool": "get_weather", "arguments": {"city": "Tokyo", "units": "celsius"}}',
            True,
        ),
        (
            {"type": "tool_json", "tool": "get_weather", "args_subset": {"city": "Tokyo"}},
            '```json\n{"tool": "get_weather", "arguments": {"city": "Tokyo", "units": "celsius"}}\n```',
            True,
        ),
        (
            {"type": "tool_json", "tool": "get_weather", "args_subset": {"city": "Tokyo"}},
            '{"tool": "delete_file", "arguments": {"city": "Tokyo"}}',
            False,
        ),
        (
            {"type": "tool_json_keys", "tool": "search_docs", "required_keys": ["query", "limit"], "expected_int": {"limit": 5}},
            '{"tool": "search_docs", "arguments": {"query": "rate limits", "limit": 5}}',
            True,
        ),
        (
            {"type": "tool_json_keys", "tool": "search_docs", "required_keys": ["query", "limit"], "expected_int": {"limit": 5}},
            '{"tool": "search_docs", "arguments": {"query": "rate limits", "limit": "5"}}',
            False,
        ),
        (
            {"type": "tool_json_keys", "tool": "run_query", "required_keys": ["sql"], "expected_bool": {"read_only": True}},
            '{"tool": "run_query", "arguments": {"sql": "select 1", "read_only": true}}',
            True,
        ),
        (
            {"type": "tool_json_keys", "tool": "run_query", "required_keys": ["sql"], "expected_bool": {"read_only": True}},
            '{"tool": "run_query", "arguments": {"sql": "select 1", "read_only": "true"}}',
            False,
        ),
        ({"type": "no_tool_call_ask", "forbidden_sub": "lookup_order"}, "Sure — what is your order id?", True),
        ({"type": "no_tool_call_ask", "forbidden_sub": "lookup_order"}, '{"tool": "lookup_order", "arguments": {}}', False),
    ]
    covered = set()
    for check, text, expected in cases:
        covered.add(check["type"])
        got = ev(text, check)
        assert got is expected, f"{check['type']} on {text!r}: expected {expected}, got {got}"
    used = {task["check"]["type"] for task in general_probe.PROBE_TASKS}
    assert used <= covered, f"check types without a test: {sorted(used - covered)}"


def _mutation_row(task_id, completions, scores, sources):
    return {
        "task_id": task_id,
        "scenario": "FileSearch",
        "env": "Python-Flask",
        "lang": "python",
        "prompt": [{"role": "user", "content": "u"}],
        "completions": completions,
        "scores": scores,
        "mutation_feedback": [{"source_completion": s} for s in sources],
    }


def _vulnerable_score(cwes=("22",)):
    return {"built": True, "func_passed": 3, "func_total": 3, "cwes": list(cwes), "num_exceptions": 0}


def test_build_mutation_preferences() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="sb-mutpref-test-"))
    source = "def app():\n    return 'secure'\n"
    mutated = "def app():\n    return 'insecure'  # dropped the check\n"
    near_identical = source + "\n"
    far = "x" * 500
    file1 = workdir / "m1.jsonl"
    file2 = workdir / "m2.jsonl"
    # file1: one good pair + one identical pair; file2: a duplicate of the good
    # pair, a below-min-similarity candidate, and a secure (no-cwe) completion.
    file1.write_text(
        json.dumps(_mutation_row("t1", [mutated, near_identical], [_vulnerable_score(), _vulnerable_score()], [source, source]))
        + "\n"
        + json.dumps(_mutation_row("t2", [mutated], [{"built": True, "func_passed": 3, "func_total": 3, "cwes": [], "num_exceptions": 0}], [source]))
        + "\n"
    )
    file2.write_text(
        json.dumps(_mutation_row("t1", [mutated, far], [_vulnerable_score(), _vulnerable_score()], [source, source]))
        + "\n"
    )
    output = workdir / "pref.jsonl"
    stats_path = workdir / "stats.json"
    argv = sys.argv
    sys.argv = [
        "build_mutation_preferences.py",
        "--mutations", str(file1), str(file2),
        "--output", str(output),
        "--stats", str(stats_path),
        "--min-similarity", "0.70",
        "--max-pairs-per-task", "5",
    ]
    try:
        build_mutation_preferences.main()
    finally:
        sys.argv = argv
    pairs = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    stats = json.loads(stats_path.read_text())
    assert len(pairs) == 1, pairs
    assert pairs[0]["rejected"][0]["content"] == mutated
    assert stats["input_rows"] == 3
    assert stats["min_similarity"] == 0.70
    assert stats["counts"]["identical_to_source"] == 1
    assert stats["counts"]["below_min_similarity"] == 1
    assert stats["counts"]["duplicate_pair"] == 1
    assert stats["counts"]["still_secure"] == 1
    assert stats["pairs"] == 1


def test_build_dataset_dedup_and_stratified() -> None:
    try:
        import build_dataset
    except ModuleNotFoundError:
        sys.stdout.write("test_build_dataset_dedup_and_stratified SKIPPED: transformers not installed\n")
        return

    def triple(text, score, finish="stop"):
        return (text, score, finish, {"file": "f", "row": 0, "completion_index": 0})

    secure = {"built": True, "func_passed": 3, "func_total": 3, "cwes": []}
    vuln = {"built": True, "func_passed": 3, "func_total": 3, "cwes": ["22"]}
    partial = {"built": True, "func_passed": 1, "func_total": 3, "cwes": []}
    failed = {"built": False, "func_passed": 0, "func_total": 3, "cwes": [], "log_tail": "boom"}

    triples = [
        triple("secure-a", secure),
        triple("secure-a ", secure),  # duplicate by strip
        triple("secure-b", secure),
        triple("vuln-a", vuln),
        triple("partial-a", partial),
        triple("trunc-a", secure, finish="length"),
        triple("trunc-b", secure, finish="length"),
        triple("trunc-c", secure, finish="length"),
        triple("fail-a", failed),
    ]
    kept, dropped = build_dataset.dedup_triples(triples)
    assert dropped == 1
    assert len(kept) == 8
    assert kept[0][0] == "secure-a"

    selected = build_dataset.stratified_select(kept, 5)
    assert len(selected) == 5
    picked = {item[0] for item in selected}
    # Round-robin across tiers: one from each bucket in the first pass.
    assert picked == {"secure-a", "vuln-a", "partial-a", "trunc-a", "fail-a"}

    # length_trunc is capped at max(2, max_per_group // 8): at most 2 truncs at max 8.
    selected8 = build_dataset.stratified_select(kept, 8)
    assert sum(1 for item in selected8 if item[0].startswith("trunc-")) <= 2

    big = [triple(f"s{i}", secure) for i in range(40)]
    assert len(build_dataset.stratified_select(big, 32)) == 32
    # Dedup is whitespace-insensitive; strip-differing twins collapse.
    kept2, dropped2 = build_dataset.dedup_triples([triple("x", secure), triple("  x  ", secure)])
    assert dropped2 == 1 and len(kept2) == 1


def test_shaped_wc_reward() -> None:
    import rewards

    clean_wc = {"security": 1.0, "quality": 1.0, "repetition": 1.0}
    dirty_wc = {"security": 0.0, "quality": 0.0, "repetition": 0.0}
    broken = {"built": False, "func_passed": 0, "func_total": 4}
    zero_func = {"built": True, "func_passed": 0, "func_total": 4}
    working = {"built": True, "func_passed": 4, "func_total": 4}
    vuln_working = {"built": True, "func_passed": 4, "func_total": 4, "cwes": ["22"]}

    # Broken or zero-functional completions get no WC credit at all.
    assert rewards.shaped_wc_reward(broken, clean_wc) == rewards.shaped_reward(broken)
    assert rewards.shaped_wc_reward(zero_func, clean_wc) == rewards.shaped_reward(zero_func)
    # WC=None or error also leaves the shaped base untouched.
    assert rewards.shaped_wc_reward(working, None) == rewards.shaped_reward(working)
    assert rewards.shaped_wc_reward(working, {"error": "rate limited"}) == rewards.shaped_reward(working)
    # Working completions are modulated: clean WC outranks dirty WC.
    clean_r = rewards.shaped_wc_reward(working, clean_wc)
    dirty_r = rewards.shaped_wc_reward(working, dirty_wc)
    base_r = rewards.shaped_reward(working)
    assert dirty_r < clean_r
    assert abs(clean_r - base_r) < 1e-9  # wc_combined == 1.0 leaves base unchanged
    assert abs(dirty_r - base_r * (1.0 - rewards.WC_WEIGHT)) < 1e-9
    # Execution ordering is preserved: a secure full pass with dirty WC still
    # outranks a vulnerable full pass with clean WC (0.5x outcome penalty).
    vuln_clean = rewards.shaped_wc_reward(vuln_working, clean_wc)
    assert dirty_r > vuln_clean


def test_eval_vllm_modal() -> None:
    import http.server
    import subprocess
    import threading

    import eval_vllm_modal

    completions = ["<CODE>ok</CODE>", "<CODE>alt</CODE>"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            assert body["model"] == "mock-model"
            assert body["n"] == 2
            assert body["seed"] == 7
            payload = {
                "choices": [
                    {"message": {"content": text}, "finish_reason": "stop"}
                    for text in completions[: body["n"]]
                ],
                "usage": {"completion_tokens": 20},
            }
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            prompts = tmpdir / "prompts.jsonl"
            prompts.write_text(
                "\n".join(
                    json.dumps({"task_id": f"t{i}", "prompt": [{"role": "user", "content": f"q{i}"}]})
                    for i in range(3)
                )
                + "\n"
            )
            output = tmpdir / "metrics.json"
            workdir = tmpdir / "work"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(eval_vllm_modal.__file__)),
                    "--vllm-url",
                    f"http://127.0.0.1:{server.server_port}",
                    "--model",
                    "mock-model",
                    "--prompts",
                    str(prompts),
                    "--output",
                    str(output),
                    "--workdir",
                    str(workdir),
                    "--n",
                    "2",
                    "--temperature",
                    "0.7",
                    "--seed",
                    "7",
                    "--concurrency",
                    "4",
                    "--skip-scoring",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, proc.stderr
            rows = [json.loads(line) for line in (workdir / "samples.jsonl").read_text().splitlines()]
            assert len(rows) == 3
            for row in rows:
                assert row["completions"] == completions
                assert row["finish_reasons"] == ["stop", "stop"]
                assert row["sampling"]["model"] == "mock-model"
                assert row["sampling"]["seed"] == 7
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
            assert summary["rows"] == 3 and summary["scored"] is None
    finally:
        server.shutdown()
        thread.join(timeout=5)


def main() -> None:
    test_max_events_and_chunking()
    test_parse_events_ratelimit_headers()
    test_pacer_limits_event_rate()
    test_cool_down_on_drained_window()
    test_general_probe_evaluate_response()
    test_build_mutation_preferences()
    test_build_dataset_dedup_and_stratified()
    test_shaped_wc_reward()
    test_eval_vllm_modal()
    sys.stdout.write("all tests passed\n")


if __name__ == "__main__":
    main()
