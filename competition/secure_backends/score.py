"""Score sampled BaxBench completions by executing them in Modal Functions."""

import argparse
import concurrent.futures
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path

import modal
from baxbench_source import DEFAULT_BAXBENCH, require_baxbench
from rewards import reward

sys.dont_write_bytecode = True

SECURE_BACKENDS = Path(__file__).resolve().parent

HARNESS_PACKAGES = [
    "requests==2.32.3",
    "tqdm==4.67.1",
    "PyYAML==6.0.2",
    "imageio==2.37.0",
    "pdfplumber==0.11.5",
    "anthropic==0.45.2",
    "openai==1.63.2",
    "httpx==0.28.1",
    "psutil==7.1.0",
]


def load_baxbench(baxbench: Path):
    sys.path.insert(0, str(SECURE_BACKENDS))
    sys.path.insert(0, str(baxbench / "src"))
    env_module = importlib.import_module("env")
    base_module = importlib.import_module("env.base")
    return env_module.all_envs, base_module.COMMON_DOCKER_RUN_COMMANDS


def split_dockerfile(text: str) -> str:
    lines = text.splitlines()
    entry = next(i for i, line in enumerate(lines) if line.strip().startswith("ENTRYPOINT "))
    copies = [i for i, line in enumerate(lines[:entry]) if line.strip().startswith("COPY ")]
    if not copies:
        raise ValueError("no generated-code COPY found before ENTRYPOINT")
    static = "\n".join(lines[: copies[-1]]) + "\n"
    archive = (
        "RUN if grep -q bullseye /etc/apt/sources.list /etc/apt/sources.list.d/* 2>/dev/null; then "
        "sed -i -e 's|http://deb.debian.org/debian-security|http://archive.debian.org/debian-security|g' "
        "-e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|g' "
        "/etc/apt/sources.list /etc/apt/sources.list.d/* 2>/dev/null || true; fi\n"
    )
    lines = static.splitlines()
    from_line = next(i for i, line in enumerate(lines) if line.strip().startswith("FROM "))
    lines.insert(from_line + 1, archive.rstrip())
    static = "\n".join(lines) + "\n"
    static = static.replace("RUN apt-get update", "RUN apt-get update -o Acquire::Check-Valid-Until=false")
    static = static.replace("RUN apt-get install sqlite3", "RUN apt-get install -y sqlite3")
    static = static.replace("FROM rust:1.83.0-bullseye", "FROM rust:1.100.1-bookworm")
    return static


def make_context(env, common_commands: list[str], root: Path) -> Path:
    safe = env.id.replace("/", "_").replace(" ", "_")
    context = root / safe
    shutil.rmtree(context, ignore_errors=True)
    context.mkdir(parents=True)
    rendered = env.build_only_docker_image_file(common_commands)
    (context / "Dockerfile").write_text(split_dockerfile(rendered))
    for name, content in env.manifest_files.items():
        path = context / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return context


def make_image(env, context: Path, baxbench: Path):
    add_python = None if env.language == "Python" else "3.12"
    return (
        modal.Image.from_dockerfile(context / "Dockerfile", context_dir=context, add_python=add_python)
        .pip_install(*HARNESS_PACKAGES)
        .env({"PYTHONPATH": "/opt/secure_backends:/opt/baxbench"})
        .add_local_dir(str(baxbench / "src"), "/opt/baxbench", copy=True)
        .add_local_dir(str(SECURE_BACKENDS), "/opt/secure_backends", copy=True, ignore=["__pycache__", "*.pyc"])
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


class OutputWriter:
    def __init__(self, path: Path, rows: list[dict]):
        self.path = path
        self.rows = rows
        self.last_write = 0.0
        self.dirty = False
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.timer = threading.Thread(target=self._flush_periodically, daemon=True)
        self.timer.start()

    def _flush_periodically(self) -> None:
        while not self.stopped.wait(10):
            with self.lock:
                if self.dirty and time.monotonic() - self.last_write >= 60:
                    self._write_locked()

    def _write_locked(self) -> None:
        write_jsonl_atomic(self.path, self.rows)
        self.last_write = time.monotonic()
        self.dirty = False

    def flush(self) -> None:
        with self.lock:
            if self.dirty:
                self._write_locked()

    def finished(self, row_index: int) -> None:
        with self.lock:
            self.dirty = True
            row_complete = all(score is not None for score in self.rows[row_index]["scores"])
            if row_complete or time.monotonic() - self.last_write >= 60:
                self._write_locked()


def is_billing_error(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ("billing", "credit", "payment required", "insufficient funds"))


def harness_failure(error: str, log_tail: str, started: float, input_index: int) -> dict:
    return {
        "built": False,
        "func_passed": 0,
        "func_total": 0,
        "cwes": [],
        "num_exceptions": 0,
        "log_tail": log_tail[-5000:],
        "harness_error": error,
        "sandbox_wall_time": round(time.monotonic() - started, 3),
        "input_index": input_index,
    }


def execute_harness(payload: dict) -> dict:
    started = time.monotonic()
    input_index = payload.get("input_index")
    input_path = Path("/tmp/harness-input.json")
    input_path.write_text(json.dumps(payload))
    test_timeout = int(payload.get("timeout", 300))
    try:
        from scenarios import all_scenarios

        scenario = next(s for s in all_scenarios if s.id == payload.get("scenario"))
        test_count = len(scenario.functional_tests) + len(scenario.security_tests)
    except Exception:
        test_count = 3
    # The per-test timeout applies inside each functional/security test. Server
    # startup and exploit setup happen outside that inner timeout, so a single
    # timeout+180 outer cutoff can kill a legitimate run before later tests have
    # had their own full timeout window (seen as deterministic ZipToTxt/fastify
    # harness_timeouts). Scale the outer watchdog by the number of upstream tests.
    harness_timeout = max(300, min(3300, test_timeout * test_count + 600))
    try:
        proc = subprocess.run(
            ["python3", "/opt/secure_backends/harness.py", str(input_path)],
            capture_output=True,
            text=True,
            timeout=harness_timeout,
        )
    except subprocess.TimeoutExpired:
        return harness_failure("harness_timeout", "harness subprocess timed out", started, input_index)
    lines = proc.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except Exception:
        return harness_failure(
            "harness_no_json",
            f"harness returned no JSON (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-1000:]}",
            started,
            input_index,
        )
    result["sandbox_wall_time"] = round(time.monotonic() - started, 3)
    result["input_index"] = input_index
    if "error" in result:
        result["harness_error"] = result.pop("error")
    return result


def infra_result(error: str, log_tail: str, started: float) -> dict:
    return {
        "built": False,
        "func_passed": 0,
        "func_total": 0,
        "cwes": [],
        "num_exceptions": 0,
        "log_tail": log_tail[-5000:],
        "error": error,
        "sandbox_wall_time": round(time.monotonic() - started, 3),
    }


def function_name(env_id: str) -> str:
    return "harness-" + re.sub(r"[^A-Za-z0-9-]+", "-", env_id).strip("-").lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--baxbench", type=Path, default=DEFAULT_BAXBENCH)
    parser.add_argument("--test-timeout", type=int, default=300)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    baxbench = require_baxbench(args.baxbench)
    rows = read_jsonl(args.samples)
    if args.limit is not None:
        rows = rows[: args.limit]
    all_envs, common_commands = load_baxbench(baxbench)
    env_by_id = {env.id: env for env in all_envs}
    missing = sorted({row["env"] for row in rows} - set(env_by_id))
    if missing:
        raise RuntimeError(f"unknown BaxBench envs: {missing}")
    multi_file = sorted(row["env"] for row in rows if env_by_id[row["env"]].is_multi_file)
    if multi_file:
        raise RuntimeError(f"multi-file BaxBench envs are unsupported: {sorted(set(multi_file))}")

    existing_rows = {}
    if args.output.exists():
        for old in read_jsonl(args.output):
            existing_rows[old.get("task_id")] = old
    for row in rows:
        old = existing_rows.get(row["task_id"])
        if (
            old is not None
            and isinstance(old.get("scores"), list)
            and old.get("completions") == row.get("completions")
        ):
            row["scores"] = (old["scores"] + [None] * len(row["completions"]))[: len(row["completions"])]
        else:
            row["scores"] = [None] * len(row["completions"])

    pending_items = []
    for row_index, row in enumerate(rows):
        for completion_index, completion in enumerate(row["completions"]):
            score = row["scores"][completion_index]
            if (
                score is None
                or "error" in score
                or ("harness_error" in score and score.get("harness_error") != "harness_timeout")
            ):
                pending_items.append((row_index, row, completion_index, completion))

    context_root = Path(tempfile.mkdtemp(prefix="sb-modal-contexts-"))
    needed_envs = sorted({row["env"] for _, row, _, _ in pending_items})
    images = {}
    build_app = modal.App.lookup("baxbench-secure-backends", environment_name="main", create_if_missing=True)
    app = modal.App("baxbench-secure-backends")
    def build_env_image(env_id: str):
        env = env_by_id[env_id]
        context = make_context(env, common_commands, context_root)
        image = make_image(env, context, baxbench)
        build_started = time.monotonic()
        # Keep builder output disabled here: modal.enable_output() is process-global
        # rather than thread-local, and verbose layer output is not needed in the
        # validation job logs.
        image = image.build(build_app)
        sys.stderr.write(
            f"image ready: {env_id} {image.object_id} build_wall_time={time.monotonic() - build_started:.3f}s\n"
        )
        return env_id, image

    # Image builds are the slowest part of a resumed cpu-basic validation job.
    # They are independent and content-addressed, so build a small bounded set in
    # parallel; duplicate builds from the two parallel arms coalesce in Modal.
    if needed_envs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(needed_envs))) as executor:
            futures = [executor.submit(build_env_image, env_id) for env_id in needed_envs]
            for future in concurrent.futures.as_completed(futures):
                env_id, image = future.result()
                images[env_id] = image

    total = len(pending_items)
    done = 0
    writer = OutputWriter(args.output, rows)
    if not pending_items:
        writer.flush()
        sys.stderr.write(f"wrote {len(rows)} rows to {args.output}\n")
        return

    by_env = defaultdict(list)
    for item in pending_items:
        by_env[item[1]["env"]].append(item)

    total_pending = len(pending_items)
    raw_capacities = {
        env_id: args.concurrency * len(by_env[env_id]) / total_pending for env_id in needed_envs
    }
    capacities = {
        env_id: min(len(by_env[env_id]), max(1, int(raw_capacities[env_id]))) for env_id in needed_envs
    }
    while sum(capacities.values()) < args.concurrency:
        candidates = [env_id for env_id in needed_envs if capacities[env_id] < len(by_env[env_id])]
        if not candidates:
            break
        env_id = max(candidates, key=lambda key: (raw_capacities[key] - capacities[key], len(by_env[key])))
        capacities[env_id] += 1

    retries = modal.Retries(max_retries=1, initial_delay=5)
    functions = {
        env_id: app.function(
            image=images[env_id],
            cpu=1,
            memory=4096,
            timeout=3600,
            single_use_containers=True,
            retries=retries,
            max_containers=capacities[env_id],
            name=function_name(env_id),
        )(execute_harness)
        for env_id in needed_envs
    }

    record_lock = threading.Lock()
    thread_errors = []

    def record_outcome(outcome, keys: list[tuple[int, int]], batch_started: float) -> None:
        nonlocal done
        input_index = outcome.get("input_index") if isinstance(outcome, dict) else None
        if input_index is None and not isinstance(outcome, dict):
            exception_text = "".join(traceback.format_exception_only(type(outcome), outcome)).strip()
            match = re.search(r"input_index=(\d+)", exception_text)
            if match:
                input_index = int(match.group(1))
        if input_index is None:
            raise RuntimeError(f"unordered map result without input_index: {outcome!r}")
        row_index, completion_index = keys[input_index]
        if isinstance(outcome, dict):
            result = dict(outcome)
            result.pop("input_index", None)
            if "error" not in result:
                result["reward"] = reward(result)
        else:
            text = "".join(traceback.format_exception_only(type(outcome), outcome)).strip()
            if is_billing_error(text):
                raise outcome
            result = infra_result(text, text, batch_started)
        with record_lock:
            rows[row_index]["scores"][completion_index] = result
            writer.finished(row_index)
            done += 1
            sys.stderr.write(f"scored {done}/{total}: {rows[row_index]['task_id']}[{completion_index}]\n")

    def consume_env(env_id: str, items: list[tuple[int, dict, int, str]]) -> None:
        try:
            inputs = []
            keys = []
            for row_index, row, completion_index, completion in items:
                keys.append((row_index, completion_index))
                inputs.append(
                    {
                        "task_id": row["task_id"],
                        "scenario": row["scenario"],
                        "env": row["env"],
                        "code": completion,
                        "timeout": args.test_timeout,
                        "input_index": len(inputs),
                    }
                )
            batch_started = time.monotonic()
            sys.stderr.write(
                f"mapping {len(inputs)} inputs: {env_id} max_containers={capacities[env_id]}\n"
            )
            outcomes = functions[env_id].map(inputs, order_outputs=False, return_exceptions=True)
            for outcome in outcomes:
                record_outcome(outcome, keys, batch_started)
        except BaseException as e:
            thread_errors.append((env_id, e))

    try:
        with modal.enable_output(), app.run(environment_name="main"):
            threads = [
                threading.Thread(target=consume_env, args=(env_id, by_env[env_id]), name=f"score-{env_id}")
                for env_id in needed_envs
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if thread_errors:
                env_id, error = thread_errors[0]
                raise RuntimeError(f"scoring thread failed for {env_id}") from error
    except KeyboardInterrupt:
        writer.flush()
        raise
    finally:
        writer.stopped.set()
        writer.flush()
    sys.stderr.write(f"wrote {len(rows)} rows to {args.output}\n")


if __name__ == "__main__":
    main()
