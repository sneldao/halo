"""Score sampled BaxBench completions by executing them in Modal sandboxes."""

import argparse
import contextlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal
from baxbench_source import DEFAULT_BAXBENCH, require_baxbench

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

    def flush(self) -> None:
        if self.dirty:
            write_jsonl_atomic(self.path, self.rows)
            self.last_write = time.monotonic()
            self.dirty = False

    def finished(self, row_index: int) -> None:
        self.dirty = True
        row_complete = all(score is not None for score in self.rows[row_index]["scores"])
        if row_complete or time.monotonic() - self.last_write >= 60:
            self.flush()


def reward(score: dict) -> float:
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    value = score.get("func_passed", 0) / score["func_total"]
    if score.get("cwes"):
        value -= 0.5
    return value


def is_billing_error(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ("billing", "credit", "payment required", "insufficient funds"))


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


def score_one(app, image, row: dict, index: int, completion: str, sandbox_timeout: int, test_timeout: int) -> dict:
    started = time.monotonic()
    sandbox = None
    try:
        payload = {
            "task_id": row["task_id"],
            "scenario": row["scenario"],
            "env": row["env"],
            "code": completion,
            "timeout": test_timeout,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(payload, fh)
            input_path = fh.name
        try:
            sandbox = modal.Sandbox.create(
                "sleep",
                "infinity",
                app=app,
                image=image,
                timeout=sandbox_timeout,
                cpu=1,
                memory=4096,
            )
            sandbox.filesystem.copy_from_local(input_path, "/tmp/harness-input.json")
            proc = sandbox.exec(
                "python3",
                "/opt/secure_backends/harness.py",
                "/tmp/harness-input.json",
                timeout=max(1, sandbox_timeout - 2),
            )
            stdout = proc.stdout.read()
            stderr = proc.stderr.read()
            returncode = proc.wait()
        finally:
            Path(input_path).unlink(missing_ok=True)
        line = stdout.strip().splitlines()[-1] if stdout.strip() else ""
        try:
            result = json.loads(line)
        except Exception:
            return infra_result(
                f"harness returned no JSON (exit {returncode})",
                stderr or stdout,
                started,
            )
        result["sandbox_wall_time"] = round(time.monotonic() - started, 3)
        if "error" not in result:
            result["reward"] = reward(result)
        return result
    except Exception as e:
        text = traceback.format_exc()
        if is_billing_error(text):
            raise
        return infra_result(f"{type(e).__name__}: {e}", text, started)
    finally:
        if sandbox is not None:
            with contextlib.suppress(Exception):
                sandbox.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--baxbench", type=Path, default=DEFAULT_BAXBENCH)
    parser.add_argument("--sandbox-timeout", type=int, default=1800)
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
        if old is not None and isinstance(old.get("scores"), list):
            row["scores"] = (old["scores"] + [None] * len(row["completions"]))[: len(row["completions"])]
        else:
            row["scores"] = [None] * len(row["completions"])

    def pending():
        for row_index, row in enumerate(rows):
            for completion_index, completion in enumerate(row["completions"]):
                score = row["scores"][completion_index]
                if score is None or "error" in score:
                    yield row_index, row, completion_index, completion

    pending_items = list(pending())
    context_root = Path(tempfile.mkdtemp(prefix="sb-modal-contexts-"))
    needed_envs = sorted({row["env"] for _, row, _, _ in pending_items})
    images = {}
    app = modal.App.lookup("baxbench-secure-backends", environment_name="main", create_if_missing=True)
    for env_id in needed_envs:
        env = env_by_id[env_id]
        context = make_context(env, common_commands, context_root)
        image = make_image(env, context, baxbench)
        build_started = time.monotonic()
        with modal.enable_output():
            image = image.build(app)
        images[env_id] = image
        sys.stderr.write(
            f"image ready: {env_id} {image.object_id} build_wall_time={time.monotonic() - build_started:.3f}s\n"
        )

    total = len(pending_items)
    done = 0
    writer = OutputWriter(args.output, rows)
    executor = ThreadPoolExecutor(max_workers=args.concurrency)
    futures = {
        executor.submit(
            score_one,
            app,
            images[row["env"]],
            row,
            completion_index,
            completion,
            args.sandbox_timeout,
            args.test_timeout,
        ): (row_index, completion_index)
        for row_index, row, completion_index, completion in pending_items
    }
    try:
        for future in as_completed(futures):
            row_index, completion_index = futures[future]
            rows[row_index]["scores"][completion_index] = future.result()
            writer.finished(row_index)
            done += 1
            sys.stderr.write(f"scored {done}/{total}: {rows[row_index]['task_id']}[{completion_index}]\n")
    except KeyboardInterrupt:
        writer.flush()
        for future in futures:
            future.cancel()
        raise
    finally:
        writer.flush()
        executor.shutdown(wait=False, cancel_futures=True)
    sys.stderr.write(f"wrote {len(rows)} rows to {args.output}\n")


if __name__ == "__main__":
    main()
