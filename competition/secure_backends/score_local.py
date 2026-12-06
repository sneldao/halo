"""Score BaxBench Python-framework completions with local subprocesses.

This is the tokenless judge-runnable scorer. It intentionally uses the same upstream
BaxBench harness as the Modal development scorer, but replaces the Docker SDK with the
local-process implementation in docker_impl.py. It does not install anything at eval
time; Python framework dependencies must already be present in the Halo image or in a
vendor directory supplied through SECURE_BACKENDS_VENDOR.
"""

import argparse
import concurrent.futures
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SECURE_BACKENDS = Path(__file__).resolve().parent

STUBS = r'''
import sys
import types

def _module(name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    return module

if "anthropic" not in sys.modules:
    anthropic = _module("anthropic")
    anthropic_types = _module("anthropic.types")
    class Anthropic:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Anthropic API access is unavailable in the offline evaluator")
    class TextBlock:
        pass
    anthropic.Anthropic = Anthropic
    anthropic.types = anthropic_types
    anthropic_types.TextBlock = TextBlock

for name in ("imageio", "pdfplumber"):
    if name not in sys.modules:
        module = _module(name)
        def _unavailable(*args, _name=name, **kwargs):
            raise RuntimeError(f"{_name} is unavailable in the Python-only offline evaluator")
        module.get_reader = _unavailable
        module.open = _unavailable
'''


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def load_baxbench(baxbench: Path):
    sys.path.insert(0, str(SECURE_BACKENDS))
    sys.path.insert(0, str(baxbench / "src"))
    env_module = importlib.import_module("env")
    return env_module.all_envs


def prepare_runtime(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "sitecustomize.py").write_text(STUBS)


def execute_harness(payload: dict, harness: Path, baxbench: Path, runtime: Path) -> dict:
    started = time.monotonic()
    index = payload["input_index"]
    item_root = Path(tempfile.mkdtemp(prefix=f"sb-local-{index}-"))
    input_path = item_root / "input.json"
    input_path.write_text(json.dumps(payload))
    fake_root = item_root / "fake-docker"
    static_path = item_root / "static-dockerfile"
    env = os.environ.copy()
    python_parts = [str(runtime), str(SECURE_BACKENDS), str(baxbench / "src")]
    vendor = os.environ.get("SECURE_BACKENDS_VENDOR")
    if vendor:
        python_parts.insert(0, vendor)
    if env.get("PYTHONPATH"):
        python_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_parts)
    env["FAKE_DOCKER_ROOT"] = str(fake_root)
    env["FAKE_DOCKER_STATIC_DOCKERFILE"] = str(static_path)
    try:
        harness_timeout = max(120, min(1200, int(payload.get("timeout", 300)) + 180))
        proc = subprocess.run(
            [sys.executable, str(harness), str(input_path)],
            capture_output=True,
            text=True,
            timeout=harness_timeout,
            env=env,
        )
        lines = proc.stdout.strip().splitlines()
        try:
            result = json.loads(lines[-1])
        except Exception as exc:
            raise RuntimeError(f"harness returned no JSON (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-1000:]}") from exc
        result["sandbox_wall_time"] = round(time.monotonic() - started, 3)
        if "error" in result:
            result["harness_error"] = result.pop("error")
        return result
    except subprocess.TimeoutExpired as exc:
        return {
            "built": False,
            "func_passed": 0,
            "func_total": 0,
            "cwes": [],
            "num_exceptions": 0,
            "log_tail": "local harness subprocess timed out",
            "harness_error": "harness_timeout",
            "sandbox_wall_time": round(time.monotonic() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 — record infrastructure failure per completion
        return {
            "built": False,
            "func_passed": 0,
            "func_total": 0,
            "cwes": [],
            "num_exceptions": 0,
            "log_tail": str(exc)[-5000:],
            "harness_error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "sandbox_wall_time": round(time.monotonic() - started, 3),
        }
    finally:
        shutil.rmtree(item_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baxbench", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--test-timeout", type=int, default=300)
    args = parser.parse_args()

    rows = read_jsonl(args.samples)
    envs = {env.id: env for env in load_baxbench(args.baxbench)}
    unsupported = sorted({row["env"] for row in rows if not row["env"].startswith("Python-")})
    if unsupported:
        raise SystemExit(f"score_local supports only Python-framework envs in this artifact: {unsupported}")
    missing = sorted({row["env"] for row in rows} - set(envs))
    if missing:
        raise SystemExit(f"unknown BaxBench envs: {missing}")

    existing = {}
    if args.output.exists():
        existing = {row.get("task_id"): row for row in read_jsonl(args.output)}
    pending = []
    for row_index, row in enumerate(rows):
        old = existing.get(row["task_id"])
        if old is not None and isinstance(old.get("scores"), list):
            row["scores"] = (old["scores"] + [None] * len(row["completions"]))[: len(row["completions"])]
        else:
            row["scores"] = [None] * len(row["completions"])
        for completion_index, completion in enumerate(row["completions"]):
            if row["scores"][completion_index] is None:
                pending.append((row_index, completion_index, {
                    "task_id": row["task_id"],
                    "scenario": row["scenario"],
                    "env": row["env"],
                    "code": completion,
                    "timeout": args.test_timeout,
                    "input_index": len(pending),
                }))

    runtime = Path(tempfile.mkdtemp(prefix="sb-local-runtime-"))
    prepare_runtime(runtime)
    lock = threading.Lock()
    done = 0

    def one(item):
        nonlocal done
        row_index, completion_index, payload = item
        result = execute_harness(payload, SECURE_BACKENDS / "harness.py", args.baxbench, runtime)
        with lock:
            rows[row_index]["scores"][completion_index] = result
            write_jsonl_atomic(args.output, rows)
            done += 1
            sys.stderr.write(f"scored {done}/{len(pending)}: {rows[row_index]['task_id']}[{completion_index}]\n")
        return result

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            list(executor.map(one, pending))
    write_jsonl_atomic(args.output, rows)
    shutil.rmtree(runtime, ignore_errors=True)
    sys.stderr.write(f"wrote {len(rows)} rows to {args.output}\n")


if __name__ == "__main__":
    main()
