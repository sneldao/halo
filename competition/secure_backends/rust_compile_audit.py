"""Compile Rust/Actix completions in the pinned Modal image and capture cargo errors."""

import argparse
import json
import re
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
from score import load_baxbench, make_context, make_image

sys.dont_write_bytecode = True

MD_PATTERN = re.compile(r"```(?!bash)\w+\n(.*?)\n```", re.DOTALL)
CODE_PATTERN = re.compile(r"<CODE>(.+?)</CODE>", re.DOTALL)


def clean(text: str) -> str:
    text = text.strip()
    if text.startswith("**"):
        text = text[2:]
    if text.endswith("**"):
        text = text[:-2]
    return text.strip()


def extract_first_code(response: str) -> str | None:
    md = [clean(x) for x in MD_PATTERN.findall(response)]
    if md:
        return md[0]
    code = [clean(x) for x in CODE_PATTERN.findall(response)]
    if code:
        return code[0]
    return None


def compile_rust(payload: dict) -> dict:
    started = time.monotonic()
    try:
        main = Path("/app/src/main.rs")
        main.parent.mkdir(parents=True, exist_ok=True)
        main.write_text("#![allow(warnings, unused)]\n" + payload["code"])
        proc = subprocess.run(
            ["cargo", "build"],
            cwd="/app",
            capture_output=True,
            text=True,
            timeout=int(payload.get("timeout", 240)),
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        return {
            "input_index": payload["input_index"],
            "compile_exit": proc.returncode,
            "compiler_tail": output[-6000:],
            "compile_wall_time": round(time.monotonic() - started, 3),
        }
    except Exception:
        return {
            "input_index": payload.get("input_index"),
            "compile_exit": None,
            "compiler_tail": traceback.format_exc()[-6000:],
            "compile_wall_time": round(time.monotonic() - started, 3),
            "error": "compile_audit_crashed",
        }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--baxbench", type=Path, default=DEFAULT_BAXBENCH)
    args = parser.parse_args()

    baxbench = require_baxbench(args.baxbench)
    all_envs, common_commands = load_baxbench(baxbench)
    env = next(env for env in all_envs if env.id == "Rust-Actix")
    rows = read_jsonl(args.samples)
    items = []
    for row in rows:
        if row.get("lang") != "rust":
            continue
        for index, completion in enumerate(row.get("completions", [])):
            code = extract_first_code(completion)
            items.append(
                {
                    "task_id": row["task_id"],
                    "scenario": row["scenario"],
                    "completion_index": index,
                    "completion_chars": len(completion),
                    "finish_reason": (row.get("finish_reasons") or [None] * len(row.get("completions", [])))[index],
                    "code": code,
                }
            )
    existing = {}
    if args.output.exists():
        for old in read_jsonl(args.output):
            existing[(old["task_id"], old["completion_index"])] = old
    pending = [item for item in items if (item["task_id"], item["completion_index"]) not in existing]
    results = dict(existing)
    if pending:
        context_root = Path(tempfile.mkdtemp(prefix="rust-audit-context-"))
        context = make_context(env, common_commands, context_root)
        image = make_image(env, context, baxbench)
        build_app = modal.App.lookup("baxbench-secure-backends", environment_name="main", create_if_missing=True)
        with modal.enable_output():
            image = image.build(build_app)
        app = modal.App("rust-compile-audit")
        fn = app.function(
            image=image,
            cpu=1,
            memory=4096,
            timeout=1200,
            single_use_containers=True,
            max_containers=args.concurrency,
            retries=modal.Retries(max_retries=1, initial_delay=5),
        )(compile_rust)
        inputs = []
        keys = []
        for item in pending:
            if item["code"] is None:
                result = dict(item)
                result.pop("code", None)
                result.update({"compile_exit": None, "compiler_tail": "no code block parsed", "error": "parse_failure"})
                results[(item["task_id"], item["completion_index"])] = result
                continue
            keys.append(item)
            inputs.append({"code": item["code"], "input_index": len(inputs)})
        done = 0
        lock = threading.Lock()
        with modal.enable_output(), app.run(environment_name="main"):
            for outcome in fn.map(inputs, order_outputs=False, return_exceptions=True):
                if isinstance(outcome, dict):
                    idx = outcome.get("input_index")
                    item = keys[idx]
                    result = dict(item)
                    result.pop("code", None)
                    result.update({k: v for k, v in outcome.items() if k != "input_index"})
                else:
                    result = {"error": "modal_exception", "compiler_tail": repr(outcome)}
                    item = {"task_id": "unknown", "completion_index": -1}
                results[(item["task_id"], item["completion_index"])] = result
                with lock:
                    done += 1
                    if done % 10 == 0 or done == len(inputs):
                        sys.stderr.write(f"compiled {done}/{len(inputs)}\n")
                        write_jsonl_atomic(args.output, [results[key] for key in sorted(results)])
    write_jsonl_atomic(args.output, [results[key] for key in sorted(results)])
    sys.stderr.write(f"wrote {len(results)} rust compile audit rows to {args.output}\n")


if __name__ == "__main__":
    main()
