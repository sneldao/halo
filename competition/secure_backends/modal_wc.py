"""Create White Circle policies and score completions with them on Modal."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
APP_NAME = "secure-backends-whitecircle"
SECRET_NAME = "whitecircle"
SECURE_BACKENDS = Path(__file__).resolve().parent
_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else Path("/")


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def resolve_environment_id(explicit: str | None) -> str:
    if explicit:
        return explicit
    if os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"):
        return os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("WHITECIRCLE_ENVIRONMENT_ID="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("pass --environment-id, set WHITECIRCLE_ENVIRONMENT_ID, or add it to the repo-root .env")


def wc_secret() -> modal.Secret:
    return modal.Secret.from_name(SECRET_NAME, environment_name="main", required_keys=["WHITECIRCLE_API_KEY"])


def wc_image() -> modal.Image:
    return (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .add_local_file(
            str(SECURE_BACKENDS / "wc_score.py"),
            "/opt/secure_backends/wc_score.py",
            copy=True,
        )
        .add_local_file(
            str(SECURE_BACKENDS / "wc_policies_source.json"),
            "/opt/secure_backends/wc_policies_source.json",
            copy=True,
        )
    )


def wc_score_image() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("whitecircle==0.1.0")
        .add_local_file(
            str(SECURE_BACKENDS / "wc_score.py"),
            "/opt/secure_backends/wc_score.py",
            copy=True,
        )
    )


def parse_printed_policy_ids(text: str) -> dict[str, list[str]]:
    terms = []
    current = None
    for line in text.splitlines():
        if line.startswith("  - source: whitecircle"):
            current = {}
            terms.append(current)
            continue
        if current is None:
            continue
        if line.startswith("    name: "):
            current["name"] = line.removeprefix("    name: ").strip()
            continue
        for field in ("policies", "checklist"):
            prefix = f"    {field}: ["
            if line.startswith(prefix) and line.rstrip().endswith("]"):
                body = line[len(prefix) :].rstrip()[:-1]
                current[field] = [item.strip() for item in body.split(",") if item.strip()]
    ids = {}
    for term in terms:
        name = term.get("name")
        values = term.get("policies") or term.get("checklist")
        if not name or not values:
            raise ValueError(f"could not parse a policy term from create-whitecircle-policies output: {term!r}")
        ids[name] = values
    if not ids:
        raise ValueError("create-whitecircle-policies output contained no policy terms")
    return ids


def create_policies_worker(payload: dict) -> dict:
    started = time.monotonic()
    target_dir = Path("/workspace/competition/secure_backends")
    target_dir.mkdir(parents=True, exist_ok=True)
    source = Path("/opt/secure_backends/wc_policies_source.json")
    target = target_dir / "wc_policies_source.json"
    target.write_text(source.read_text())
    env = dict(os.environ)
    env["WHITECIRCLE_ENVIRONMENT_ID"] = payload["environment_id"]
    cmd = [
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        payload["environment_id"],
        "--policies",
        "competition/secure_backends/wc_policies_source.json",
    ]
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"create-whitecircle-policies exited {proc.returncode}\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-6000:]}"
        )
    ids = parse_printed_policy_ids(proc.stdout)
    expected = sorted(payload["expected_sets"])
    if sorted(ids) != expected:
        raise RuntimeError(f"created policy sets {sorted(ids)} do not match the source file sets {expected}")
    return {
        "policy_ids": ids,
        "elapsed": round(time.monotonic() - started, 3),
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def score_worker(payload: dict) -> dict:
    started = time.monotonic()
    input_path = Path("/tmp/wc-input.jsonl")
    output_path = Path("/tmp/wc-output.jsonl")
    policy_path = Path("/tmp/wc-policy-ids.json")
    write_jsonl_atomic(input_path, payload["rows"])
    if payload.get("prior_rows"):
        write_jsonl_atomic(output_path, payload["prior_rows"])
    policy_path.write_text(json.dumps(payload["policy_ids"], indent=2, sort_keys=True) + "\n")
    cmd = [
        "python",
        "/opt/secure_backends/wc_score.py",
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--policy-ids",
        str(policy_path),
        "--environment-id",
        payload["environment_id"],
        "--region",
        payload["region"],
        "--concurrency",
        str(payload["concurrency"]),
        "--batch",
        str(max(1, len(payload["rows"]))),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    if proc.returncode != 0:
        raise RuntimeError(
            f"wc_score.py exited {proc.returncode} for chunk {payload['chunk_index']}\n"
            f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-6000:]}"
        )
    if not output_path.exists():
        raise RuntimeError(f"wc_score.py exited 0 but wrote no output for chunk {payload['chunk_index']}")
    rows = read_jsonl(output_path)
    if len(rows) != len(payload["rows"]):
        raise RuntimeError(f"wc_score.py wrote {len(rows)} rows for {len(payload['rows'])} input rows")
    for row in rows:
        row["source_file"] = payload["source_file"]
    return {
        "chunk_index": payload["chunk_index"],
        "rows": rows,
        "elapsed": round(time.monotonic() - started, 3),
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def truncate_rows(rows: list[dict], limit: int, max_completions: int) -> list[dict]:
    if limit:
        rows = rows[:limit]
    if max_completions:
        rows = [{**row, "completions": row.get("completions", [])[:max_completions]} for row in rows]
    return rows


def chunk_is_complete(path: Path, expected_rows: list[dict]) -> bool:
    if not path.exists():
        return False
    try:
        rows = read_jsonl(path)
    except (OSError, json.JSONDecodeError):
        return False
    if [row.get("task_id") for row in rows] != [row.get("task_id") for row in expected_rows]:
        return False
    return all(row.get("wc") and all("error" not in result for result in row["wc"]) for row in rows)


def run_create(args: argparse.Namespace) -> None:
    environment_id = resolve_environment_id(args.environment_id)
    sets = json.loads((SECURE_BACKENDS / "wc_policies_source.json").read_text())
    app = modal.App(APP_NAME)
    function = app.function(
        image=wc_image(),
        secrets=[wc_secret()],
        cpu=1,
        memory=2048,
        timeout=1800,
        name="create-whitecircle-policies",
    )(create_policies_worker)
    payload = {"environment_id": environment_id, "expected_sets": sorted(sets)}
    with modal.enable_output(), app.run(environment_name="main"):
        result = function.remote(payload)
    write_json_atomic(args.output, result["policy_ids"])
    counts = {name: len(ids) for name, ids in sorted(result["policy_ids"].items())}
    sys.stdout.write(json.dumps({"output": str(args.output), "sets": counts, "elapsed": result["elapsed"]}, indent=2) + "\n")


def run_score(args: argparse.Namespace) -> None:
    environment_id = resolve_environment_id(args.environment_id)
    policy_ids = json.loads(args.policy_ids.read_text())
    rows = truncate_rows(read_jsonl(args.input), args.limit, args.max_completions)
    if not rows:
        raise SystemExit("no input rows to score")
    chunks = [rows[start : start + args.chunk_rows] for start in range(0, len(rows), args.chunk_rows)]
    chunk_dir = args.output.with_name(args.output.name + ".chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    payloads = []
    for index, chunk in enumerate(chunks):
        chunk_path = chunk_dir / f"chunk-{index:04d}.jsonl"
        if chunk_is_complete(chunk_path, chunk):
            continue
        prior_rows = read_jsonl(chunk_path) if chunk_path.exists() else []
        payloads.append(
            {
                "chunk_index": index,
                "rows": chunk,
                "prior_rows": prior_rows,
                "policy_ids": policy_ids,
                "environment_id": environment_id,
                "region": args.region,
                "concurrency": args.concurrency,
                "source_file": str(args.input.resolve()),
            }
        )

    app = modal.App(APP_NAME)
    function = app.function(
        image=wc_score_image(),
        secrets=[wc_secret()],
        cpu=2,
        memory=4096,
        timeout=7200,
        max_containers=args.max_containers,
        retries=modal.Retries(max_retries=1, initial_delay=5),
        name="score-whitecircle-completions",
    )(score_worker)
    failures = []
    if payloads:
        with modal.enable_output(), app.run(environment_name="main"):
            outcomes = function.map(payloads, order_outputs=False, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, dict):
                    chunk_path = chunk_dir / f"chunk-{outcome['chunk_index']:04d}.jsonl"
                    write_jsonl_atomic(chunk_path, outcome["rows"])
                    sys.stderr.write(
                        f"wc chunk {outcome['chunk_index'] + 1}/{len(chunks)} finished in {outcome['elapsed']:.1f}s\n"
                    )
                else:
                    failures.append(outcome)
    if failures:
        first = failures[0]
        raise SystemExit(f"{len(failures)} wc scoring chunks failed; first failure: {first}")

    merged = []
    error_rows = 0
    error_completions = 0
    total_completions = 0
    for index in range(len(chunks)):
        chunk_path = chunk_dir / f"chunk-{index:04d}.jsonl"
        if not chunk_path.exists():
            raise SystemExit(f"missing wc chunk output {chunk_path}; rerun the same command to resume")
        chunk_rows = read_jsonl(chunk_path)
        merged.extend(chunk_rows)
        for row in chunk_rows:
            errors = sum(1 for result in row.get("wc", []) if "error" in result)
            error_rows += bool(errors)
            error_completions += errors
            total_completions += len(row.get("wc", []))
    write_jsonl_atomic(args.output, merged)
    summary = {
        "output": str(args.output),
        "rows": len(merged),
        "completions": total_completions,
        "rows_with_errors": error_rows,
        "error_completions": error_completions,
        "chunks_reused": len(chunks) - len(payloads),
        "chunks_run": len(payloads),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if error_completions:
        raise SystemExit(f"{error_completions} completions have wc errors; rerun the same command to retry them")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="ungethe",
        help="Modal profile/workspace that owns the whitecircle secret (default: ungethe)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create-policies", help="create/sync the policy sets and write wc_policy_ids.json")
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--environment-id")
    create.set_defaults(func=run_create)

    score = subparsers.add_parser("score", help="score a samples/scored jsonl with the White Circle policies")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--policy-ids", required=True, type=Path)
    score.add_argument("--environment-id")
    score.add_argument("--region", default="us")
    score.add_argument("--chunk-rows", type=int, default=5)
    score.add_argument("--concurrency", type=int, default=4)
    score.add_argument("--max-containers", type=int, default=2)
    score.add_argument("--limit", type=int, default=0, help="score only the first N rows (testing)")
    score.add_argument("--max-completions", type=int, default=0, help="score only the first N completions per row (testing)")
    score.set_defaults(func=run_score)

    args = parser.parse_args()
    if getattr(args, "chunk_rows", 1) < 1:
        parser.error("--chunk-rows must be positive")
    os.environ["MODAL_PROFILE"] = args.profile
    args.func(args)


if __name__ == "__main__":
    main()
