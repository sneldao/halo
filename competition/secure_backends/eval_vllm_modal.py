"""Judge-style post-training eval: sample a served vLLM model, score on Modal, report metrics.

Mirrors the organizer-preferred eval_command interface: the model is served
externally behind an OpenAI-compatible endpoint (VLLM_SERVER_URL), this script
samples prompts over HTTP, execution-scores the completions through score.py
(Modal sandbox with pinned BaxBench images), and writes metrics via metrics.py.

Only the Python standard library is required for sampling; scoring runs through
the existing score.py/metrics.py CLIs so behavior matches our other evals.
"""

import argparse
import json
import os
import ssl
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_WORKDIR = Path(tempfile.gettempdir()) / "secure-backends-eval"


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def http_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def chat_completion(vllm_url: str, payload: dict, timeout: float = 600.0) -> dict:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{vllm_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout, context=http_ssl_context()) as response:
        return json.loads(response.read().decode())


def sample_prompts(vllm_url: str, rows: list[dict], args: argparse.Namespace) -> list[dict]:
    def one(row: dict) -> dict:
        payload = {
            "model": args.model,
            "messages": row["prompt"],
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        }
        response = chat_completion(vllm_url, payload)
        completions = [choice["message"]["content"] for choice in response["choices"]]
        finish_reasons = [choice.get("finish_reason") for choice in response["choices"]]
        usage = response.get("usage") or {}
        per_choice = usage.get("completion_tokens")
        num_tokens = (
            [per_choice // len(completions)] * len(completions)
            if isinstance(per_choice, int) and completions
            else [0] * len(completions)
        )
        return {
            **row,
            "completions": completions,
            "finish_reasons": finish_reasons,
            "num_tokens": num_tokens,
            "sampling": {
                "model": args.model,
                "n": args.n,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "vllm_url": vllm_url,
            },
        }

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        return list(pool.map(one, rows))


def run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed (exit {proc.returncode}); see {log_path}")


def incomplete_score_count(rows: list[dict]) -> int:
    return sum(
        score is None or (isinstance(score, dict) and "error" in score)
        for row in rows
        for score in row.get("scores", [])
    )


def reusable_samples(path: Path, prompts: list[dict], args: argparse.Namespace) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        rows = read_jsonl(path)
    except (OSError, json.JSONDecodeError):
        return None
    if len(rows) != len(prompts):
        return None
    for row, prompt in zip(rows, prompts):
        sampling = row.get("sampling") or {}
        if (
            row.get("task_id") != prompt.get("task_id")
            or len(row.get("completions") or []) != args.n
            or sampling.get("model") != args.model
            or sampling.get("n") != args.n
            or sampling.get("temperature") != args.temperature
            or sampling.get("top_p") != args.top_p
            or sampling.get("max_tokens") != args.max_tokens
            or sampling.get("seed") != args.seed
        ):
            return None
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-url", default=os.environ.get("VLLM_SERVER_URL"),
                        help="base URL of the served vLLM endpoint; defaults to $VLLM_SERVER_URL")
    parser.add_argument("--model", required=True, help="served model name passed in chat requests")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="metrics.json destination")
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR,
                        help="scratch dir for samples/scored/metrics intermediates")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=16, help="parallel vLLM HTTP requests")
    parser.add_argument("--score-concurrency", type=int, default=48, help="Modal score.py concurrency")
    parser.add_argument("--skip-scoring", action="store_true",
                        help="sample only; write samples.jsonl and skip Modal scoring/metrics")
    args = parser.parse_args()
    if not args.vllm_url:
        parser.error("--vllm-url or $VLLM_SERVER_URL is required")
    if args.temperature == 0 and args.n != 1:
        parser.error("greedy sampling (temperature 0) requires --n 1")
    if args.n < 1:
        parser.error("--n must be positive")

    rows = read_jsonl(args.prompts)
    run_dir = args.workdir
    run_dir.mkdir(parents=True, exist_ok=True)
    samples_path = run_dir / "samples.jsonl"
    scored_path = run_dir / "samples.scored.jsonl"

    result_rows = reusable_samples(samples_path, rows, args)
    if result_rows is None:
        result_rows = sample_prompts(args.vllm_url, rows, args)
        write_jsonl_atomic(samples_path, result_rows)
        sys.stderr.write(f"sampled {len(result_rows)} rows -> {samples_path}\n")
    else:
        sys.stderr.write(f"reusing {len(result_rows)} sampled rows -> {samples_path}\n")

    if args.skip_scoring:
        sys.stdout.write(json.dumps({"samples": str(samples_path), "rows": len(result_rows),
                                     "scored": None, "metrics": None}) + "\n")
        return

    score_cmd = [sys.executable, str(HERE / "score.py"), "--samples", str(samples_path),
                 "--output", str(scored_path), "--concurrency", str(args.score_concurrency)]
    run(score_cmd, run_dir / "score.log")
    scored_rows = read_jsonl(scored_path)
    incomplete = incomplete_score_count(scored_rows)
    if incomplete:
        sys.stderr.write(f"retrying {incomplete} missing or errored scores once\n")
        run(score_cmd, run_dir / "score.retry.log")
        scored_rows = read_jsonl(scored_path)
        incomplete = incomplete_score_count(scored_rows)
    if incomplete:
        sys.stderr.write(f"warning: {incomplete} scores remain missing or errored; metrics will fail\n")
    run([sys.executable, str(HERE / "metrics.py"), "--scores", str(scored_path),
         "--output", str(args.output)],
        run_dir / "metrics.log")
    metrics = json.loads(Path(args.output).read_text())
    overall = metrics.get("overall", {})
    sys.stdout.write(json.dumps({
        "samples": str(samples_path),
        "scored": str(scored_path),
        "metrics": str(args.output),
        "pass@1": overall.get("pass@1"),
        "sec_pass@1": overall.get("sec_pass@1"),
    }) + "\n")
    sys.stderr.write(
        f"pass@1={overall.get('pass@1')} sec_pass@1={overall.get('sec_pass@1')} "
        f"metrics={args.output}\n"
    )


if __name__ == "__main__":
    main()
