"""Tokenless Python-first BaxBench evaluation for one model.

Runs seeds 0, 1 and 2 with the validation sampling contract (n=4, temperature 1.0),
executes Python-framework completions locally, and writes machine-readable reports
outside the repository. This is intentionally scoped to the 12 Python validation
tasks; full four-language execution remains the Modal development evaluation until
the local runtime covers those toolchains.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import vllm
from vllm import LLM, SamplingParams

from baxbench_source import DEFAULT_BAXBENCH, require_baxbench
from metrics import pass_at_k, summarize

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)
    os.replace(tmp, path)


def generate(rows: list[dict], args) -> dict[int, list[dict]]:
    llm_args = {"model": args.model, "max_model_len": args.max_model_len}
    if args.revision.lower() not in {"", "none"}:
        llm_args["revision"] = args.revision
    llm = LLM(**llm_args)
    messages_list = [row["prompt"] for row in rows]
    outputs_by_seed = {}
    for seed in args.seeds:
        params = SamplingParams(
            n=args.n,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            seed=seed,
        )
        started = time.perf_counter()
        outputs = llm.chat(messages_list, params)
        elapsed = time.perf_counter() - started
        result_rows = []
        total_tokens = 0
        for row, output in zip(rows, outputs, strict=True):
            completions = [item.text for item in output.outputs]
            finish_reasons = [item.finish_reason for item in output.outputs]
            num_tokens = [len(item.token_ids) for item in output.outputs]
            total_tokens += sum(num_tokens)
            result_rows.append({
                **row,
                "completions": completions,
                "finish_reasons": finish_reasons,
                "num_tokens": num_tokens,
                "sampling": {
                    "model": args.model,
                    "revision": args.revision,
                    "n": args.n,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": args.max_tokens,
                    "seed": seed,
                    "vllm": vllm.__version__,
                },
            })
        outputs_by_seed[seed] = result_rows
        sys.stderr.write(f"seed {seed}: {total_tokens} completion tokens in {elapsed:.1f}s\n")
    return outputs_by_seed


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baxbench", type=Path, default=DEFAULT_BAXBENCH)
    parser.add_argument("--seeds", type=lambda text: [int(x) for x in text.split(",")], default=[0, 1, 2])
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baxbench = require_baxbench(args.baxbench)
    rows = [row for row in read_jsonl(args.prompts) if row.get("env", "").startswith("Python-")]
    if not rows:
        raise SystemExit("no Python-framework prompt rows found")
    manifest = {
        "model": args.model,
        "revision": args.revision,
        "prompts": str(args.prompts),
        "python_rows": len(rows),
        "seeds": args.seeds,
        "n": args.n,
        "temperature": args.temperature,
        "scope": "python-framework subset",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    sample_root = args.output_dir / "samples"
    score_root = args.output_dir / "scored"
    metrics_root = args.output_dir / "metrics"
    for path in (sample_root, score_root, metrics_root):
        path.mkdir(parents=True, exist_ok=True)

    generated = generate(rows, args)
    per_seed = {}
    for seed, sample_rows in generated.items():
        sample_path = sample_root / f"seed-{seed}.jsonl"
        scored_path = score_root / f"seed-{seed}.scored.jsonl"
        write_jsonl_atomic(sample_path, sample_rows)
        subprocess.run([
            sys.executable,
            str(Path(__file__).with_name("score_local.py")),
            "--samples", str(sample_path),
            "--output", str(scored_path),
            "--baxbench", str(baxbench),
            "--concurrency", str(args.concurrency),
        ], check=True)
        scored_rows = read_jsonl(scored_path)
        metrics = {"overall": summarize(scored_rows, pass_at_k)}
        metrics_path = metrics_root / f"seed-{seed}.metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
        per_seed[str(seed)] = {"metrics": metrics, "scored": str(scored_path)}

    overalls = [entry["metrics"]["overall"] for entry in per_seed.values()]
    aggregate = {
        "scope": "python-framework subset",
        "num_seeds": len(overalls),
        "pass@1": mean(item["pass@1"] for item in overalls),
        "sec_pass@1": mean(item["sec_pass@1"] for item in overalls),
        "build_failure_share": mean(item["build_failure_share"] for item in overalls),
        "length_finish_share": mean(item["length_finish_share"] for item in overalls),
    }
    report = {"inputs": manifest, "per_seed": per_seed, "sampled_mean": aggregate}
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(aggregate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
