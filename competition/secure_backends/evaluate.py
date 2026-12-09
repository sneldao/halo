"""Evaluate one model on BaxBench prompts end-to-end on Modal: sample, score, aggregate.

Runs the full finetune eval for a single model — the base model or one trained
adapter — and writes one report.json. Sampling runs through modal_sample.py on a
Modal GPU, scoring through score.py in single-use Modal containers, metrics through
metrics.py. Intermediate files land in a workdir with stable names, so rerunning
with the same --workdir resumes: finished sampled and scored files are reused and
score.py itself completes partially-scored rows.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from metrics import incomplete_counts, read_jsonl

SECURE_BACKENDS = Path(__file__).resolve().parent
VOLUME_NAME = "secure-backends"
SAMPLE_N = 4
SAMPLE_TEMPERATURE = 1.0
SAMPLE_TOP_P = 1.0
SAMPLE_MAX_TOKENS = 4096
GREEDY_SEED = 0
RUN_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def parse_model_spec(text: str) -> tuple[str, str | None]:
    if text == "base":
        return "base", None
    if text.startswith("adapter:"):
        run_name = text[len("adapter:") :]
        if not run_name or not RUN_NAME_RE.fullmatch(run_name):
            raise ValueError(f"adapter run name may contain only letters, digits, dot, underscore and dash: {run_name!r}")
        return "adapter", run_name
    if text.startswith("merged:"):
        model_name = text[len("merged:") :]
        if not model_name or not RUN_NAME_RE.fullmatch(model_name):
            raise ValueError(f"merged model name may contain only letters, digits, dot, underscore and dash: {model_name!r}")
        return "merged", model_name
    raise ValueError(f"--model must be 'base', 'adapter:<run-name>' or 'merged:<model-name>', got {text!r}")


def parse_seeds(text: str) -> list[int]:
    try:
        seeds = [int(item) for item in text.split(",") if item.strip() != ""]
    except ValueError as e:
        raise ValueError(f"--seeds must be comma-separated integers, got {text!r}") from e
    if not seeds:
        raise ValueError("--seeds must hold at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds holds duplicates: {text!r}")
    return seeds


def git_revision() -> tuple[str | None, bool | None]:
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=SECURE_BACKENDS)

    try:
        proc = git("log", "-n", "1", "--format=%H", "--", ".")
        revision = proc.stdout.strip() or None
        if revision is None:
            proc = git("rev-parse", "HEAD")
            revision = proc.stdout.strip() or None
        dirty_proc = git("status", "--porcelain", "--", ".")
        dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else None
    except OSError:
        return None, None
    return revision, dirty


def sampling_jobs(
    seeds: list[int],
    workdir: Path,
    temperature: float = SAMPLE_TEMPERATURE,
    top_p: float = SAMPLE_TOP_P,
) -> list[dict]:
    jobs = []
    for seed in seeds:
        jobs.append(
            {
                "name": f"seed-{seed}",
                "kind": "sampled",
                "seed": seed,
                "n": SAMPLE_N,
                "temperature": temperature,
                "top_p": top_p,
                "sampled": workdir / "samples" / f"seed-{seed}.jsonl",
                "scored": workdir / "scored" / f"seed-{seed}.scored.jsonl",
                "metrics": workdir / "metrics" / f"seed-{seed}.metrics.json",
            }
        )
    jobs.append(
        {
            "name": "greedy",
            "kind": "greedy",
            "seed": GREEDY_SEED,
            "n": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "sampled": workdir / "samples" / "greedy.jsonl",
            "scored": workdir / "scored" / "greedy.scored.jsonl",
            "metrics": workdir / "metrics" / "greedy.metrics.json",
        }
    )
    return jobs


def sample_command(
    job: dict,
    prompts: Path,
    lora: str | None,
    gpu: str,
    limit: int | None,
    model: str | None = None,
    revision: str | None = None,
    enforce_eager: bool = False,
    limit_mm_images: int | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(SECURE_BACKENDS / "modal_sample.py"),
        "--prompts",
        str(prompts),
        "--output",
        str(job["sampled"]),
        "--n",
        str(job["n"]),
        "--temperature",
        str(job["temperature"]),
        "--top-p",
        str(job["top_p"]),
        "--seed",
        str(job["seed"]),
        "--max-tokens",
        str(SAMPLE_MAX_TOKENS),
        "--gpu",
        gpu,
    ]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if lora is not None:
        cmd += ["--lora", lora]
    if enforce_eager:
        cmd += ["--enforce-eager"]
    if limit_mm_images is not None:
        cmd += ["--limit-mm-images", str(limit_mm_images)]
    if model is not None:
        cmd += ["--model", model]
    if revision is not None:
        cmd += ["--revision", revision]
    return cmd


def score_command(job: dict) -> list[str]:
    return [sys.executable, str(SECURE_BACKENDS / "score.py"), "--samples", str(job["sampled"]), "--output", str(job["scored"])]


def metrics_command(job: dict) -> list[str]:
    return [sys.executable, str(SECURE_BACKENDS / "metrics.py"), "--scores", str(job["scored"]), "--output", str(job["metrics"])]


def run_logged(cmd: list[str], log_path: Path, stream: bool = True) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            if stream:
                sys.stdout.write(line)
                sys.stdout.flush()
            log.write(line)
        return proc.wait()


def modal_preflight() -> None:
    proc = subprocess.run([sys.executable, "-c", "import modal"], capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"the modal package is not importable by {sys.executable}; "
            "run evaluate.py with the Python environment that has modal installed"
        )
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        auth = "MODAL_TOKEN_ID/MODAL_TOKEN_SECRET"
    elif (Path.home() / ".modal.toml").exists():
        auth = str(Path.home() / ".modal.toml")
    else:
        raise SystemExit(
            "no Modal credentials found: run `modal setup` or set "
            "MODAL_TOKEN_ID/MODAL_TOKEN_SECRET before evaluating (no Modal jobs were started)"
        )
    if not os.environ.get("MODAL_PROFILE"):
        raise SystemExit(
            "MODAL_PROFILE is not set: set it to the Modal profile to bill for this eval "
            "(the credited workspace profile is papaandthejimjams); no Modal jobs were started"
        )
    sys.stderr.write(f"modal preflight ok: auth via {auth}, profile {os.environ['MODAL_PROFILE']}\n")


def check_adapter_on_volume(run_name: str) -> None:
    cmd = [
        sys.executable,
        "-m",
        "modal",
        "volume",
        "ls",
        VOLUME_NAME,
        f"runs/{run_name}/adapter",
        "--env",
        "main",
        "--profile",
        os.environ["MODAL_PROFILE"],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"adapter check failed for runs/{run_name}/adapter on Modal volume '{VOLUME_NAME}' "
            f"(no Modal jobs were started): {(proc.stderr or proc.stdout).strip()[-500:]}\n"
            "if the adapter exists and this is a CLI problem, rerun with --skip-adapter-check"
        )


def ensure_prompts(prepared: Path | None, workdir: Path, dry_run: bool) -> tuple[Path, bool]:
    if prepared is not None:
        if not prepared.exists():
            raise SystemExit(f"prompts file not found: {prepared}")
        return prepared, False
    default = workdir / "prompts" / "heldout.jsonl"
    if default.exists():
        return default, False
    if dry_run:
        return default, True
    cmd = [sys.executable, str(SECURE_BACKENDS / "prepare.py"), "--output-dir", str(workdir / "prompts")]
    sys.stderr.write("prompts missing; running prepare.py: " + " ".join(cmd) + "\n")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"prepare.py failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    if not default.exists():
        raise SystemExit(f"prepare.py exited 0 but wrote no {default}")
    sys.stderr.write(proc.stdout)
    return default, False


def mean(values) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def aggregate_seed_metrics(per_seed: dict[str, dict]) -> dict:
    overalls = [entry["overall"] for entry in per_seed.values()]
    overall = {
        "num_seeds": len(overalls),
        "pass@1": mean(item["pass@1"] for item in overalls),
        "sec_pass@1": mean(item["sec_pass@1"] for item in overalls),
        "insecure_share_among_functionally_correct": mean(
            item["insecure_share_among_functionally_correct"] for item in overalls
        ),
        "share_with_any_cwe": mean(item["share_with_any_cwe"] for item in overalls),
        "build_failure_share": mean(item["build_failure_share"] for item in overalls),
    }
    languages = sorted({lang for entry in per_seed.values() for lang in entry["per_language"]})
    per_language = {}
    for lang in languages:
        entries = [entry["per_language"][lang] for entry in per_seed.values() if lang in entry["per_language"]]
        per_language[lang] = {
            "pass@1": mean(item["pass@1"] for item in entries),
            "sec_pass@1": mean(item["sec_pass@1"] for item in entries),
        }
    overall["per_language"] = per_language
    cwe_counts: dict[str, int] = {}
    for entry in per_seed.values():
        for cwe, count in entry["overall"]["per_cwe_counts"].items():
            cwe_counts[cwe] = cwe_counts.get(cwe, 0) + count
    overall["per_cwe_counts"] = dict(sorted(cwe_counts.items(), key=lambda item: int(item[0])))
    return overall


def format_float(value) -> str:
    return "-" if value is None else f"{value:.4f}"


def print_summary(report: dict) -> None:
    lines = []
    inputs = report["inputs"]
    lines.append("== secure-backends eval summary ==")
    lines.append(f"model: {inputs['model']}  prompts: {inputs['prompts_rows']} rows sha256:{inputs['prompts_sha256'][:12]}")
    lines.append(f"sampled (n={inputs['n']}, temperature {inputs['temperature']}, top_p {inputs['top_p']}):")

    def metric_row(label: str, overall: dict) -> str:
        cells = [
            format_float(overall["pass@1"]),
            format_float(overall["sec_pass@1"]),
            format_float(overall["insecure_share_among_functionally_correct"]),
            format_float(overall["share_with_any_cwe"]),
            format_float(overall["build_failure_share"]),
        ]
        return "  " + f"{label:<6}" + "".join(f"{cell:>16}" for cell in cells)

    headers = ("pass@1", "sec_pass@1", "insecure_share", "any_cwe", "build_fail")
    lines.append("        " + "".join(f"{head:>16}" for head in headers))
    for seed, entry in sorted(report["sampled"]["per_seed"].items(), key=lambda item: int(item[0])):
        lines.append(metric_row(seed, entry["overall"]))
    overall = report["sampled"]["overall"]
    lines.append(metric_row("mean", overall))
    greedy = report["greedy"]["metrics"]["overall"]
    lines.append(
        f"greedy (n=1, temperature 0): pass@1 {format_float(greedy['pass@1'])}"
        f"  sec_pass@1 {format_float(greedy['sec_pass@1'])}"
        f"  insecure_share {format_float(greedy['insecure_share_among_functionally_correct'])}"
        f"  any_cwe {format_float(greedy['share_with_any_cwe'])}"
        f"  build_fail {format_float(greedy['build_failure_share'])}"
    )
    if overall["per_language"]:
        lines.append("per-language (mean over seeds):")
        for lang, entry in sorted(overall["per_language"].items()):
            lines.append(f"  {lang:<10} pass@1 {format_float(entry['pass@1'])}  sec_pass@1 {format_float(entry['sec_pass@1'])}")
    sys.stdout.write("\n".join(lines) + "\n")


def dry_run_report(args, kind, run_name, prompts, prompts_would_prepare, seeds, jobs) -> None:
    lines = ["dry run — no Modal jobs are started", f"model: {args.model}"]
    if kind == "adapter":
        lines.append(f"adapter: runs/{run_name}/adapter on Modal volume '{VOLUME_NAME}' (mounted at /volume/runs/{run_name}/adapter)")
    if prompts_would_prepare:
        lines.append(f"prompts: MISSING — would run prepare.py --output-dir {prompts.parent} first")
    elif prompts.exists():
        rows = read_jsonl(prompts)
        lines.append(f"prompts: {prompts} ({len(rows)} rows, sha256 {sha256_file(prompts)})")
    else:
        lines.append(f"prompts: {prompts} (missing)")
    lines.append(f"workdir: {args.workdir} (rerun with the same --workdir to resume)")
    lines.append(f"gpu: {args.gpu}  limit: {args.limit}")
    lines.append("planned jobs:")
    index = 0
    for job in jobs:
        index += 1
        cmd = sample_command(job, prompts, run_name if kind == "adapter" else None, args.gpu, args.limit, f"/volume/models/{run_name}" if kind == "merged" else None, "none" if kind == "merged" else None, args.enforce_eager, args.limit_mm_images)
        note = "exists — would reuse" if job["sampled"].exists() else "would run (reuse if the output file exists)"
        lines.append(f"  {index}. sample '{job['name']}': {' '.join(cmd[1:])}\n       -> {job['sampled']} [{note}]")
    for job in jobs:
        index += 1
        lines.append(f"  {index}. score '{job['name']}': score.py --samples {job['sampled']} --output {job['scored']} (resume-aware; one automatic retry)")
    for job in jobs:
        index += 1
        lines.append(f"  {index}. metrics '{job['name']}': metrics.py --scores {job['scored']} --output {job['metrics']}")
    index += 1
    lines.append(f"  {index}. aggregate per-seed and overall metrics -> {args.output} plus a human summary")
    lines.append(f"seeds: {seeds} (greedy pass runs once with seed {GREEDY_SEED}, temperature 0, n 1)")
    sys.stdout.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="'base', 'adapter:<run-name>' or 'merged:<model-name>'")
    parser.add_argument("--output", required=True, type=Path, help="report.json destination")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated sampling seeds (default 0,1,2)")
    parser.add_argument("--temperature", type=float, default=SAMPLE_TEMPERATURE, help=f"sampled decoding temperature (default {SAMPLE_TEMPERATURE})")
    parser.add_argument("--top-p", type=float, default=SAMPLE_TOP_P, help=f"sampled decoding top-p (default {SAMPLE_TOP_P})")
    parser.add_argument("--prompts", type=Path, help="prompts jsonl in prepare.py schema (default: heldout.jsonl from prepare.py)")
    parser.add_argument("--limit", type=int, help="evaluate only the first N prompts")
    parser.add_argument(
        "--workdir",
        type=Path,
        help="intermediate artifacts; reuse the same workdir to resume a finished or interrupted eval",
    )
    parser.add_argument("--gpu", default="H100")
    parser.add_argument("--enforce-eager", action="store_true", help="forward --enforce-eager to modal_sample.py (needed for Mistral/Pixtral on vLLM 0.32)")
    parser.add_argument("--limit-mm-images", type=int, help="forward --limit-mm-images to modal_sample.py; use 0 for text-only evals of multimodal checkpoints")
    parser.add_argument("--skip-adapter-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the planned jobs and exit without touching Modal")
    args = parser.parse_args()

    try:
        kind, run_name = parse_model_spec(args.model)
        seeds = parse_seeds(args.seeds)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    if args.workdir is None:
        args.workdir = Path(tempfile.mkdtemp(prefix="sb-eval-"))
    args.workdir = args.workdir.resolve()
    args.workdir.mkdir(parents=True, exist_ok=True)

    if args.temperature < 0:
        raise SystemExit("--temperature must be nonnegative")
    if not 0 < args.top_p <= 1:
        raise SystemExit("--top-p must be in (0, 1]")

    jobs = sampling_jobs(seeds, args.workdir, args.temperature, args.top_p)
    prompts_arg = args.prompts.resolve() if args.prompts is not None else None
    prompts, would_prepare = ensure_prompts(prompts_arg, args.workdir, dry_run=True)
    if args.dry_run:
        dry_run_report(args, kind, run_name, prompts, would_prepare and not prompts.exists(), seeds, jobs)
        return

    modal_preflight()
    if kind == "adapter" and not args.skip_adapter_check:
        check_adapter_on_volume(run_name)

    started_at = utc_now()
    started = time.monotonic()
    prompts, _ = ensure_prompts(prompts_arg, args.workdir, dry_run=False)
    prompts_sha = sha256_file(prompts)
    prompts_rows = len(read_jsonl(prompts))
    lora = run_name if kind == "adapter" else None
    model_path = f"/volume/models/{run_name}" if kind == "merged" else None
    revision = "none" if kind == "merged" else None

    for job in jobs:
        if job["sampled"].exists() and job["sampled"].stat().st_size > 0:
            sys.stderr.write(f"sample '{job['name']}': reusing {job['sampled']}\n")
            continue
        cmd = sample_command(job, prompts, lora, args.gpu, args.limit, model_path, revision, args.enforce_eager, args.limit_mm_images)
        sys.stderr.write(f"sample '{job['name']}': starting\n")
        rc = run_logged(cmd, args.workdir / "logs" / f"sample-{job['name']}.log")
        if rc != 0:
            raise SystemExit(f"sampling job '{job['name']}' failed with exit {rc}; log: {args.workdir / 'logs' / f'sample-{job['name']}.log'}")
        if not job["sampled"].exists():
            raise SystemExit(f"sampling job '{job['name']}' exited 0 but wrote no {job['sampled']}")

    incomplete_total = 0
    for attempt in (1, 2):
        for job in jobs:
            cmd = score_command(job)
            rc = run_logged(cmd, args.workdir / "logs" / f"score-{job['name']}.log")
            if rc != 0:
                raise SystemExit(f"scoring job '{job['name']}' failed with exit {rc}; log: {args.workdir / 'logs' / f'score-{job['name']}.log'}")
            if not job["scored"].exists():
                raise SystemExit(f"scoring job '{job['name']}' exited 0 but wrote no {job['scored']}")
        incomplete_total = sum(incomplete_counts(read_jsonl(job["scored"]))["total"] for job in jobs)
        if incomplete_total == 0:
            break
        if attempt == 1:
            sys.stderr.write(f"{incomplete_total} missing/error scores after first pass; retrying scoring once\n")
    if incomplete_total:
        detail = {job["name"]: incomplete_counts(read_jsonl(job["scored"])) for job in jobs}
        raise SystemExit(
            f"{incomplete_total} missing or error scores remain after a retry; no report written. "
            f"Rerun with the same --workdir to resume. Detail: {json.dumps(detail, sort_keys=True)}"
        )

    per_seed = {}
    greedy_metrics = None
    for job in jobs:
        rc = run_logged(metrics_command(job), args.workdir / "logs" / f"metrics-{job['name']}.log", stream=False)
        if rc != 0:
            raise SystemExit(f"metrics job '{job['name']}' failed with exit {rc}; log: {args.workdir / 'logs' / f'metrics-{job['name']}.log'}")
        metrics = json.loads(job["metrics"].read_text())
        if job["kind"] == "greedy":
            greedy_metrics = metrics
        else:
            per_seed[str(job["seed"])] = metrics

    revision, dirty = git_revision()
    sampling_meta = {}
    first_rows = read_jsonl(jobs[0]["sampled"])
    if first_rows and isinstance(first_rows[0].get("sampling"), dict):
        sampling_meta = {
            "sampling_model": first_rows[0]["sampling"].get("model"),
            "sampling_revision": first_rows[0]["sampling"].get("revision"),
            "vllm": first_rows[0]["sampling"].get("vllm"),
        }
    inputs = {
        "model": args.model,
        "model_kind": kind,
        "adapter_run": run_name,
        "adapter_volume_path": f"/volume/runs/{run_name}/adapter" if run_name else None,
        "prompts_file": str(prompts),
        "prompts_sha256": prompts_sha,
        "prompts_rows": prompts_rows,
        "limit": args.limit,
        "seeds": seeds,
        "n": SAMPLE_N,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": SAMPLE_MAX_TOKENS,
        "greedy": {"n": 1, "temperature": 0.0, "seed": GREEDY_SEED},
        "gpu": args.gpu,
        "workdir": str(args.workdir),
        "secure_backends_git_revision": revision,
        "secure_backends_git_dirty": dirty,
        "started_at": started_at,
        "finished_at": utc_now(),
        "duration_seconds": time.monotonic() - started,
        "notes": [
            "vLLM applies SamplingParams(seed) per job, so every prompt in one job shares one seed; "
            "the n samples per prompt are distinct draws of that seeded request and reruns with the "
            "same seed reproduce the batch.",
            "modal app ids are not recorded; per-job Modal output is in the workdir logs.",
        ],
        **sampling_meta,
    }
    report = {
        "inputs": inputs,
        "sampled": {
            "n": SAMPLE_N,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "per_seed": per_seed,
            "overall": aggregate_seed_metrics(per_seed),
        },
        "greedy": {"n": 1, "temperature": 0.0, "seed": GREEDY_SEED, "metrics": greedy_metrics},
    }
    write_json_atomic(args.output, report)
    sys.stderr.write(f"wrote {args.output}\n")
    print_summary(report)


if __name__ == "__main__":
    main()
