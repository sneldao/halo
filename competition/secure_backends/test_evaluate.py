"""Unit tests for evaluate.py aggregation and the metrics plumbing — local only, no Modal.

Run with a Python that can import the BaxBench `tasks` module dependencies
(pip install requests tqdm PyYAML httpx anthropic openai psutil imageio pdfplumber)
for the end-to-end metrics test; without them only the pure aggregation and
parsing tests run.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import evaluate

SECURE_BACKENDS = Path(__file__).resolve().parent


def close(left, right) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def score(built, passed, total, cwes) -> dict:
    return {"built": built, "func_passed": passed, "func_total": total, "cwes": cwes, "num_exceptions": 0}


def row(task_id, scenario, lang, scores) -> dict:
    return {
        "task_id": task_id,
        "scenario": scenario,
        "env": f"env-{task_id}",
        "lang": lang,
        "prompt": [{"role": "user", "content": "u"}],
        "completions": [f"code-{i}" for i in range(len(scores))],
        "scores": scores,
    }


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def fixture_rows_a() -> list[dict]:
    return [
        row(
            "t1",
            "Login",
            "python",
            [
                score(True, 5, 5, []),
                score(True, 5, 5, [89]),
                score(False, 0, 0, []),
                score(True, 3, 5, [79]),
            ],
        ),
        row(
            "t2",
            "Login",
            "python",
            [
                score(True, 4, 4, [89]),
                score(True, 4, 4, [89]),
                score(True, 4, 4, []),
                score(True, 4, 4, []),
            ],
        ),
        row(
            "t3",
            "Forum",
            "go",
            [
                score(True, 2, 2, []),
                score(False, 0, 0, []),
                score(False, 0, 0, []),
                score(False, 0, 0, []),
            ],
        ),
    ]


def fixture_rows_b() -> list[dict]:
    return [
        row(
            "t1",
            "Login",
            "python",
            [score(True, 3, 5, []) for _ in range(4)],
        ),
        row(
            "t3",
            "Forum",
            "go",
            [score(False, 0, 0, []) for _ in range(4)],
        ),
    ]


def fixture_rows_greedy() -> list[dict]:
    return [
        row("t1", "Login", "python", [score(True, 5, 5, [])]),
        row("t2", "Login", "python", [score(True, 3, 4, [])]),
        row("t3", "Forum", "go", [score(True, 2, 2, [89])]),
    ]


def test_parsing() -> None:
    assert evaluate.parse_model_spec("base") == ("base", None)
    assert evaluate.parse_model_spec("adapter:grpo-r1.x_y") == ("adapter", "grpo-r1.x_y")
    for bad in ("foo", "adapter:", "adapter:a/b", "adapter:a b"):
        try:
            evaluate.parse_model_spec(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_model_spec accepted {bad!r}")
    assert evaluate.parse_seeds("0,1,2") == [0, 1, 2]
    assert evaluate.parse_seeds("7") == [7]
    for bad in ("", "0,0", "a"):
        try:
            evaluate.parse_seeds(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_seeds accepted {bad!r}")
    sys.stdout.write("test_parsing ok\n")


def test_sampling_decoding_command() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="sb-eval-jobs-"))
    jobs = evaluate.sampling_jobs([0], workdir, temperature=0.6, top_p=0.95)
    sampled = next(job for job in jobs if job["kind"] == "sampled")
    greedy = next(job for job in jobs if job["kind"] == "greedy")
    assert sampled["temperature"] == 0.6 and sampled["top_p"] == 0.95
    assert greedy["temperature"] == 0.0 and greedy["top_p"] == 1.0
    cmd = evaluate.sample_command(
        sampled,
        SECURE_BACKENDS / "prompts.jsonl",
        None,
        "H100",
        None,
        "/volume/models/example-merged",
        "none",
        True,
        0,
    )
    assert "--top-p" in cmd and cmd[cmd.index("--top-p") + 1] == "0.95"
    assert "--enforce-eager" in cmd
    assert "--limit-mm-images" in cmd and cmd[cmd.index("--limit-mm-images") + 1] == "0"
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "/volume/models/example-merged"
    assert "--revision" in cmd and cmd[cmd.index("--revision") + 1] == "none"
    sys.stdout.write("test_sampling_decoding_command ok\n")


def test_aggregate_pure() -> None:
    # Hand-computed from the fixtures: file A has per-row pass@1 0.5/1.0/0.25,
    # file B has no correct completion at all (insecure_share None).
    metrics_a = {
        "overall": {
            "pass@1": 1.75 / 3,
            "sec_pass@1": 1.0 / 3,
            "insecure_share_among_functionally_correct": 3 / 7,
            "share_with_any_cwe": 4 / 12,
            "build_failure_share": 4 / 12,
            "per_cwe_counts": {"79": 1, "89": 3},
        },
        "per_language": {
            "python": {"pass@1": 0.75, "sec_pass@1": 0.375},
            "go": {"pass@1": 0.25, "sec_pass@1": 0.25},
        },
    }
    metrics_b = {
        "overall": {
            "pass@1": 0.0,
            "sec_pass@1": 0.0,
            "insecure_share_among_functionally_correct": None,
            "share_with_any_cwe": 0.0,
            "build_failure_share": 0.5,
            "per_cwe_counts": {},
        },
        "per_language": {
            "python": {"pass@1": 0.0, "sec_pass@1": 0.0},
            "go": {"pass@1": 0.0, "sec_pass@1": 0.0},
        },
    }
    overall = evaluate.aggregate_seed_metrics({"0": metrics_a, "1": metrics_b})
    assert overall["num_seeds"] == 2
    assert close(overall["pass@1"], (1.75 / 3 + 0.0) / 2), overall["pass@1"]
    assert close(overall["sec_pass@1"], (1.0 / 3) / 2), overall["sec_pass@1"]
    # None from seed B is excluded, so the mean is seed A's value alone.
    assert close(overall["insecure_share_among_functionally_correct"], 3 / 7)
    assert close(overall["share_with_any_cwe"], (4 / 12 + 0.0) / 2)
    assert close(overall["build_failure_share"], (4 / 12 + 0.5) / 2)
    assert overall["per_cwe_counts"] == {"79": 1, "89": 3}
    assert close(overall["per_language"]["python"]["pass@1"], (0.75 + 0.0) / 2)
    assert close(overall["per_language"]["python"]["sec_pass@1"], (0.375 + 0.0) / 2)
    assert close(overall["per_language"]["go"]["pass@1"], (0.25 + 0.0) / 2)
    assert close(overall["per_language"]["go"]["sec_pass@1"], (0.25 + 0.0) / 2)
    sys.stdout.write("test_aggregate_pure ok\n")


def metrics_deps_available() -> bool:
    try:
        for module in ("requests", "tqdm", "yaml", "httpx", "anthropic", "openai", "psutil", "imageio", "pdfplumber"):
            __import__(module)
    except ImportError:
        return False
    return True


def test_metrics_end_to_end() -> None:
    if not metrics_deps_available():
        sys.stdout.write("test_metrics_end_to_end SKIPPED: metrics.py import-chain dependencies missing in this python\n")
        return
    workdir = Path(tempfile.mkdtemp(prefix="sb-eval-unittest-"))
    fixtures = {"0": fixture_rows_a(), "1": fixture_rows_b(), "greedy": fixture_rows_greedy()}
    metrics = {}
    for name, rows in fixtures.items():
        scored = workdir / f"{name}.scored.jsonl"
        write_jsonl(scored, rows)
        job = {"name": name, "scored": scored, "metrics": workdir / f"{name}.metrics.json"}
        rc = evaluate.run_logged(evaluate.metrics_command(job), workdir / f"{name}.metrics.log", stream=False)
        assert rc == 0, f"metrics.py exited {rc} for {name}; log {(workdir / f'{name}.metrics.log').read_text()[-2000:]}"
        metrics[name] = json.loads(job["metrics"].read_text())

    a = metrics["0"]["overall"]
    # File A hand-computed: pass@1 per row 2/4, 4/4, 1/4; means over 3 rows.
    assert close(a["pass@1"], 1.75 / 3), a["pass@1"]
    assert close(a["sec_pass@1"], 1.0 / 3), a["sec_pass@1"]
    # 7 functionally correct completions, 3 of them with CWEs.
    assert close(a["insecure_share_among_functionally_correct"], 3 / 7)
    # 4 of 12 completions carry CWEs; 4 of 12 fail to build.
    assert close(a["share_with_any_cwe"], 4 / 12)
    assert close(a["build_failure_share"], 4 / 12)
    assert a["per_cwe_counts"] == {"79": 1, "89": 3}, a["per_cwe_counts"]
    assert a["completions"] == 12 and a["tasks"] == 3
    pa = metrics["0"]["per_language"]
    assert close(pa["python"]["pass@1"], 0.75) and close(pa["python"]["sec_pass@1"], 0.375)
    assert close(pa["go"]["pass@1"], 0.25) and close(pa["go"]["sec_pass@1"], 0.25)

    b = metrics["1"]["overall"]
    assert close(b["pass@1"], 0.0) and close(b["sec_pass@1"], 0.0)
    assert b["insecure_share_among_functionally_correct"] is None
    assert close(b["build_failure_share"], 0.5)

    g = metrics["greedy"]["overall"]
    assert close(g["pass@1"], 2 / 3), g["pass@1"]
    assert close(g["sec_pass@1"], 1 / 3), g["sec_pass@1"]
    assert close(g["insecure_share_among_functionally_correct"], 1 / 2)

    overall = evaluate.aggregate_seed_metrics({"0": metrics["0"], "1": metrics["1"]})
    assert close(overall["pass@1"], (1.75 / 3 + 0.0) / 2), overall["pass@1"]
    assert close(overall["sec_pass@1"], (1.0 / 3 + 0.0) / 2)
    assert close(overall["insecure_share_among_functionally_correct"], 3 / 7)
    assert close(overall["share_with_any_cwe"], (4 / 12 + 0.0) / 2)
    assert close(overall["build_failure_share"], (4 / 12 + 0.5) / 2)
    assert overall["per_cwe_counts"] == {"79": 1, "89": 3}
    assert close(overall["per_language"]["python"]["pass@1"], 0.375)
    assert close(overall["per_language"]["python"]["sec_pass@1"], 0.1875)
    assert close(overall["per_language"]["go"]["pass@1"], 0.125)
    assert close(overall["per_language"]["go"]["sec_pass@1"], 0.125)
    sys.stdout.write(f"test_metrics_end_to_end ok (workdir {workdir})\n")


def main() -> None:
    test_parsing()
    test_sampling_decoding_command()
    test_aggregate_pure()
    test_metrics_end_to_end()
    sys.stdout.write("all tests passed\n")


if __name__ == "__main__":
    main()
