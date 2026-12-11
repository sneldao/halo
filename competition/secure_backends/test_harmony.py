"""Harmony channel parsing (sample.py) + build_dataset thinking/reasoning_effort emission."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sample import parse_harmony


def test_parse_normal():
    raw = "<|channel|>analysis<|message|>we need a fastapi app<|end|><|start|>assistant<|channel|>final<|message|><CODE>x</CODE><|return|>"
    thinking, content = parse_harmony(raw)
    assert thinking == "we need a fastapi app"
    assert content == "<CODE>x</CODE>"


def test_parse_truncated_in_analysis():
    raw = "<|channel|>analysis<|message|>still thinking, never closed"
    thinking, content = parse_harmony(raw)
    assert thinking == "still thinking, never closed"
    assert content == ""  # no final channel -> scored as truncation, not leaked analysis


def test_parse_no_analysis():
    raw = "<|start|>assistant<|channel|>final<|message|><CODE>y</CODE><|end|>"
    thinking, content = parse_harmony(raw)
    assert thinking == ""
    assert content == "<CODE>y</CODE>"


def test_parse_end_marker_in_final():
    raw = "<|channel|>analysis<|message|>t<|end|><|channel|>final<|message|>body<|end|>"
    assert parse_harmony(raw) == ("t", "body")


def test_build_dataset_emits_thinking_and_effort(tmp_path, monkeypatch):
    import build_dataset

    row = {
        "task_id": "T1-Python-FastAPI",
        "scenario": "Calculator",
        "env": "Python-FastAPI",
        "lang": "python",
        "prompt": [{"role": "user", "content": "write a fastapi app"}],
        "completions": ["<CODE>a</CODE>", "<CODE>b</CODE>"],
        "thinkings": ["thinks a", "thinks b"],
        "scores": [{"built": True, "func_total": 5, "func_passed": 5, "cwes": []}, {"built": False}],
        "finish_reasons": ["stop", "stop"],
        "sampling": {"reasoning_effort": "low"},
    }
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(row) + "\n")
    out = tmp_path / "out.jsonl"
    stats = tmp_path / "stats.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_dataset.py",
            "--scores", str(src),
            "--output", str(out),
            "--stats", str(stats),
            "--model", "Qwen/Qwen3-4B-Instruct-2507",
            "--revision", "none",
        ],
    )
    build_dataset.main()
    emitted = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(emitted) == 1
    r = emitted[0]
    assert r["reasoning_effort"] == "low"
    assert r["completions"] == [
        [{"role": "assistant", "content": "<CODE>a</CODE>", "thinking": "thinks a"}],
        [{"role": "assistant", "content": "<CODE>b</CODE>", "thinking": "thinks b"}],
    ]


def test_drop_empty(tmp_path, monkeypatch):
    import build_dataset

    row = {
        "task_id": "T2-Python-FastAPI",
        "scenario": "Calculator",
        "env": "Python-FastAPI",
        "lang": "python",
        "prompt": [{"role": "user", "content": "write a fastapi app"}],
        "completions": ["<CODE>a</CODE>", "", "<CODE>c</CODE>"],
        "thinkings": ["ta", "analysis leaked", "tc"],
        "scores": [
            {"built": True, "func_total": 5, "func_passed": 5, "cwes": []},
            {"built": False},
            {"built": True, "func_total": 5, "func_passed": 2, "cwes": ["79"]},
        ],
        "finish_reasons": ["stop", "stop", "stop"],
        "sampling": {"reasoning_effort": "low"},
    }
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(row) + "\n")
    out = tmp_path / "out.jsonl"
    stats = tmp_path / "stats.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_dataset.py",
            "--scores", str(src),
            "--output", str(out),
            "--stats", str(stats),
            "--model", "Qwen/Qwen3-4B-Instruct-2507",
            "--revision", "none",
            "--drop-empty",
        ],
    )
    build_dataset.main()
    emitted = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(emitted) == 1
    contents = [m[0]["content"] for m in emitted[0]["completions"]]
    assert contents == ["<CODE>a</CODE>", "<CODE>c</CODE>"]
    assert len(emitted[0]["rewards"]) == 2
    assert json.loads(stats.read_text())["empty_dropped_completions"] == 1
