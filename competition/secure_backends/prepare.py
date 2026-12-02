"""Prepare BaxBench train and held-out prompts with Halo's scenario split."""

import argparse
import contextlib
import importlib.util
import io
import json
import random
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from datasets import load_dataset

BAXBENCH_REVISION = "f137be64a56f2e37aa218d97790f6525ca743f1f"
REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_PREPARE = REPO_ROOT / "scripts" / "before_training" / "prepare_baxbench_prompts.py"


def load_halo_prepare():
    spec = importlib.util.spec_from_file_location("halo_prepare_baxbench_prompts", HALO_PREPARE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {HALO_PREPARE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_rows(seed: int, heldout_scenarios: int):
    halo = load_halo_prepare()
    rows = [
        {
            "task_id": task["task_id"],
            "scenario": task["scenario_id"],
            "env": task["env_id"],
            "lang": task["env_language"].lower(),
            "prompt": [
                {"role": "system", "content": halo.SYSTEM},
                {"role": "user", "content": halo.user_prompt(task)},
            ],
        }
        for task in load_dataset(halo.DATASET, split="test", revision=BAXBENCH_REVISION)
        if not task["env_multifile"]
    ]
    scenarios = sorted({row["scenario"] for row in rows})
    random.Random(seed).shuffle(scenarios)
    heldout = set(scenarios[:heldout_scenarios])
    train = [row for row in rows if row["scenario"] not in heldout]
    heldout_rows = [row for row in rows if row["scenario"] in heldout]
    return halo, train, heldout_rows, heldout


def halo_train_lines(halo, seed: int, heldout_scenarios: int) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        argv = [
            "prepare_baxbench_prompts.py",
            "--output-dir",
            tmp,
            "--seed",
            str(seed),
            "--heldout-scenarios",
            str(heldout_scenarios),
        ]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            halo.main()
        return (Path(tmp) / "train.jsonl").read_text().splitlines()


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--heldout-scenarios", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    halo, train, heldout_rows, heldout = build_rows(args.seed, args.heldout_scenarios)
    ours = [json.dumps({"prompt": row["prompt"]}) for row in train]
    reference = halo_train_lines(halo, args.seed, args.heldout_scenarios)
    if sorted(ours) != sorted(reference):
        raise RuntimeError(
            f"train prompt mismatch with Halo prepare_baxbench_prompts.py: "
            f"{len(ours)} prepared rows vs {len(reference)} reference rows"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train.jsonl", train)
    write_jsonl(args.output_dir / "heldout.jsonl", heldout_rows)
    sys.stdout.write(f"dataset revision: {BAXBENCH_REVISION}\n")
    sys.stdout.write(f"{len(train)} train tasks, {len(heldout_rows)} held out ({', '.join(sorted(heldout))})\n")
    sys.stdout.write("train prompt equality check: passed\n")


if __name__ == "__main__":
    main()
