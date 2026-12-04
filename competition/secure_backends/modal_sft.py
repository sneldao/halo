"""Run one Halo SFT LoRA training job on a Modal B200."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
APP_NAME = "secure-backends-sft"
VOLUME_NAME = "secure-backends"
RECIPE = Path(__file__).with_name("sft-qwen3-4b-baxbench-lora.yaml")
ENV = {
    "PYTHONPATH": "/workspace",
    "HF_HOME": "/tmp/halo-hf",
    "HALO_DATA_ROOT": "/tmp/halo-data",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "WANDB_MODE": "disabled",
    "TOKENIZERS_PARALLELISM": "false",
}


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


def train_worker(payload: dict) -> dict:
    started = time.monotonic()
    run_name = payload["run_name"]
    run_dir = Path("/volume/runs") / run_name
    dataset_path = Path("/volume/datasets") / f"{run_name}.jsonl"
    output_dir = run_dir / "output"
    log_path = run_dir / "train.log"
    recipe_path = run_dir / "recipe.yaml"
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_bytes(payload["dataset"].encode())
    recipe = payload["recipe"].replace("__DATASET_PATH__", str(dataset_path)).replace("__OUTPUT_DIR__", str(output_dir))
    recipe_path.write_text(recipe)

    cmd = ["python", "scripts/training/sft.py", str(recipe_path), *payload["overrides"]]
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, **ENV},
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        returncode = proc.wait()

    result = {
        "run_name": run_name,
        "returncode": returncode,
        "elapsed": round(time.monotonic() - started, 3),
        "log_path": str(log_path),
        "recipe_path": str(recipe_path),
        "output_dir": str(output_dir),
    }
    if returncode != 0:
        volume().commit()
        raise RuntimeError(f"SFT exited {returncode}; log {log_path}")

    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    if not checkpoints:
        volume().commit()
        raise RuntimeError(f"SFT finished without a checkpoint in {output_dir}")
    final = checkpoints[-1]
    adapter_dir = run_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    shutil.copytree(final, adapter_dir)
    result["checkpoint"] = final.name
    result["adapter_files"] = sorted(p.name for p in adapter_dir.iterdir())
    volume().commit()
    return result


def validate_override(text: str) -> str:
    if not text.startswith("--") or "=" not in text:
        raise ValueError(f"overrides must be --key=value, got {text!r}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    args, extras = parser.parse_known_args()
    if os.environ.get("MODAL_PROFILE") != "papaandthejimjams":
        raise SystemExit("Set MODAL_PROFILE=papaandthejimjams to use the credited workspace.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_name):
        parser.error("--run-name may contain only letters, digits, dot, underscore and dash")
    overrides = [validate_override(item) for item in extras]

    app = modal.App(APP_NAME)
    image = modal.Image.from_registry(IMAGE).entrypoint([])
    function = app.function(
        image=image,
        gpu="B200",
        timeout=3 * 3600,
        cpu=8,
        memory=65536,
        volumes={"/volume": volume()},
        env=ENV,
        name="train-sft",
    )(train_worker)
    payload = {
        "run_name": args.run_name,
        "dataset": args.dataset.read_text(),
        "recipe": RECIPE.read_text(),
        "overrides": overrides,
    }
    with modal.enable_output(), app.run(environment_name="main"):
        result = function.remote(payload)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
