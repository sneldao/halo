"""Run one Halo offline-GRPO LoRA training job on a Modal B200."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
APP_NAME = "secure-backends-offline-grpo"
VOLUME_NAME = "secure-backends"
RECIPE = Path(__file__).with_name("offline-grpo-qwen3-4b-baxbench-lora.yaml")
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
    if payload.get("base_adapter_run"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        source_adapter = Path("/volume/runs") / payload["base_adapter_run"] / "adapter"
        merged_path = Path("/tmp/merged-base-model")
        base_id = payload["base_model"]
        revision = payload["base_revision"]
        print(f"merging SFT adapter {source_adapter} into {base_id}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
        base = AutoModelForCausalLM.from_pretrained(base_id, revision=revision, dtype=torch.bfloat16)
        tuned = PeftModel.from_pretrained(base, str(source_adapter))
        merged = tuned.merge_and_unload()
        merged.save_pretrained(merged_path, safe_serialization=True)
        tokenizer.save_pretrained(merged_path)
        del merged, tuned, base
        recipe = recipe.replace(f"model_name_or_path: {base_id}", f"model_name_or_path: {merged_path}")
        recipe = recipe.replace(f"model_revision: {revision}\n", "")
    recipe_path.write_text(recipe)

    cmd = ["python", "scripts/training/grpo/offline.py", str(recipe_path), *payload["overrides"]]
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
        raise RuntimeError(f"offline GRPO exited {returncode}; log {log_path}")

    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    if not checkpoints:
        volume().commit()
        raise RuntimeError(f"offline GRPO finished without a checkpoint in {output_dir}")
    final = checkpoints[-1]
    adapter_dir = run_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    shutil.copytree(final, adapter_dir)
    result["checkpoint"] = final.name
    result["adapter_files"] = sorted(p.name for p in adapter_dir.iterdir())
    if payload.get("export_checkpoints"):
        checkpoint_runs = []
        for checkpoint in checkpoints:
            step = int(checkpoint.name.rsplit("-", 1)[1])
            checkpoint_run = f"{run_name}-ckpt{step}"
            checkpoint_adapter = Path("/volume/runs") / checkpoint_run / "adapter"
            if checkpoint_adapter.exists():
                shutil.rmtree(checkpoint_adapter)
            checkpoint_adapter.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(checkpoint, checkpoint_adapter)
            checkpoint_runs.append(checkpoint_run)
        result["checkpoint_runs"] = checkpoint_runs
    volume().commit()
    return result


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def validate_override(text: str) -> str:
    if not text.startswith("--") or "=" not in text:
        raise ValueError(f"overrides must be --key=value, got {text!r}")
    return text


def planned_steps(rows: list[dict], max_steps: int | None) -> int:
    completion_rows = sum(len(row["completions"]) for row in rows)
    batches = math.ceil(completion_rows / 2)
    updates_per_epoch = max(math.ceil(batches / 16), 1)
    total = updates_per_epoch * 2
    return min(total, max_steps) if max_steps is not None else total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--base-adapter", help="existing volume run whose adapter is merged into the base model before GRPO")
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    parser.add_argument("--export-checkpoints", action="store_true",
                        help="copy every retained checkpoint into a sibling volume run named <run>-ckpt<step>/adapter for checkpoint-selective merging")
    args, extras = parser.parse_known_args()
    if os.environ.get("MODAL_PROFILE") != "papaandthejimjams":
        raise SystemExit("Set MODAL_PROFILE=papaandthejimjams to use the credited workspace.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_name):
        parser.error("--run-name may contain only letters, digits, dot, underscore and dash")
    overrides = [validate_override(item) for item in extras]
    if args.max_steps is not None:
        overrides.append(f"--max_steps={args.max_steps}")
    rows = read_jsonl(args.dataset)
    if not any(item.startswith("--save_steps=") for item in overrides):
        overrides.append(f"--save_steps={planned_steps(rows, args.max_steps)}")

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
        name="train-offline-grpo",
    )(train_worker)
    payload = {
        "run_name": args.run_name,
        "dataset": args.dataset.read_text(),
        "recipe": args.recipe.read_text(),
        "overrides": overrides,
        "base_adapter_run": args.base_adapter,
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "base_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "export_checkpoints": args.export_checkpoints,
    }
    with modal.enable_output(), app.run(environment_name="main"):
        result = function.remote(payload)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
