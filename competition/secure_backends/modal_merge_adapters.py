"""Merge ordered LoRA adapters into a full Qwen model on a Modal volume."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
APP_NAME = "secure-backends-merge-adapters"
VOLUME_NAME = "secure-backends"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ENV = {
    "PYTHONPATH": "/workspace",
    "HF_HOME": "/tmp/halo-hf",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUDA_VISIBLE_DEVICES": "",
}


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


def merge_worker(payload: dict) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    output = Path("/volume/models") / payload["output_name"]
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output already exists and is non-empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"loading {BASE_MODEL}@{BASE_REVISION}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16)
    for run_name in payload["adapter_runs"]:
        adapter = Path("/volume/runs") / run_name / "adapter"
        if not (adapter / "adapter_model.safetensors").exists():
            raise RuntimeError(f"missing adapter weights: {adapter}")
        print(f"merging {adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter))
        model = model.merge_and_unload()

    print(f"saving merged model to {output}", flush=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    volume().commit()
    return {
        "output": str(output),
        "files": sorted(p.name for p in output.iterdir()),
        "elapsed": round(time.monotonic() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", required=True, help="comma-separated volume run names, in merge order")
    parser.add_argument("--output-name", required=True)
    args = parser.parse_args()
    if os.environ.get("MODAL_PROFILE") != "papaandthejimjams":
        raise SystemExit("Set MODAL_PROFILE=papaandthejimjams to use the credited workspace.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.output_name):
        parser.error("--output-name may contain only letters, digits, dot, underscore and dash")
    adapter_runs = [item for item in args.adapters.split(",") if item]
    if not adapter_runs or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", item) for item in adapter_runs):
        parser.error("--adapters must be comma-separated safe run names")

    app = modal.App(APP_NAME)
    image = modal.Image.from_registry(IMAGE).entrypoint([])
    function = app.function(
        image=image,
        timeout=3600,
        cpu=8,
        memory=65536,
        volumes={"/volume": volume()},
        env=ENV,
        name="merge-adapters",
    )(merge_worker)
    with modal.enable_output(), app.run(environment_name="main"):
        result = function.remote({"adapter_runs": adapter_runs, "output_name": args.output_name})
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
