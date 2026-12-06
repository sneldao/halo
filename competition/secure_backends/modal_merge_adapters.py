"""Merge ordered LoRA adapters into a full model on a Modal volume."""

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
APP_NAME = "secure-backends-merge-adapters"
VOLUME_NAME = "secure-backends"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
# Auxiliary tokenizer/processor files multimodal checkpoints need alongside the
# merged weights so vLLM can load the directory as a standalone model.
AUX_MODEL_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
    "tekken.json",
    "params.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
)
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
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    started = time.monotonic()
    base_model = payload["base_model"]
    base_revision = payload["base_revision"]
    model_class = payload["model_class"]
    model_cls = AutoModelForImageTextToText if model_class == "image-text" else AutoModelForCausalLM
    load_kwargs = {}
    if base_revision.lower() not in {"", "none"}:
        load_kwargs["revision"] = base_revision
    output = Path("/volume/models") / payload["output_name"]
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output already exists and is non-empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"loading {base_model}@{base_revision} as {model_cls.__name__}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, **load_kwargs)
    model = model_cls.from_pretrained(base_model, dtype=torch.bfloat16, **load_kwargs)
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
    if model_class == "image-text":
        # Multimodal checkpoints need processor/tokenizer aux files for vLLM.
        try:
            from transformers import AutoProcessor

            AutoProcessor.from_pretrained(base_model, **load_kwargs).save_pretrained(output)
        except Exception as e:  # noqa: BLE001 - fall back to raw file copies below
            print(f"AutoProcessor save skipped: {type(e).__name__}: {e}", flush=True)
        base_dir = Path(base_model)
        if base_dir.is_dir():
            for name in AUX_MODEL_FILES:
                src = base_dir / name
                dst = output / name
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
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
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--model-class", choices=["causal", "image-text"], default="causal")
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
    payload = {
        "adapter_runs": adapter_runs,
        "output_name": args.output_name,
        "base_model": args.base_model,
        "base_revision": args.base_revision,
        "model_class": args.model_class,
    }
    with modal.enable_output(), app.run(environment_name="main"):
        result = function.remote(payload)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
