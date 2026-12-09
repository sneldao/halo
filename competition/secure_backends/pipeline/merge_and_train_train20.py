"""Merge the round-1/round-2 Ministral policy, then train one train20 adapter.

Runs inside an HF Jobs H200 container. The recipe path and output run name are
supplied through environment variables so the same helper can serve the two
cross-validation folds and, if gated through, the final all-20 run.
"""
import gc
import json
import os
import shutil

import torch

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER_R1 = "/outputs/runs/grpo-ministral3-8b-shaped-v3-lr5e6/checkpoint-124"
ADAPTER_R2 = "/outputs/runs/grpo-ministral3-8b-shaped-v4-r2/checkpoint-138"
MERGED = "/tmp/v4-r2-merged"

AUX_FILES = [
    "preprocessor_config.json",
    "processor_config.json",
    "tekken.json",
    "params.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
]


def main() -> None:
    recipe = os.environ.get("TRAIN20_RECIPE")
    run_name = os.environ.get("TRAIN20_RUN_NAME")
    if not recipe or not run_name:
        raise RuntimeError("TRAIN20_RECIPE and TRAIN20_RUN_NAME must be set")
    if not os.path.exists(recipe):
        raise RuntimeError(f"recipe not found in job volume: {recipe}")

    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    print(f"[train20:{run_name}] downloading/locating base snapshot {BASE}", flush=True)
    base_dir = snapshot_download(BASE)

    print(f"[train20:{run_name}] loading base model (bf16)", flush=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(base_dir, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
    for label, adapter in (("round1", ADAPTER_R1), ("round2", ADAPTER_R2)):
        print(f"[train20:{run_name}] applying {label} adapter {adapter}", flush=True)
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()

    print(f"[train20:{run_name}] saving merged policy -> {MERGED}", flush=True)
    os.makedirs(MERGED, exist_ok=True)
    model.save_pretrained(MERGED)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    try:
        tokenizer = AutoTokenizer.from_pretrained(base_dir, fix_mistral_regex=True)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(base_dir)
    tokenizer.save_pretrained(MERGED)
    try:
        AutoProcessor.from_pretrained(base_dir).save_pretrained(MERGED)
    except Exception as exc:  # noqa: BLE001
        print(f"[train20:{run_name}] processor save skipped: {exc}", flush=True)

    for name in AUX_FILES:
        src = os.path.join(base_dir, name)
        dst = os.path.join(MERGED, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"[train20:{run_name}] copied aux file {name}", flush=True)

    cfg = os.path.join(MERGED, "config.json")
    if not os.path.exists(cfg):
        raise RuntimeError(f"merged config.json missing at {cfg}")
    arch = json.load(open(cfg)).get("architectures")
    print(f"[train20:{run_name}] merged architectures: {arch}", flush=True)

    print(f"[train20:{run_name}] execing offline.py with {recipe}", flush=True)
    os.execvp(
        "python",
        [
            "python",
            "scripts/training/grpo/offline.py",
            recipe,
            "--report_to=none",
        ],
    )


if __name__ == "__main__":
    main()
