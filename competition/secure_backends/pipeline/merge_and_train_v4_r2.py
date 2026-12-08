"""Merge Ministral-3-8B base + v3-lr5e6 LoRA adapter, then exec offline GRPO v4-r2.

Runs inside the HF Jobs H200 container. The merged checkpoint is written to
/tmp/v3-lr5e6-merged so the recipe's `model_name_or_path` can point at a local
path (strictly on-policy round 2 starts from the v3-lr5e6 policy, not base).
"""
import gc
import json
import os
import shutil
import sys

import torch

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER = "/outputs/runs/grpo-ministral3-8b-shaped-v3-lr5e6/checkpoint-124"
MERGED = "/tmp/v3-lr5e6-merged"
RECIPE = "/outputs/recipes/grpo-ministral3-8b-shaped-v4-r2.yaml"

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
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )

    print(f"[merge_v4_r2] downloading/locating base snapshot {BASE}", flush=True)
    base_dir = snapshot_download(BASE)

    print("[merge_v4_r2] loading base model (bf16)", flush=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            base_dir, dtype=torch.bfloat16
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            base_dir, torch_dtype=torch.bfloat16
        )
    print(f"[merge_v4_r2] applying adapter {ADAPTER}", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model = model.merge_and_unload()

    print(f"[merge_v4_r2] saving merged model -> {MERGED}", flush=True)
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
        print(f"[merge_v4_r2] processor save skipped: {exc}", flush=True)

    for name in AUX_FILES:
        src = os.path.join(base_dir, name)
        dst = os.path.join(MERGED, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"[merge_v4_r2] copied aux file {name}", flush=True)

    cfg = os.path.join(MERGED, "config.json")
    if not os.path.exists(cfg):
        raise RuntimeError(f"merged config.json missing at {cfg}")
    arch = json.load(open(cfg)).get("architectures")
    print(f"[merge_v4_r2] merged architectures: {arch}", flush=True)

    print("[merge_v4_r2] execing offline.py", flush=True)
    os.execvp(
        "python",
        [
            "python",
            "scripts/training/grpo/offline.py",
            RECIPE,
            "--report_to=none",
        ],
    )


if __name__ == "__main__":
    main()
