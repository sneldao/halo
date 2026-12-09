"""Merge Ministral-3-8B base + round-1/round-2 LoRA adapters, then exec offline GRPO v5-r3-bottomfmt.

Runs inside the HF Jobs H200 container. Round 3 is strictly on-policy: training
starts from the merged v4-r2 policy that generated the round-3 training data,
not from the base model.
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
RECIPE = "/outputs/recipes/grpo-ministral3-8b-shaped-v5-r3-bottomfmt.yaml"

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

    print(f"[merge_v5_r3] downloading/locating base snapshot {BASE}", flush=True)
    base_dir = snapshot_download(BASE)

    print("[merge_v5_r3] loading base model (bf16)", flush=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            base_dir, dtype=torch.bfloat16
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            base_dir, torch_dtype=torch.bfloat16
        )
    for label, adapter in (("round1", ADAPTER_R1), ("round2", ADAPTER_R2)):
        print(f"[merge_v5_r3] applying {label} adapter {adapter}", flush=True)
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()

    print(f"[merge_v5_r3] saving merged model -> {MERGED}", flush=True)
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
        print(f"[merge_v5_r3] processor save skipped: {exc}", flush=True)

    for name in AUX_FILES:
        src = os.path.join(base_dir, name)
        dst = os.path.join(MERGED, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"[merge_v5_r3] copied aux file {name}", flush=True)

    cfg = os.path.join(MERGED, "config.json")
    if not os.path.exists(cfg):
        raise RuntimeError(f"merged config.json missing at {cfg}")
    arch = json.load(open(cfg)).get("architectures")
    print(f"[merge_v5_r3] merged architectures: {arch}", flush=True)

    print("[merge_v5_r3] execing offline.py", flush=True)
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
