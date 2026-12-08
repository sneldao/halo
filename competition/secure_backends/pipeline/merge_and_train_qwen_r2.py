"""Merge Qwen3-4B base + round-1 LoRA adapter, then exec offline GRPO round 2.

Runs inside the HF Jobs H200 container. The merged checkpoint is written to
/tmp/qwen-r1-merged so the recipe's `model_name_or_path` can point at a local
path (strictly on-policy round 2 starts from the round-1 policy, not base).
"""
import json
import os
import shutil

import torch

BASE = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER = "/outputs/adapters/grpo-base-shaped-lr2e-5"
MERGED = "/tmp/qwen-r1-merged"
RECIPE = "/outputs/recipes/grpo-qwen3-4b-shaped-r2.yaml"


def main() -> None:
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[merge_qwen_r2] downloading/locating base snapshot {BASE}@{REVISION}", flush=True)
    base_dir = snapshot_download(BASE, revision=REVISION)

    print("[merge_qwen_r2] loading base model (bf16)", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
    print(f"[merge_qwen_r2] applying adapter {ADAPTER}", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model = model.merge_and_unload()

    print(f"[merge_qwen_r2] saving merged model -> {MERGED}", flush=True)
    os.makedirs(MERGED, exist_ok=True)
    model.save_pretrained(MERGED)

    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    tokenizer.save_pretrained(MERGED)

    cfg = os.path.join(MERGED, "config.json")
    if not os.path.exists(cfg):
        raise RuntimeError(f"merged config.json missing at {cfg}")
    arch = json.load(open(cfg)).get("architectures")
    print(f"[merge_qwen_r2] merged architectures: {arch}", flush=True)

    print("[merge_qwen_r2] execing offline.py", flush=True)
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
