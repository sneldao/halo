"""Run inside the Halo 1.3.0 training image, not on the submission author's Mac."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
STEPS = 2
PROBE = "What is 19 plus 23? Reply with just the number."


def probe(model, tokenizer):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROBE}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=16)
    answer = tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("No decoded response")
    return {"answer": answer, "exact_match": answer == "42"}


def main():
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"], check=True)
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 24 * 1024**3:
        raise RuntimeError("Expected one GPU with at least 24 GiB free")
    if shutil.disk_usage("/tmp").free < 20 * 1024**3:
        raise RuntimeError("Insufficient ephemeral disk for the base model")

    run = Path(mkdtemp(prefix="qwen-smoke-", dir="/results"))
    print(f"Run directory: {run}", flush=True)  # noqa: T201
    data = run / "tiny.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"What is {i} plus 3? Reply with just the number."},
                {"role": "assistant", "content": str(i + 3)},
            ]
        }
        for i in range(16)
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    recipe = Path("/workspace/examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml")
    cfg = yaml.safe_load(recipe.read_text())
    if cfg["model_name_or_path"] != MODEL or not cfg["use_peft"]:
        raise RuntimeError("Unexpected base recipe")
    cfg.update(
        model_revision=REVISION,
        dataset=[str(data)],
        test_size=0.125,
        seed=42,
        max_steps=STEPS,
        max_length=256,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        packing=False,
        warmup_steps=0,
        lr_scheduler_type="constant",
        lora_r=8,
        lora_alpha=16,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=STEPS,
        save_total_limit=1,
        save_only_model=True,
        report_to="none",
        push_to_hub=False,
        output_dir=str(run / "output"),
    )
    config = run / "recipe.yaml"
    config.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "/workspace/scripts/training/sft.py", str(config)], cwd="/workspace", check=True)

    checkpoint = run / "output" / f"checkpoint-{STEPS}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != STEPS:
        raise RuntimeError("Did not finish the requested optimizer steps")
    weights = checkpoint / "adapter_model.safetensors"
    if not weights.stat().st_size:
        raise RuntimeError("Empty saved adapter")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to("cuda").eval()
    before = probe(base, tokenizer)
    tuned = PeftModel.from_pretrained(base, str(checkpoint)).eval()
    after = probe(tuned, tokenizer)
    with weights.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    report = {
        "scope": "pipeline smoke only; one arithmetic probe, not a benchmark",
        "model": MODEL,
        "revision": REVISION,
        "steps": state["global_step"],
        "gpu": torch.cuda.get_device_name(),
        "adapter_sha256": digest,
        "checkpoint": str(checkpoint),
        "probe": PROBE,
        "base": before,
        "tuned": after,
    }
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
