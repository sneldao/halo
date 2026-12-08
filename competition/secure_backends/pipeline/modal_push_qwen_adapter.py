"""Push qwen round-1 adapter from Modal volume to private HF bucket (datacenter-to-datacenter)."""
import re
import subprocess

import modal

VOLUME_NAME = "secure-backends"
SRC = "/volume/runs/grpo-base-shaped-lr2e-5/adapter"
DST = "hf://buckets/Papajams/halo-runs/adapters/grpo-base-shaped-lr2e-5"
FILES = ["adapter_config.json", "adapter_model.safetensors"]

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[cli]")
app = modal.App("secure-backends-adapter-push")


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/volume": volume()}, timeout=1800)
def push(hf_token: str) -> dict:
    import os
    os.environ["HF_TOKEN"] = hf_token
    sizes = {}
    for name in FILES:
        src = f"{SRC}/{name}"
        size = os.path.getsize(src)
        dst = f"{DST}/{name}"
        print(f"[push] {src} ({size/1e6:.0f}MB) -> {dst}", flush=True)
        subprocess.run(["hf", "buckets", "cp", src, dst], check=True, env=dict(os.environ))
        sizes[name] = size
    print(f"[push] done: {sizes}", flush=True)
    return sizes


@app.local_entrypoint()
def main():
    hf_token = re.search(
        r"^HF_TOKEN=([^\s\"']+)", open("/Users/udingethe/Dev/lemma/.env").read(), re.M
    ).group(1)
    res = push.remote(hf_token)
    print(res)
    assert res.get("adapter_model.safetensors", 0) > 200_000_000
    print("PUSH OK")
