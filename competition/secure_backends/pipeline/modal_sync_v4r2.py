"""Sync v4-r2 checkpoint-138 adapter from private HF bucket onto the Modal volume.

Runs inside a Modal container (datacenter bandwidth); writes to
/volume/runs/grpo-ministral3-8b-shaped-v4-r2/adapter/ in flat layout.
"""
import re
import sys
import time

import modal

VOLUME_NAME = "secure-backends"
BUCKET_PREFIX = "hf://buckets/Papajams/halo-runs/runs/grpo-ministral3-8b-shaped-v4-r2/checkpoint-138"
RUN_NAME = "grpo-ministral3-8b-shaped-v4-r2"
NEEDED = ("adapter_config.json", "adapter_model.safetensors")

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]")
app = modal.App("secure-backends-bucket-sync")


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/volume": volume()}, timeout=1800)
def sync(hf_token: str) -> dict:
    import os
    from huggingface_hub import HfFileSystem

    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    fs = HfFileSystem(token=hf_token)
    out = f"/volume/runs/{RUN_NAME}/adapter"
    os.makedirs(out, exist_ok=True)
    started = time.monotonic()
    results = {}
    for name in NEEDED:
        src = f"{BUCKET_PREFIX}/{name}"
        dst = os.path.join(out, name)
        print(f"[sync] downloading {src} -> {dst}", flush=True)
        with fs.open(src, "rb") as fsrc, open(dst, "wb") as fdst:
            while True:
                chunk = fsrc.read(64 * 1024 * 1024)
                if not chunk:
                    break
                fdst.write(chunk)
        results[name] = os.path.getsize(dst)
        print(f"[sync] wrote {name}: {results[name]} bytes", flush=True)
    vol = volume()
    vol.commit()
    elapsed = time.monotonic() - started
    print(f"[sync] committed volume in {elapsed:.1f}s: {results}", flush=True)
    return {"files": results, "elapsed": elapsed}


@app.local_entrypoint()
def main():
    hf_token = re.search(
        r"^HF_TOKEN=([^\s\"']+)", open("/Users/udingethe/Dev/lemma/.env").read(), re.M
    ).group(1)
    res = sync.remote(hf_token)
    print(res)
    for name in NEEDED:
        assert res["files"].get(name, 0) > 0, f"missing {name}"
    assert res["files"]["adapter_model.safetensors"] > 300_000_000, "adapter too small"
    print("SYNC OK")
