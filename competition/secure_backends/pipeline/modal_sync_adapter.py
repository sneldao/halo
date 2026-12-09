"""Sync one HF Jobs LoRA checkpoint from the private HF bucket onto the Modal volume.

Runs inside a Modal container (datacenter bandwidth); writes the flat adapter
layout expected by modal_merge_adapters.py and modal_sample.py:
/volume/runs/<run-name>/adapter/{adapter_config.json,adapter_model.safetensors}.
"""
import argparse
import os
import re
import time

import modal

VOLUME_NAME = "secure-backends"
NEEDED = ("adapter_config.json", "adapter_model.safetensors")

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]")
app = modal.App("secure-backends-bucket-sync")


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/volume": volume()}, timeout=1800)
def sync(hf_token: str, bucket_prefix: str, run_name: str) -> dict:
    import os
    from huggingface_hub import HfFileSystem

    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    fs = HfFileSystem(token=hf_token)
    out = f"/volume/runs/{run_name}/adapter"
    os.makedirs(out, exist_ok=True)
    started = time.monotonic()
    results = {}
    for name in NEEDED:
        src = f"{bucket_prefix}/{name}"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory name or numeric id, for example checkpoint-138")
    parser.add_argument("--bucket", default="Papajams/halo-runs")
    parser.add_argument("--env-file", default="/Users/udingethe/Dev/lemma/.env")
    args = parser.parse_args()
    if os.environ.get("MODAL_PROFILE") != "papaandthejimjams":
        raise SystemExit("Set MODAL_PROFILE=papaandthejimjams to use the credited workspace.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_name):
        parser.error("--run-name may contain only letters, digits, dot, underscore and dash")
    checkpoint = args.checkpoint
    if checkpoint.isdigit():
        checkpoint = f"checkpoint-{checkpoint}"
    if not re.fullmatch(r"checkpoint-[0-9]+", checkpoint):
        parser.error("--checkpoint must be a checkpoint number or checkpoint-N")
    token_match = re.search(r"^HF_TOKEN=([^\s\"']+)", open(args.env_file).read(), re.M)
    if token_match is None:
        raise SystemExit(f"no HF_TOKEN found in {args.env_file}")
    bucket_prefix = f"hf://buckets/{args.bucket}/runs/{args.run_name}/{checkpoint}"
    with modal.enable_output(), app.run(environment_name="main"):
        res = sync.remote(token_match.group(1), bucket_prefix, args.run_name)
    print(res)
    for name in NEEDED:
        assert res["files"].get(name, 0) > 0, f"missing {name}"
    assert res["files"]["adapter_model.safetensors"] > 300_000_000, "adapter too small"
    print("SYNC OK")


if __name__ == "__main__":
    main()
