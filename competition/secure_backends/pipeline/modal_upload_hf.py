"""Upload the merged v4-r2 model from the Modal volume to a private HF hub repo.

Datacenter-to-datacenter transfer: reads /volume/models/<name> inside Modal and
streams to the hub with upload_large_folder. No local disk or bandwidth used.
"""
import re

import modal

VOLUME_NAME = "secure-backends"
MODEL_DIR = "/volume/models/grpo-ministral3-8b-shaped-v4-r2-merged"
REPO_ID = "Papajams/ministral-3-8b-secure-backends-grpo"

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]")
app = modal.App("secure-backends-hf-upload")


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/volume": volume()}, timeout=3600 * 3, cpu=2, memory=8192)
def upload(hf_token: str) -> dict:
    import os
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(REPO_ID, repo_type="model", private=True, exist_ok=True)
    print(f"[upload] starting {MODEL_DIR} -> {REPO_ID}", flush=True)
    info = api.upload_large_folder(
        folder_path=MODEL_DIR,
        repo_id=REPO_ID,
        repo_type="model",
        private=True,
    )
    print(f"[upload] done: {info}", flush=True)
    return {"repo": REPO_ID, "result": str(info)}


@app.local_entrypoint()
def main():
    hf_token = re.search(
        r"^HF_TOKEN=([^\s\"']+)", open("/Users/udingethe/Dev/lemma/.env").read(), re.M
    ).group(1)
    res = upload.remote(hf_token)
    print(res)
    print("UPLOAD DONE")
