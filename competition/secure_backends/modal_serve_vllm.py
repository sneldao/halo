"""Serve a model with vLLM's OpenAI-compatible API on one Modal GPU.

Exposes port 8000 through Modal's web-server proxy so eval_vllm_modal.py can
hit the endpoint exactly the way a judge-provided VLLM_SERVER_URL would be hit.
Deploy with: modal deploy modal_serve_vllm.py  (then `modal app stop` to tear down)
"""

import os
import subprocess

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
VOLUME_NAME = "secure-backends"
MODEL = os.environ.get("SERVE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
REVISION = os.environ.get("SERVE_REVISION", "")
APP_NAME = os.environ.get("SERVE_APP_NAME", "secure-backends-vllm-serve")
ENV = {
    "HF_HOME": "/tmp/halo-hf",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "SERVE_MODEL": MODEL,
    "SERVE_REVISION": REVISION,
}

app = modal.App(APP_NAME)


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.32.0")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/volume": volume()},
    env=ENV,
    timeout=60 * 60 * 6,
    min_containers=1,
)
@modal.web_server(port=8000, startup_timeout=900)
def serve():
    model = os.environ.get("SERVE_MODEL", MODEL)
    revision = os.environ.get("SERVE_REVISION", REVISION)
    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--port", "8000",
        "--max-model-len", "8192",
        "--enforce-eager",
        "--limit-mm-per-prompt.image", "0",
        "--limit-mm-per-prompt.video", "0",
    ]
    if revision:
        cmd += ["--revision", revision]
    subprocess.Popen(cmd)
