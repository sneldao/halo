"""Serve a model with vLLM's OpenAI-compatible API on one Modal GPU.

Exposes port 8000 through Modal's web-server proxy so eval_vllm_modal.py can
hit the endpoint exactly the way a judge-provided VLLM_SERVER_URL would be hit.
Deploy with: modal deploy modal_serve_vllm.py  (then `modal app stop` to tear down)
"""

import subprocess

import os

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
APP_NAME = "secure-backends-vllm-serve"
VOLUME_NAME = "secure-backends"
ENV = {
    "HF_HOME": "/tmp/halo-hf",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}

MODEL = os.environ.get("SERVE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SERVED_NAME = "qwen3-4b-it"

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
    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL,
        "--revision", REVISION,
        "--served-model-name", SERVED_NAME,
        "--port", "8000",
        "--max-model-len", "8192",
    ]
    subprocess.Popen(cmd)
