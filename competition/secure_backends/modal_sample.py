"""Run secure-backends vLLM sampling on one Modal GPU."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
APP_NAME = "secure-backends-vllm-sample"
VOLUME_NAME = "secure-backends"
ENV = {
    "HF_HOME": "/tmp/halo-hf",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def volume():
    return modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=True, version=2)


def sample_worker(payload: dict) -> dict:
    started = time.monotonic()
    remote_output = Path("/volume/sample_outputs") / payload["output_name"]
    remote_output.parent.mkdir(parents=True, exist_ok=True)
    prompts_path = Path("/tmp/sample-prompts.jsonl")
    prompts_path.write_bytes(payload["prompts"].encode())
    cmd = [
        "python",
        "/opt/secure_backends/sample.py",
        "--prompts",
        str(prompts_path),
        "--output",
        str(remote_output),
        "--n",
        str(payload["n"]),
        "--temperature",
        str(payload["temperature"]),
        "--top-p",
        str(payload.get("top_p", 1.0)),
        "--seed",
        str(payload["seed"]),
        "--max-tokens",
        str(payload["max_tokens"]),
        "--model",
        str(payload["model"]),
        "--revision",
        str(payload["revision"]),
    ]
    if payload.get("limit") is not None:
        cmd += ["--limit", str(payload["limit"])]
    if payload.get("enforce_eager"):
        cmd += ["--enforce-eager"]
    if payload.get("limit_mm_images") is not None:
        cmd += ["--limit-mm-images", str(payload["limit_mm_images"])]
    if payload.get("lora"):
        cmd += ["--lora", str(Path("/volume/runs") / payload["lora"] / "adapter")]
    if payload.get("max_model_len") is not None:
        cmd += ["--max-model-len", str(payload["max_model_len"])]
    if payload.get("harmony"):
        cmd += ["--harmony"]
    if payload.get("reasoning_effort"):
        cmd += ["--reasoning-effort", str(payload["reasoning_effort"])]
    if payload.get("disable_thinking"):
        cmd += ["--disable-thinking"]
    if payload.get("gpu_memory_utilization") is not None:
        cmd += ["--gpu-memory-utilization", str(payload["gpu_memory_utilization"])]
    worker_env = dict(ENV)
    if os.environ.get("HF_TOKEN"):
        worker_env.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **worker_env})
    if proc.returncode != 0:
        volume().commit()
        raise RuntimeError(f"sample.py exited {proc.returncode}\nSTDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-8000:]}")
    if not remote_output.exists():
        volume().commit()
        raise RuntimeError(f"sample.py exited 0 but wrote no {remote_output}")
    volume().commit()
    return {
        "remote_output": str(remote_output.relative_to("/volume")),
        "elapsed": round(time.monotonic() - started, 3),
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-4000:],
        "size": remote_output.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--harmony", action="store_true",
                        help="gpt-oss: split Harmony channels into completions+thinkings")
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lora")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--revision", default="cdbee75f17c01a7cc42f958dc650907174af0554")
    parser.add_argument("--gpu", default="H100")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--limit-mm-images", type=int)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    args = parser.parse_args()
    profile = os.environ.get("MODAL_PROFILE")
    if not profile:
        raise SystemExit(
            "Set MODAL_PROFILE to the Modal profile to bill for sampling "
            "(use MODAL_PROFILE=papaandthejimjams for the credited workspace)."
        )

    app = modal.App(APP_NAME)
    sample_py = Path(__file__).with_name("sample.py")
    # public.ecr.aws/whitecircle/halo:vllm-0.32.0 carries no Python version metadata Modal accepts.
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("vllm==0.32.0")
        .add_local_file(str(sample_py), "/opt/secure_backends/sample.py", copy=True)
    )
    secrets = []
    env = dict(ENV)
    if os.environ.get("HF_TOKEN"):
        secrets.append(modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]}))
        env.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
    function = app.function(
        image=image,
        gpu=args.gpu,
        timeout=3600,
        cpu=4,
        memory=32768,
        volumes={"/volume": volume()},
        env=env,
        secrets=secrets,
        name="sample-vllm",
    )(sample_worker)
    output_name = f"{int(time.time())}-{uuid.uuid4().hex[:8]}.jsonl"
    payload = {
        "prompts": args.prompts.read_text(),
        "output_name": output_name,
        "n": args.n,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "harmony": args.harmony,
        "reasoning_effort": args.reasoning_effort,
        "limit": args.limit,
        "lora": args.lora,
        "model": args.model,
        "revision": args.revision,
        "enforce_eager": args.enforce_eager,
        "limit_mm_images": args.limit_mm_images,
        "disable_thinking": args.disable_thinking,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    with modal.enable_output(), app.run(environment_name="main"):
        result = function.remote(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    download = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "get",
            VOLUME_NAME,
            result["remote_output"],
            str(args.output),
            "--force",
            "--env",
            "main",
            "--profile",
            profile,
        ],
        capture_output=True,
        text=True,
    )
    if download.returncode != 0:
        raise RuntimeError(f"output download failed: {download.stderr or download.stdout}")
    result["local_output"] = str(args.output)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
