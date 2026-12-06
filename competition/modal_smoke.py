"""Launch one Halo smoke sandbox using the selected Modal CLI profile."""

import os
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"


def main():
    if os.environ.get("MODAL_PROFILE") != "papaandthejimjams":
        raise SystemExit("Set MODAL_PROFILE=papaandthejimjams to use the credited workspace.")
    app = modal.App("halo-qwen-smoke")
    volume = modal.Volume.from_name(
        "halo-qwen-smoke-results", environment_name="main", create_if_missing=True, version=2
    )
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .add_local_file(Path(__file__).with_name("smoke_worker.py"), "/opt/halo-smoke/worker.py", copy=True)
    )
    with modal.enable_output(), app.run(environment_name="main"):
        sandbox = modal.Sandbox.create(
            "bash",
            "-c",
            "exec python -u /opt/halo-smoke/worker.py 2>&1",
            app=app,
            image=image,
            gpu="B200",
            timeout=900,
            cpu=4,
            memory=32768,
            workdir="/workspace",
            volumes={"/results": volume},
            environment_name="main",
            env={
                "PYTHONPATH": "/workspace",
                "HF_HOME": "/tmp/halo-hf",
                "HALO_DATA_ROOT": "/tmp/halo-data",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "WANDB_MODE": "disabled",
                "TOKENIZERS_PARALLELISM": "false",
            },
        )
        print(f"Sandbox: {sandbox.object_id}", flush=True)  # noqa: T201
        for line in sandbox.stdout:
            print(line, end="", flush=True)  # noqa: T201
        sandbox.wait()
        if sandbox.returncode != 0:
            raise SystemExit(f"Smoke worker exited {sandbox.returncode}. Check sandbox stderr and Modal logs.")


if __name__ == "__main__":
    main()
