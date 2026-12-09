"""Watch round-3 control HF jobs and start postprocessing when each completes."""

import json
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/udingethe/Dev/halo-private")
R3 = Path("/Users/udingethe/secure-backends-runs/round3")
HF = "/Users/udingethe/.local/bin/hf"
JOBS = {
    "r3pure": "6b194b78126924c4c852acbd",
    "r3exactfilter": "6b194b786c8590431153ce9e",
}
RUNS = {variant: f"grpo-ministral3-8b-shaped-v5-{variant}" for variant in JOBS}
ENV = dict(os.environ)
if "HF_TOKEN" not in ENV:
    match = re.search(r"^HF_TOKEN=([^\s\"']+)", open("/Users/udingethe/Dev/lemma/.env").read(), re.M)
    if match:
        ENV["HF_TOKEN"] = match.group(1)


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


def stage(job_id: str) -> str:
    out = subprocess.check_output([HF, "jobs", "inspect", job_id, "--format", "json"], env=ENV, text=True)
    data = json.loads(out)
    if isinstance(data, list):
        data = data[0]
    return str(data.get("status", {}).get("stage", "UNKNOWN"))


def checkpoints(run: str) -> list[str]:
    out = subprocess.check_output(
        [HF, "buckets", "ls", f"hf://buckets/Papajams/halo-runs/runs/{run}", "--format", "json"],
        env=ENV,
        text=True,
    )
    rows = json.loads(out)
    found = []
    for row in rows:
        path = row.get("path", "")
        match = re.search(r"checkpoint-([0-9]+)$", path)
        if match:
            found.append(f"checkpoint-{int(match.group(1))}")
    return sorted(set(found), key=lambda x: int(x.split("-")[1]))


def main() -> None:
    R3.mkdir(parents=True, exist_ok=True)
    started = {}
    terminal = {}
    pending = dict(JOBS)
    log("watcher started")
    while pending:
        for variant, job_id in list(pending.items()):
            try:
                st = stage(job_id)
            except Exception as exc:
                log(f"{variant}: inspect error {exc}")
                continue
            if st != terminal.get(variant):
                log(f"{variant}: stage={st}")
                terminal[variant] = st
            if st == "COMPLETED":
                ckpts = checkpoints(RUNS[variant])
                log(f"{variant}: checkpoints={','.join(ckpts)}")
                if not ckpts:
                    raise RuntimeError(f"{variant} completed but no checkpoints found")
                ckpt = ckpts[-1]
                marker = R3 / f"postprocess-{variant}.started"
                if not marker.exists():
                    driver = R3 / f"postprocess-{variant}-driver.log"
                    cmd = [
                        "bash",
                        str(REPO / "competition/secure_backends/pipeline/postprocess-ministral3-v5-r3control.sh"),
                        variant,
                        ckpt,
                    ]
                    with open(driver, "ab") as fh:
                        proc = subprocess.Popen(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
                    marker.write_text(str(proc.pid))
                    log(f"{variant}: started postprocess pid={proc.pid} checkpoint={ckpt}")
                started[variant] = ckpt
                pending.pop(variant)
            elif st in {"ERROR", "FAILED", "CANCELED", "CANCELLED"}:
                log(f"{variant}: terminal failure {st}; not postprocessing")
                pending.pop(variant)
        if pending:
            time.sleep(120)
    log("watcher complete")


if __name__ == "__main__":
    main()
