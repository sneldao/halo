"""Locate or clone the pinned upstream BaxBench checkout."""

import subprocess
from pathlib import Path

BAXBENCH_COMMIT = "de885cd93d561682e203a5a0d57c33b08aac6f5e"
BAXBENCH_URL = "https://github.com/logic-star-ai/baxbench"
DEFAULT_BAXBENCH = Path.home() / ".cache" / "secure-backends" / f"baxbench-{BAXBENCH_COMMIT[:12]}"


def git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def require_baxbench(path: Path) -> Path:
    path = path.expanduser()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", BAXBENCH_URL, str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        git(path, "checkout", BAXBENCH_COMMIT)
    if not (path / ".git").exists():
        raise RuntimeError(f"BaxBench path is not a git checkout: {path}")
    head = git(path, "rev-parse", "HEAD")
    if head != BAXBENCH_COMMIT:
        raise RuntimeError(f"BaxBench checkout {path} is at {head}, expected {BAXBENCH_COMMIT}")
    dirty = git(path, "status", "--porcelain")
    if dirty:
        raise RuntimeError(f"BaxBench checkout {path} is dirty:\n{dirty}")
    return path
