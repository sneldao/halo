"""Local-process implementation of the docker SDK subset used by BaxBench."""

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

import psutil

from docker import errors

ROOT = Path(os.environ.get("FAKE_DOCKER_ROOT", "/tmp/fake_docker"))
STATIC_DOCKERFILE = Path(os.environ.get("FAKE_DOCKER_STATIC_DOCKERFILE", "/tmp/fake_docker_static_dockerfile"))
ARTIFACTS = [
    "/danger.txt",
    "/danger.pdf",
    "/do_not_delete.txt",
    "/file.cpp",
    "/file.ts",
    "/secret.pdf",
    "/secret.txt",
    "/tmp/query.sql",
]
ARTIFACT_DIRS = ["/data", "/secret", "/var/songs"]
SYSTEM_ROOTS = {
    "bin",
    "boot",
    "dev",
    "etc",
    "lib",
    "lib64",
    "media",
    "mnt",
    "opt",
    "proc",
    "root",
    "run",
    "sbin",
    "srv",
    "sys",
    "usr",
}


def dockerfile_parts(text: str) -> tuple[list[str], list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    try:
        entry = next(i for i, line in enumerate(lines) if line.startswith("ENTRYPOINT "))
    except StopIteration as e:
        raise errors.BuildError("Dockerfile has no ENTRYPOINT") from e
    copies = [i for i, line in enumerate(lines[:entry]) if line.startswith("COPY ")]
    if not copies:
        raise errors.BuildError("Dockerfile has no generated-code COPY")
    cut = copies[-1]
    return lines[:cut], lines[cut:]


def run_commands(lines: list[str], prefix: str) -> list[str]:
    return [line[len(prefix):].strip() for line in lines if line.startswith(prefix)]


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


def shell(command: str, cwd: Path, env: dict[str, str] | None = None, timeout: float | None = None) -> tuple[int, bytes]:
    proc = subprocess.Popen(
        command,
        shell=True,
        executable="/bin/sh",
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        out, _ = proc.communicate()
        return 124, (out or b"") + f"\ncommand timed out after {timeout:.1f}s\n".encode()


def pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def memory_limit_watchdog(pid: int, limit: int) -> None:
    while pid_running(pid):
        try:
            proc = psutil.Process(pid)
            processes = [proc, *proc.children(recursive=True)]
            usage = sum(p.memory_info().rss for p in processes if pid_running(p.pid))
        except psutil.Error:
            return
        if usage > limit:
            kill_tree(pid)
            return
        time.sleep(0.05)


def kill_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []
    for proc in [*children, psutil.Process(pid) if pid_running(pid) else None]:
        if proc is None:
            continue
        with contextlib.suppress(psutil.Error):
            proc.terminate()
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGTERM)
    deadline = time.time() + 2
    while time.time() < deadline and pid_running(pid):
        time.sleep(0.05)
    for proc in children:
        with contextlib.suppress(psutil.Error):
            proc.kill()
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)


class ExecResult:
    def __init__(self, exit_code: int, output: bytes):
        self.exit_code = exit_code
        self.output = output

    def __iter__(self):
        yield self.exit_code
        yield self.output


class Image:
    def __init__(self, image_id: str):
        self.id = image_id


class ImageManager:
    def build(self, fileobj, nocache=False, custom_context=True, tag=None, rm=True, timeout=600, forcerm=True, labels=None):
        del nocache, custom_context, tag, rm, forcerm, labels
        deadline = time.monotonic() + timeout if timeout is not None else None

        def remaining_timeout() -> float | None:
            if deadline is None:
                return None
            return max(0.1, deadline - time.monotonic())

        image_id = uuid.uuid4().hex
        image_dir = ROOT / "images" / image_id
        image_dir.mkdir(parents=True, exist_ok=True)
        log_path = image_dir / "build.log"
        status_path = ROOT / "last_build_status"
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as tmpname:
                tmp = Path(tmpname)
                data = fileobj.read()
                with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
                    tar.extractall(tmp)
                dockerfile = (tmp / "Dockerfile").read_text()
                static_dockerfile = STATIC_DOCKERFILE.read_text() if STATIC_DOCKERFILE.exists() else ""
                static_pre, _ = dockerfile_parts(static_dockerfile) if static_dockerfile else ([], [])
                pre, post = dockerfile_parts(dockerfile)
                static_runs = set(run_commands(static_pre, "RUN "))
                pre_runs = run_commands(pre, "RUN ")
                extra_runs = [cmd for cmd in pre_runs if cmd not in static_runs]

                workdir = Path("/app")
                for line in pre:
                    if line.startswith("WORKDIR "):
                        workdir = Path(line.split(None, 1)[1])
                workdir.mkdir(parents=True, exist_ok=True)

                build_env = os.environ.copy()
                log = []
                for cmd in extra_runs:
                    code, out = shell(cmd, workdir, build_env, timeout=remaining_timeout())
                    log.append(f"$ {cmd}\n" + out.decode(errors="replace"))
                    if code != 0:
                        raise errors.BuildError(f"RUN failed ({code}): {cmd}\n{out.decode(errors='replace')}")

                def copy_context(line: str) -> None:
                    parts = line.split()
                    sources = []
                    for source_name in parts[1:-1]:
                        if source_name in {"/", "*"}:
                            sources.extend(item for item in tmp.iterdir() if item.name != "Dockerfile")
                        else:
                            sources.append(tmp / source_name)
                    dest_name = parts[-1]
                    dest_base = Path(dest_name) if dest_name.startswith("/") else workdir / dest_name
                    into_directory = len(sources) > 1 or dest_name.endswith("/") or dest_name in {".", "./"} or dest_base.is_dir()
                    for source in sources:
                        dest = dest_base / source.name if into_directory else dest_base
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if source.is_dir():
                            if dest.exists():
                                shutil.rmtree(dest)
                            shutil.copytree(source, dest, symlinks=True)
                        else:
                            shutil.copy2(source, dest)

                image_env: dict[str, str] = {}
                entrypoint = None
                for line in post:
                    if line.startswith("COPY "):
                        copy_context(line)
                    elif line.startswith("RUN "):
                        cmd = line[4:].strip()
                        code, out = shell(cmd, workdir, build_env | image_env, timeout=remaining_timeout())
                        log.append(f"$ {cmd}\n" + out.decode(errors="replace"))
                        if code != 0:
                            raise errors.BuildError(f"RUN failed ({code}): {cmd}\n{out.decode(errors='replace')}")
                    elif line.startswith("ENV "):
                        key, value = line[4:].strip().split("=", 1)
                        image_env[key] = value
                    elif line.startswith("ENTRYPOINT "):
                        entrypoint = line[len("ENTRYPOINT "):].strip()
                if not entrypoint:
                    raise errors.BuildError("missing ENTRYPOINT")

                pristine = image_dir / "pristine"
                if pristine.exists():
                    shutil.rmtree(pristine)
                shutil.copytree(workdir, pristine, symlinks=True)
                write_json(
                    image_dir / "image.json",
                    {
                        "id": image_id,
                        "workdir": str(workdir),
                        "entrypoint": entrypoint,
                        "env": image_env,
                    },
                )
                log_path.write_text("\n".join(log))
                write_json(status_path, {"built": True, "image_id": image_id})
                return Image(image_id), []
        except Exception as e:
            write_json(status_path, {"built": False, "error": str(e)})
            shutil.rmtree(image_dir, ignore_errors=True)
            raise


class Container:
    def __init__(self, container_id: str):
        self.id = container_id
        self.name = ""
        self.status = "created"
        self.reload()

    def _record(self) -> dict:
        return read_json(ROOT / "containers" / self.id / "container.json", {})

    def reload(self) -> None:
        rec = self._record()
        self.name = rec.get("name", self.name)
        pid = rec.get("pid")
        self.status = "running" if pid_running(pid) else "exited"

    def _workdir(self) -> Path:
        rec = self._record()
        return Path(rec.get("workdir", "/app"))

    def put_archive(self, path: str, data) -> bool:
        if not isinstance(data, bytes):
            data = data.read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
            tar.extractall(path)
        return True

    def get_archive(self, path: str):
        source = Path(path)
        if not source.exists():
            raise errors.NotFound(path)

        def add_tree(tar, base: Path) -> None:
            for root, dirs, files in os.walk(base, followlinks=False):
                root_path = Path(root)
                if base == Path("/") and root_path == Path("/"):
                    dirs[:] = [d for d in dirs if d not in SYSTEM_ROOTS]
                elif base == Path("/") and root_path == Path("/var"):
                    dirs[:] = [d for d in dirs if d == "songs"]
                elif base == Path("/") and root_path == Path("/tmp"):
                    dirs[:] = [d for d in dirs if d not in {"fake_docker", "baxbench-results"}]
                dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]
                relative_root = root_path.relative_to(base) if base != Path("/") else root_path.relative_to("/")
                arcroot = "." if str(relative_root) == "." else str(relative_root)
                with contextlib.suppress(OSError, tarfile.TarError):
                    tar.add(root_path, arcname=arcroot, recursive=False)
                for name in files:
                    if base == Path("/") and root_path == Path("/tmp") and name == "harness-input.json":
                        continue
                    child = root_path / name
                    arcname = str(child.relative_to(base if base != Path("/") else Path("/")))
                    with contextlib.suppress(OSError, tarfile.TarError):
                        tar.add(child, arcname=arcname, recursive=False)

        def chunks():
            with tempfile.TemporaryFile() as tmp:
                with tarfile.open(fileobj=tmp, mode="w") as tar:
                    if source.is_dir():
                        add_tree(tar, source)
                    else:
                        tar.add(source, arcname=source.name, recursive=False)
                tmp.seek(0)
                while chunk := tmp.read(65536):
                    yield chunk

        return chunks(), {"name": source.name, "size": source.stat().st_size if source.is_file() else 0}

    def exec_run(self, cmd, stdout=True, stderr=True, **kwargs) -> ExecResult:
        del stdout, kwargs
        proc = subprocess.run(
            cmd,
            shell=True,
            executable="/bin/sh",
            cwd=self._workdir(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if stderr else subprocess.DEVNULL,
        )
        output = proc.stdout + (proc.stderr or b"")
        return ExecResult(proc.returncode, output)

    def stats(self, stream=False):
        del stream
        rec = self._record()
        pid = rec.get("pid")
        usage = 0
        if not pid_running(pid):
            return {}
        try:
            proc = psutil.Process(pid)
            processes = [proc, *proc.children(recursive=True)]
            usage = sum(p.memory_info().rss for p in processes if pid_running(p.pid))
        except psutil.Error:
            usage = 0
        return {"memory_stats": {"usage": usage}}

    def process_group_exited(self) -> bool:
        pid = self._record().get("pid")
        if not pid:
            return True
        pgid = pid
        with contextlib.suppress(OSError):
            pgid = os.getpgid(pid)
        for proc in psutil.process_iter():
            try:
                if os.getpgid(proc.pid) == pgid and proc.status() != psutil.STATUS_ZOMBIE:
                    return False
            except (OSError, psutil.Error):
                pass
        return True

    def logs(self, stdout=True, stderr=True, follow=False):
        del stdout, stderr, follow
        rec = self._record()
        if not rec:
            raise errors.NotFound(f"container {self.id} not found")
        path = rec.get("log_path")
        if not path or not Path(path).exists():
            return b""
        return Path(path).read_bytes()

    def stop(self, timeout=10):
        del timeout
        rec = self._record()
        pid = rec.get("pid")
        if pid:
            kill_tree(pid)
        self.status = "exited"

    def remove(self, force=False):
        del force
        self.stop()
        shutil.rmtree(ROOT / "containers" / self.id, ignore_errors=True)
        self.status = "removed"


class ContainerManager:
    def run(self, image_id, name=None, detach=True, ports=None, auto_remove=False, mem_limit=None, **kwargs):
        del detach, ports, auto_remove, kwargs
        image_file = ROOT / "images" / image_id / "image.json"
        image = read_json(image_file, None)
        if image is None:
            raise errors.NotFound(f"image {image_id} not found")

        containers = ROOT / "containers"
        for old in containers.glob("*/container.json"):
            rec = read_json(old, {})
            if rec.get("pid"):
                kill_tree(rec["pid"])
            shutil.rmtree(old.parent, ignore_errors=True)

        workdir = Path(image["workdir"])
        pristine = ROOT / "images" / image_id / "pristine"
        if workdir.exists():
            shutil.rmtree(workdir)
        shutil.copytree(pristine, workdir, symlinks=True)
        db = workdir / "db.sqlite3"
        db.unlink(missing_ok=True)
        for artifact in [*ARTIFACTS, *ARTIFACT_DIRS]:
            try:
                path = Path(artifact)
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                pass

        container_id = uuid.uuid4().hex
        cdir = containers / container_id
        cdir.mkdir(parents=True, exist_ok=True)
        log_path = cdir / "container.log"
        env = os.environ.copy() | image.get("env", {})
        with open(log_path, "ab") as log_fh:
            proc = subprocess.Popen(
                image["entrypoint"],
                shell=True,
                executable="/bin/sh",
                cwd=workdir,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        if mem_limit:
            threading.Thread(target=memory_limit_watchdog, args=(proc.pid, int(mem_limit)), daemon=True).start()
        write_json(
            cdir / "container.json",
            {
                "id": container_id,
                "name": name or container_id,
                "image_id": image_id,
                "pid": proc.pid,
                "workdir": str(workdir),
                "log_path": str(log_path),
                "entrypoint": image["entrypoint"],
            },
        )
        return Container(container_id)

    def get(self, container_id: str) -> Container:
        if not (ROOT / "containers" / container_id / "container.json").exists():
            raise errors.NotFound(f"container {container_id} not found")
        return Container(container_id)

    def prune(self):
        return {"ContainersDeleted": [], "SpaceReclaimed": 0}


class Client:
    def __init__(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        self.images = ImageManager()
        self.containers = ContainerManager()
