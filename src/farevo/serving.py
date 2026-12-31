"""The vLLM server that runs next to the agent: what the GPUs are, and how to start and stop it."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Gpu:
    name: str
    memory_mib: int
    driver: str


def _output(command: list[str], timeout_s: float = 60.0) -> str | None:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def gpus() -> list[Gpu]:
    text = _output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    found: list[Gpu] = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            found.append(Gpu(parts[0], int(parts[1]), parts[2]))
    return found


def driver_cuda_version() -> str | None:
    """The highest CUDA version the installed driver supports, as ``nvidia-smi`` reports it."""
    for line in (_output(["nvidia-smi"]) or "").splitlines():
        if "CUDA Version:" in line:
            return line.split("CUDA Version:", 1)[1].split()[0]
    return None


def package_version(python: str, package: str) -> str | None:
    """The version of ``package`` installed for the interpreter ``python`` (None if it is not installed)."""
    code = f"import importlib.metadata as m; print(m.version({package!r}))"
    text = _output([python, "-c", code], timeout_s=120.0)
    return text.strip() if text else None


@dataclass(frozen=True)
class ServerSettings:
    model: str  # the name requests use: stable across sessions, whatever the files' location
    model_path: str  # Hugging Face id, or a directory (such as an attached Kaggle model)
    port: int = 8000
    revision: str | None = None  # Hugging Face commit to load (only when model_path is the id)
    dtype: str = "float16"  # a T4 has no bfloat16
    tensor_parallel: int = 1
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.90
    extra_args: tuple[str, ...] = ()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


def vllm_command(vllm_bin: str, settings: ServerSettings) -> list[str]:
    command = [
        vllm_bin,
        "serve",
        settings.model_path,
        "--served-model-name",
        settings.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(settings.port),
        "--dtype",
        settings.dtype,
        "--tensor-parallel-size",
        str(settings.tensor_parallel),
        "--max-model-len",
        str(settings.max_model_len),
        "--gpu-memory-utilization",
        str(settings.gpu_memory_utilization),
    ]
    if settings.revision and settings.model_path == settings.model:
        command += ["--revision", settings.revision]
    return command + list(settings.extra_args)


def start(
    command: list[str], log_path: Path, pid_path: Path, env: Mapping[str, str] | None = None
) -> subprocess.Popen[bytes]:
    """Start the server in its own process group, so it outlives this command; its output goes to ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, **(env or {})},
            start_new_session=True,
        )
    pid_path.write_text(str(process.pid), encoding="utf-8")
    return process


def log_tail(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def wait_until_ready(
    base_url: str,
    process: subprocess.Popen[bytes],
    log_path: Path,
    *,
    timeout_s: float = 1800.0,
    poll_s: float = 5.0,
) -> None:
    """Block until the server lists its model; raise with the end of its log if it dies or takes too long."""
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=10.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                msg = (
                    f"the model server exited with code {process.returncode}:\n{log_tail(log_path)}"
                )
                raise RuntimeError(msg)
            try:
                if client.get(f"{base_url}/models").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(poll_s)
    msg = f"the model server was not ready after {timeout_s:.0f} s:\n{log_tail(log_path)}"
    raise TimeoutError(msg)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def stop(pid_path: Path, *, grace_s: float = 60.0) -> bool:
    """Stop the server recorded in ``pid_path`` (and its workers). Returns False when there was none to stop."""
    if not pid_path.exists():
        return False
    pid = int(pid_path.read_text(encoding="utf-8").strip())
    try:
        if sys.platform == "win32":
            os.kill(pid, signal.SIGTERM)  # ends it at once; signal 0 would send Ctrl+C here
        else:
            os.killpg(pid, signal.SIGTERM)
    except OSError:
        pid_path.unlink(missing_ok=True)
        return False
    if sys.platform != "win32":  # give it time to free the GPUs, then insist
        deadline = time.monotonic() + grace_s
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(1.0)
        if _alive(pid):
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)
    pid_path.unlink(missing_ok=True)
    return True


def resolved_revision(model: str, hf_home: Path | None = None) -> str | None:
    """The commit of the ``main`` branch that Hugging Face downloaded for ``model``, if it is in the cache."""
    home = hf_home or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    ref = home / "hub" / f"models--{model.replace('/', '--')}" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None
