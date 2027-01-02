"""Headless ComfyUI server lifecycle management (127.0.0.1:8188)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

import requests

from .constants import (
    DEFAULT_COMFY_HOST,
    DEFAULT_COMFY_PORT,
    NODE_ADD_GUIDE,
    NODE_CREATE_VIDEO,
    NODE_IMAGE_TO_VIDEO,
    NODE_LATENT_UPSCALE,
    NODE_LORA_LOADER_MODEL_ONLY,
    NODE_REFERENCE_TO_VIDEO,
    NODE_SAVE_VIDEO,
    NODE_SIGMA_SHIFT,
)
from .gpu_profile import GPUProfile
from .manifest import VideoJob


HEADLESS_WEB_ROOT_NAME = "web_headless"


class ComfyServerError(RuntimeError):
    """Raised when headless ComfyUI fails to start, become healthy, or expose required nodes."""


def required_node_types_for_jobs(jobs: Iterable[VideoJob]) -> list[str]:
    """Return ComfyUI node class_types that must be installed to execute `jobs`."""
    job_list = list(jobs)
    nodes: set[str] = {NODE_CREATE_VIDEO, NODE_SAVE_VIDEO}
    if any(j.mode in ("t2v", "i2v", "fl2v", "mid_peak") for j in job_list):
        nodes.add(NODE_IMAGE_TO_VIDEO)
    if any(j.mode == "r2v" for j in job_list):
        nodes.add(NODE_REFERENCE_TO_VIDEO)
    if any(j.continue_from_prev for j in job_list):
        nodes.add(NODE_ADD_GUIDE)
    if any(j.refine_upscale for j in job_list):
        nodes.add(NODE_LATENT_UPSCALE)
    if any(j.turbo != "off" for j in job_list):
        nodes.add(NODE_LORA_LOADER_MODEL_ONLY)
        nodes.add(NODE_SIGMA_SHIFT)
    return sorted(nodes)


class ComfyUIServer:
    """Manages a local headless ComfyUI subprocess listening on 127.0.0.1."""

    def __init__(
        self,
        comfy_dir: Path,
        *,
        host: str = DEFAULT_COMFY_HOST,
        port: int = DEFAULT_COMFY_PORT,
        python_executable: str | None = None,
        gpu_profile: GPUProfile | None = None,
        extra_args: Iterable[str] = (),
        log_path: Path | None = None,
        startup_timeout: float = 180.0,
    ) -> None:
        self.comfy_dir = comfy_dir
        self.host = host
        self.port = port
        self.python_executable = python_executable or sys.executable
        self.gpu_profile = gpu_profile
        self.extra_args = list(extra_args)
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.headless_web_root = self.comfy_dir / HEADLESS_WEB_ROOT_NAME
        self._proc: subprocess.Popen[str] | None = None
        self._log_file = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _has_custom_front_end_root(self) -> bool:
        return any(
            arg == "--front-end-root" or arg.startswith("--front-end-root=")
            for arg in self.extra_args
        )

    def build_command(self) -> list[str]:
        main_py = self.comfy_dir / "main.py"
        cmd = [
            self.python_executable,
            str(main_py),
            "--listen",
            self.host,
            "--port",
            str(self.port),
            "--disable-auto-launch",
            "--disable-metadata",
        ]
        # ComfyUI >= 0.30.0 exits if comfyui-frontend-package is absent and
        # --front-end-root is unset. Passing an empty directory bypasses
        # FrontendManager.init_frontend() while keeping all API endpoints working.
        if not self._has_custom_front_end_root():
            cmd.extend(["--front-end-root", str(self.headless_web_root)])
        if self.gpu_profile is not None:
            cmd.extend(self.gpu_profile.comfy_extra_args)
        cmd.extend(self.extra_args)
        return cmd

    def is_running_healthy(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/system_stats", timeout=3.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def start(self, *, log: Callable[[str], None] = print) -> None:
        if self.is_running_healthy():
            log(f"[comfy] reusing already-healthy ComfyUI at {self.base_url}")
            return

        main_py = self.comfy_dir / "main.py"
        if not main_py.is_file():
            raise ComfyServerError(
                f"ComfyUI main.py not found at {main_py}. Run scripts/colab_bootstrap.sh first."
            )

        if not self._has_custom_front_end_root():
            self.headless_web_root.mkdir(parents=True, exist_ok=True)

        cmd = self.build_command()
        log(f"[comfy] starting headless server: {' '.join(cmd)}")

        stdout_target = subprocess.DEVNULL
        stderr_target = subprocess.STDOUT
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("a", encoding="utf-8")
            stdout_target = self._log_file

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.comfy_dir),
            stdout=stdout_target,
            stderr=stderr_target,
            text=True,
        )
        self.wait_ready(log=log)

    def wait_ready(self, *, log: Callable[[str], None] = print) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = self._read_log_tail()
                raise ComfyServerError(
                    f"ComfyUI exited prematurely with code {self._proc.returncode}.\n{tail}"
                )
            if self.is_running_healthy():
                log(f"[comfy] server ready at {self.base_url}")
                return
            time.sleep(1.0)
        raise ComfyServerError(
            f"Timed out after {self.startup_timeout}s waiting for ComfyUI at {self.base_url}"
        )

    def verify_required_nodes(self, required_nodes: Iterable[str]) -> None:
        """Query /object_info and fail clearly if ComfyUI < 0.30.0 or a required node is missing."""
        needed = sorted(set(required_nodes))
        if not needed:
            return
        try:
            resp = requests.get(f"{self.base_url}/object_info", timeout=30.0)
            resp.raise_for_status()
            available = set(resp.json().keys())
        except Exception as exc:
            raise ComfyServerError(f"Failed to query ComfyUI /object_info: {exc}") from exc

        missing = [n for n in needed if n not in available]
        if missing:
            hint = ""
            if NODE_ADD_GUIDE in missing:
                hint = (
                    " (continue_from_prev requires native ComfyUI >= 0.30.0 MiniMaxH3AddGuide; "
                    "update ComfyUI or install the required continuation node)"
                )
            raise ComfyServerError(
                f"ComfyUI is missing required MiniMax H3 node(s): {missing}. "
                f"Ensure ComfyUI >= 0.30.0 is installed.{hint}"
            )

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def _read_log_tail(self, max_chars: int = 2000) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:]
