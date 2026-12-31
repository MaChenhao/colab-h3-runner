"""ComfyUI HTTP + WebSocket API client (/upload/image, /prompt, /history, /view)."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

import requests

from .constants import DEFAULT_COMFY_HOST, DEFAULT_COMFY_PORT


class ComfyExecutionError(RuntimeError):
    """Raised when a ComfyUI prompt fails to queue, execute, or produce a video output."""


class ComfyUIClient:
    """Client for headless ComfyUI HTTP and WebSocket endpoints."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_COMFY_HOST,
        port: int = DEFAULT_COMFY_PORT,
        comfy_input_dir: Path | None = None,
        request_timeout: float = 60.0,
        execution_timeout: float = 3600.0,
    ) -> None:
        self.host = host
        self.port = port
        self.comfy_input_dir = comfy_input_dir
        self.request_timeout = request_timeout
        self.execution_timeout = execution_timeout
        self.client_id = str(uuid.uuid4())

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/ws?clientId={self.client_id}"

    def upload_image(self, image_path: Path, *, subfolder: str = "") -> str:
        """Upload an image via POST /upload/image and return the server-side input filename."""
        with image_path.open("rb") as fh:
            files = {"image": (image_path.name, fh, "application/octet-stream")}
            data = {"overwrite": "true", "type": "input"}
            if subfolder:
                data["subfolder"] = subfolder
            resp = requests.post(
                f"{self.base_url}/upload/image",
                files=files,
                data=data,
                timeout=self.request_timeout,
            )
        if resp.status_code != 200:
            raise ComfyExecutionError(
                f"Failed to upload {image_path} via /upload/image: HTTP {resp.status_code} {resp.text}"
            )
        payload = resp.json()
        name = payload.get("name", image_path.name)
        sub = payload.get("subfolder", "")
        return f"{sub}/{name}" if sub else name

    def stage_media_input(self, media_path: Path, *, prefix: str = "h3_ref") -> str:
        """Stage a video or audio file into ComfyUI's input directory for LoadVideo/LoadAudio.

        Prefers direct local copy into `comfy_input_dir` when running on the same host (zero HTTP
        overhead for large clips), falling back to POST /upload/image.
        """
        unique_name = f"{prefix}_{uuid.uuid4().hex[:8]}_{media_path.name}"
        if self.comfy_input_dir is not None:
            self.comfy_input_dir.mkdir(parents=True, exist_ok=True)
            dst = self.comfy_input_dir / unique_name
            shutil.copy2(media_path, dst)
            return unique_name
        return self.upload_image(media_path)

    def queue_prompt(self, prompt_graph: dict[str, Any]) -> str:
        """Submit an API prompt graph via POST /prompt and return prompt_id."""
        body = {"prompt": prompt_graph, "client_id": self.client_id}
        resp = requests.post(
            f"{self.base_url}/prompt",
            json=body,
            timeout=self.request_timeout,
        )
        if resp.status_code != 200:
            raise ComfyExecutionError(
                f"POST /prompt rejected: HTTP {resp.status_code} {resp.text}"
            )
        payload = resp.json()
        if payload.get("node_errors"):
            raise ComfyExecutionError(
                f"ComfyUI node validation errors: {json.dumps(payload['node_errors'], ensure_ascii=False)}"
            )
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise ComfyExecutionError(f"POST /prompt response missing prompt_id: {payload}")
        return str(prompt_id)

    def wait_for_prompt(
        self,
        prompt_id: str,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        on_node_start: Callable[[str | None], None] | None = None,
    ) -> dict[str, Any]:
        """Wait for prompt completion via WebSocket (with /history fallback) and return history entry."""
        try:
            import websocket  # type: ignore[import-untyped]
        except ImportError:
            return self._poll_history(prompt_id)

        ws = websocket.WebSocket()
        ws.settimeout(30.0)
        deadline = time.monotonic() + self.execution_timeout
        try:
            ws.connect(self.ws_url)
            while time.monotonic() < deadline:
                try:
                    raw_msg = ws.recv()
                except websocket.WebSocketTimeoutException:
                    # Periodically check /history in case the completion event arrived before connect
                    entry = self.get_history(prompt_id)
                    if entry is not None:
                        return entry
                    continue
                if isinstance(raw_msg, bytes):
                    continue
                msg = json.loads(raw_msg)
                msg_type = msg.get("type")
                data = msg.get("data") or {}
                if msg_type == "progress" and data.get("prompt_id") == prompt_id:
                    if on_progress is not None:
                        on_progress(int(data.get("value", 0)), int(data.get("max", 0)))
                elif msg_type == "execution_error" and data.get("prompt_id") == prompt_id:
                    raise ComfyExecutionError(
                        f"ComfyUI execution error on node {data.get('node_id')} "
                        f"({data.get('node_type')}): {data.get('exception_message', data)}"
                    )
                elif msg_type == "executing" and data.get("prompt_id") == prompt_id:
                    node_id = data.get("node")
                    if on_node_start is not None:
                        on_node_start(str(node_id) if node_id is not None else None)
                    if node_id is None:
                        break
        finally:
            try:
                ws.close()
            except Exception:
                pass

        return self._poll_history(prompt_id, timeout=30.0)

    def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        resp = requests.get(
            f"{self.base_url}/history/{prompt_id}",
            timeout=self.request_timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        return payload.get(prompt_id)

    def _poll_history(self, prompt_id: str, *, timeout: float | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + (timeout if timeout is not None else self.execution_timeout)
        while time.monotonic() < deadline:
            entry = self.get_history(prompt_id)
            if entry is not None:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise ComfyExecutionError(
                        f"ComfyUI prompt {prompt_id} failed: {status.get('messages')}"
                    )
                if entry.get("outputs"):
                    return entry
            time.sleep(1.0)
        raise ComfyExecutionError(f"Timed out waiting for ComfyUI history for prompt {prompt_id}")

    @staticmethod
    def extract_output_video_info(history_entry: dict[str, Any]) -> dict[str, str]:
        """Extract the saved video metadata {filename, subfolder, type} from a /history entry."""
        outputs = history_entry.get("outputs") or {}
        for _node_id, node_out in outputs.items():
            for key in ("images", "videos", "gifs"):
                items = node_out.get(key)
                if not isinstance(items, list):
                    continue
                for item in items:
                    filename = item.get("filename", "")
                    if filename.lower().endswith((".mp4", ".webm", ".mkv", ".mov")):
                        return {
                            "filename": filename,
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        }
        raise ComfyExecutionError(
            f"No video output found in ComfyUI history outputs: {list(outputs.keys())}"
        )

    def download_output_video(self, video_info: dict[str, str], dst_path: Path) -> Path:
        """Stream-download a generated video via GET /view into `dst_path`."""
        query = urlencode(
            {
                "filename": video_info["filename"],
                "subfolder": video_info.get("subfolder", ""),
                "type": video_info.get("type", "output"),
            }
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(
            f"{self.base_url}/view?{query}",
            stream=True,
            timeout=max(self.request_timeout, 300.0),
        ) as resp:
            resp.raise_for_status()
            with dst_path.open("wb") as out_fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out_fh.write(chunk)

        if not dst_path.is_file() or dst_path.stat().st_size == 0:
            raise ComfyExecutionError(f"Downloaded video file is empty: {dst_path}")
        return dst_path

    def run_workflow(
        self,
        prompt_graph: dict[str, Any],
        dst_path: Path,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        on_node_start: Callable[[str, str], None] | None = None,
    ) -> Path:
        """Queue prompt, wait for completion, and download the resulting MP4 to `dst_path`."""
        prompt_id = self.queue_prompt(prompt_graph)

        def _dispatch_node(node_id: str | None) -> None:
            if on_node_start is None:
                return
            if node_id is None:
                on_node_start("", "")
                return
            node_info = prompt_graph.get(node_id) or {}
            class_type = str(node_info.get("class_type", ""))
            on_node_start(node_id, class_type)

        history = self.wait_for_prompt(
            prompt_id,
            on_progress=on_progress,
            on_node_start=_dispatch_node if on_node_start is not None else None,
        )
        video_info = self.extract_output_video_info(history)
        return self.download_output_video(video_info, dst_path)
