"""Tests for real-time progress bar formatting, flush=True logging, and stage timing notifications."""

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path

from PIL import Image

from colab_h3_runner.constants import (
    EXIT_OK,
    NODE_CREATE_VIDEO,
    NODE_IMAGE_TO_VIDEO,
    NODE_LATENT_UPSCALE,
    NODE_SAMPLER_CUSTOM_ADVANCED,
    NODE_SAVE_VIDEO,
    NODE_VAE_DECODE,
    NODE_VAE_DECODE_AUDIO,
)
from colab_h3_runner.gpu_profile import build_gpu_profile
from colab_h3_runner.runner import (
    SegmentProgressTracker,
    default_log,
    format_duration,
    format_progress_bar,
    run_batch,
)


def test_default_log_flushes_stdout(monkeypatch) -> None:
    flushed = []

    class TrackingStream(io.StringIO):
        def flush(self) -> None:
            flushed.append(True)
            super().flush()

    stream = TrackingStream()
    monkeypatch.setattr("sys.stdout", stream)

    default_log("hello colab")

    assert stream.getvalue() == "hello colab\n"
    assert flushed == [True]
    assert inspect.signature(run_batch).parameters["log"].default is default_log


def test_format_duration() -> None:
    assert format_duration(0) == "0s"
    assert format_duration(12.4) == "12s"
    assert format_duration(72.0) == "1m12s"
    assert format_duration(78.0) == "1m18s"
    assert format_duration(3725.0) == "1h02m05s"


def test_format_progress_bar_matches_expected_layout() -> None:
    line = format_progress_bar(12, 25, 72.0)
    assert line == "[█████░░░░░] 48% (12/25) | elapsed 1m12s | ETA 1m18s"

    done_line = format_progress_bar(25, 25, 150.0)
    assert done_line == "[██████████] 100% (25/25) | elapsed 2m30s | ETA 0s"

    step1_line = format_progress_bar(1, 25, 6.0)
    assert step1_line == "[░░░░░░░░░░] 4% (1/25) | elapsed 6s | ETA 2m24s"

    zero_elapsed = format_progress_bar(1, 25, 0.0)
    assert zero_elapsed == "[░░░░░░░░░░] 4% (1/25) | elapsed 0s | ETA --"


def test_comfy_client_dispatches_websocket_progress_and_node_start(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    import types
    from colab_h3_runner.comfy_client import ComfyUIClient

    messages = iter(
        [
            json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": "1"}}),
            json.dumps({"type": "progress", "data": {"prompt_id": "p1", "value": 1, "max": 2}}),
            json.dumps({"type": "progress", "data": {"prompt_id": "p1", "value": 2, "max": 2}}),
            json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": "2"}}),
            json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": None}}),
        ]
    )

    class FakeWS:
        def settimeout(self, _t: float) -> None:
            pass

        def connect(self, _url: str) -> None:
            pass

        def recv(self) -> str:
            return next(messages)

        def close(self) -> None:
            pass

    fake_ws_mod = types.SimpleNamespace(
        WebSocket=FakeWS,
        WebSocketTimeoutException=TimeoutError,
    )
    monkeypatch.setitem(sys.modules, "websocket", fake_ws_mod)

    client = ComfyUIClient()
    monkeypatch.setattr(client, "queue_prompt", lambda _g: "p1")
    monkeypatch.setattr(
        client,
        "get_history",
        lambda _pid: {"outputs": {"3": {"videos": [{"filename": "out.mp4"}]}}},
    )
    monkeypatch.setattr(
        client,
        "download_output_video",
        lambda _info, dst: (dst.write_bytes(b"ok"), dst)[1],
    )

    graph = {
        "1": {"class_type": NODE_SAMPLER_CUSTOM_ADVANCED, "inputs": {}},
        "2": {"class_type": NODE_VAE_DECODE, "inputs": {}},
    }
    nodes: list[tuple[str, str]] = []
    steps: list[tuple[int, int]] = []
    out = tmp_path / "out.mp4"

    client.run_workflow(
        graph,
        out,
        on_progress=lambda s, t: steps.append((s, t)),
        on_node_start=lambda nid, ct: nodes.append((nid, ct)),
    )

    assert steps == [(1, 2), (2, 2)]
    assert nodes == [
        ("1", NODE_SAMPLER_CUSTOM_ADVANCED),
        ("2", NODE_VAE_DECODE),
        ("", ""),
    ]


def test_segment_progress_tracker_logs_every_step_single_pass() -> None:
    logs: list[str] = []
    now = [100.0]
    tracker = SegmentProgressTracker(
        tag="v01_shot",
        log=logs.append,
        clock=lambda: now[0],
    )

    for step in range(1, 6):
        now[0] += 6.0
        tracker.on_progress(step, 5)

    assert len(logs) == 5
    assert "[v01_shot] [██░░░░░░░░] 20% (1/5) | elapsed 6s | ETA 24s" in logs[0]
    assert "[v01_shot] [██████████] 100% (5/5) | elapsed 30s | ETA 0s" in logs[4]


def test_segment_progress_tracker_mid_peak_part_labels() -> None:
    logs: list[str] = []
    now = [0.0]
    p1 = SegmentProgressTracker(
        tag="v01_peak",
        part_label="Part 1",
        log=logs.append,
        clock=lambda: now[0],
    )
    now[0] = 5.0
    p1.on_progress(1, 2)

    p2 = SegmentProgressTracker(
        tag="v01_peak",
        part_label="Part 2",
        log=logs.append,
        clock=lambda: now[0],
    )
    now[0] = 10.0
    p2.on_progress(1, 2)

    assert any("[v01_peak | Part 1]" in line and "(1/2)" in line for line in logs)
    assert any("[v01_peak | Part 2]" in line and "(1/2)" in line for line in logs)


def test_segment_progress_tracker_refine_upscale_pass1_and_pass2() -> None:
    logs: list[str] = []
    now = [0.0]
    tracker = SegmentProgressTracker(
        tag="v03_up",
        part_label="Part 1",
        refine_upscale=True,
        log=logs.append,
        clock=lambda: now[0],
    )

    tracker.on_node_start("10", NODE_SAMPLER_CUSTOM_ADVANCED)
    for step in range(1, 5):
        now[0] += 5.0
        tracker.on_progress(step, 4)

    tracker.on_node_start("11", NODE_LATENT_UPSCALE)
    now[0] += 3.0
    tracker.on_node_start("12", NODE_SAMPLER_CUSTOM_ADVANCED)
    for step in range(1, 3):
        now[0] += 4.0
        tracker.on_progress(step, 2)

    tracker.finish()

    assert any("[v03_up | Part 1 | Pass 1]" in line and "(4/4)" in line for line in logs)
    assert any("[v03_up | Part 1 | Pass 2]" in line and "(1/2)" in line and "elapsed 4s | ETA 4s" in line for line in logs)
    assert any("[v03_up | Part 1 | Pass 2]" in line and "(2/2)" in line and "elapsed 8s | ETA 0s" in line for line in logs)


def test_segment_progress_tracker_stage_notifications_with_elapsed() -> None:
    logs: list[str] = []
    now = [0.0]
    tracker = SegmentProgressTracker(
        tag="v02_stage",
        log=logs.append,
        clock=lambda: now[0],
    )

    tracker.on_node_start("1", NODE_IMAGE_TO_VIDEO)
    now[0] += 10.0
    tracker.on_node_start("2", NODE_SAMPLER_CUSTOM_ADVANCED)
    now[0] += 20.0
    tracker.on_progress(1, 1)
    tracker.on_node_start("3", NODE_VAE_DECODE)
    now[0] += 15.0
    tracker.on_node_start("4", NODE_VAE_DECODE_AUDIO)
    now[0] += 2.0
    tracker.on_node_start("5", NODE_CREATE_VIDEO)
    now[0] += 3.0
    tracker.on_node_start("6", NODE_SAVE_VIDEO)
    now[0] += 1.0
    tracker.on_node_start("", "")

    joined = "\n".join(logs)
    assert "Video VAE" in joined and "15.0s" in joined
    assert "Audio VAE" in joined and "2.0s" in joined
    assert "MP4" in joined and "4.0s" in joined


def test_end_to_end_mid_peak_logs_progress_stages_stitch_and_atomic_write(
    tmp_path: Path, monkeypatch
) -> None:
    ws = tmp_path / "heroine_studio"
    ws.mkdir()
    img_path = ws / "frames" / "peak.png"
    img_path.parent.mkdir(parents=True)
    Image.new("RGB", (1280, 720), (80, 90, 100)).save(img_path, format="PNG")

    manifest_path = ws / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "heroine_studio_h3_video_v1",
                "stage": "test/stage",
                "defaults": {
                    "mode": "fl2v",
                    "width": 1280,
                    "height": 704,
                    "fps": 24,
                    "frames": 73,
                    "steps": 4,
                    "cfg": 1.0,
                    "audio_mode": "generate",
                    "frame_fit": "strict_16_9",
                    "out_dir": "videos",
                },
                "jobs": [
                    {
                        "tag": "v01_peak",
                        "mode": "mid_peak",
                        "start_frame": None,
                        "peak_frame": "frames/peak.png",
                        "end_frame": None,
                        "pre_prompt": "Leap upward.",
                        "post_prompt": "Land softly.",
                        "pre_frames": 73,
                        "post_frames": 73,
                        "seed": 42,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class FakeServer:
        def __init__(self, **_kw):
            pass

        def start(self, log=default_log):
            pass

        def verify_required_nodes(self, nodes):
            pass

        def stop(self):
            pass

    class FakeClient:
        def __init__(self, **_kw):
            pass

        def upload_image(self, path: Path) -> str:
            return path.name

        def run_workflow(self, graph: dict, dst_path: Path, *, on_progress=None, on_node_start=None) -> Path:
            if on_node_start:
                on_node_start("1", NODE_SAMPLER_CUSTOM_ADVANCED)
            if on_progress:
                for step in range(1, 5):
                    on_progress(step, 4)
            if on_node_start:
                on_node_start("2", NODE_VAE_DECODE)
                on_node_start("3", NODE_VAE_DECODE_AUDIO)
                on_node_start("", "")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(b"fake-video-bytes")
            return dst_path

    def fake_stitch(p1: Path, p2: Path, out: Path, **_kw) -> Path:
        out.write_bytes(p1.read_bytes() + p2.read_bytes())
        return out

    monkeypatch.setattr("colab_h3_runner.runner.stitch_mid_peak_videos", fake_stitch)

    logs: list[str] = []
    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "manifest.json",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
        ],
        server_factory=lambda **kw: FakeServer(**kw),
        client_factory=lambda **kw: FakeClient(**kw),
        gpu_detector=lambda **_: build_gpu_profile("NVIDIA A100-SXM4-80GB", 81920, "8.0", sage_attention=False),
        weight_stager=lambda *a, **kw: {},
        log=logs.append,
    )

    assert code == EXIT_OK
    joined = "\n".join(logs)
    assert "[v01_peak | Part 1]" in joined
    assert "[v01_peak | Part 2]" in joined
    assert "(1/4)" in joined and "(4/4)" in joined
    assert "Video VAE" in joined
    assert "Audio VAE" in joined
    assert "ffmpeg" in joined
    assert "atomic" in joined.lower() or "writing output" in joined.lower()
