"""End-to-end offline CLI tests: --dry-run, skip-existing, atomic writes, failures.jsonl, exit codes 0/1/2, auto-unassign."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from colab_h3_runner.comfy_client import ComfyExecutionError
from colab_h3_runner.comfy_server import ComfyServerError
from colab_h3_runner.constants import EXIT_FATAL_ERROR, EXIT_OK, EXIT_PARTIAL_FAILURE
from colab_h3_runner.gpu_profile import build_gpu_profile
from colab_h3_runner.runner import run_batch


def _create_png(path: Path, w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (100, 120, 140)).save(path, format="PNG")


def _setup_workspace(tmp_path: Path, *, bad_4_3: bool = False) -> tuple[Path, Path]:
    ws = tmp_path / "heroine_studio"
    ws.mkdir()
    _create_png(ws / "frames/v01_peak.png", 1024 if bad_4_3 else 1280, 768 if bad_4_3 else 720)
    _create_png(ws / "frames/v02_end.png", 1280, 720)
    _create_png(ws / "refs/char.png", 1024, 1024)

    manifest_path = ws / "queues" / "stage21.json"
    manifest_path.parent.mkdir(parents=True)
    manifest = {
        "schema": "heroine_studio_h3_video_v1",
        "stage": "ballet/stage21",
        "defaults": {
            "mode": "fl2v",
            "width": 1280,
            "height": 704,
            "fps": 24,
            "frames": 73,
            "steps": 25,
            "cfg": 1.0,
            "audio_mode": "generate",
            "frame_fit": "strict_16_9",
            "refine_upscale": False,
            "out_dir": "videos",
        },
        "jobs": [
            {
                "tag": "v01_peak",
                "mode": "mid_peak",
                "start_frame": None,
                "peak_frame": "frames/v01_peak.png",
                "end_frame": None,
                "pre_prompt": "Gather momentum toward leap.",
                "post_prompt": "Land gracefully on stone steps.",
                "pre_frames": 73,
                "post_frames": 73,
                "seed": 1001,
            },
            {
                "tag": "v02_end_only",
                "mode": "fl2v",
                "start_frame": None,
                "end_frame": "frames/v02_end.png",
                "prompt": "Wind sweeps across lanterns toward the final pose.",
                "seed": 1002,
            },
            {
                "tag": "v03_r2v",
                "mode": "r2v",
                "prompt": "<Picture 1> spins slowly under rain.",
                "ref_images": ["refs/char.png"],
                "refine_upscale": True,
                "seed": 1003,
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ws, manifest_path


def test_dry_run_end_to_end_filters_weights_by_indices_and_skip_existing(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path)
    summary_path = tmp_path / "summary.json"
    comfy_dir = tmp_path / "ComfyUI"

    # Pre-create v02 output so --skip-existing skips it
    existing = ws / "videos" / "v02_end_only.mp4"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"already-done")

    # Select indices 1-2 only (excludes r2v + refine_upscale in job 3!)
    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--indices",
            "1-2",
            "--skip-existing",
            "--comfy-dir",
            str(comfy_dir),
            "--summary-json",
            str(summary_path),
            "--dry-run",
        ],
        gpu_detector=lambda **_: build_gpu_profile("NVIDIA A100-SXM4-80GB", 81920, "8.0", sage_attention=False),
        log=lambda _: None,
    )
    assert code == EXIT_OK

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["counts"]["skipped"] == 1
    assert summary["counts"]["dry_run"] == 1
    # Must NOT include ref2va or latent_upscaler because job 3 was excluded by --indices
    roles = {f["role"] for f in summary["weight_plan"]["files"]}
    assert "fl2va_unet" in roles
    assert "ref2va_unet" not in roles
    assert "latent_upscaler" not in roles
    assert summary["weight_plan"]["quant"] == "pruned_bf16"


def test_dry_run_rejects_4_3_keyframe_with_exit_code_2(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path, bad_4_3=True)
    unassign_called = []

    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
            "--dry-run",
            "--auto-unassign",
        ],
        unassign_fn=lambda **kw: unassign_called.append(True) or False,
        log=lambda _: None,
    )
    assert code == EXIT_FATAL_ERROR
    # Even on fatal preflight error, --auto-unassign MUST fire in outermost finally
    assert unassign_called == [True]


def test_dry_run_rejects_model_cache_inside_workspace(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path)
    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
            "--model-cache-dir",
            str(ws / "bad_cache"),
            "--dry-run",
        ],
        log=lambda _: None,
    )
    assert code == EXIT_FATAL_ERROR


def test_partial_failure_logs_jsonl_returns_exit_1_and_commits_succeeded_jobs(
    tmp_path: Path, monkeypatch
) -> None:
    ws, manifest_path = _setup_workspace(tmp_path)
    summary_path = tmp_path / "run_summary.json"
    comfy_dir = tmp_path / "ComfyUI"
    unassign_called = []

    # Pre-create job 2 so it's skipped
    (ws / "videos").mkdir(parents=True)
    (ws / "videos" / "v02_end_only.mp4").write_bytes(b"existing-mp4")

    class FakeServer:
        def __init__(self, **_kw):
            self.stopped = False

        def start(self, log=print):
            pass

        def verify_required_nodes(self, nodes):
            pass

        def stop(self):
            self.stopped = True

    class FakeClient:
        def __init__(self, **_kw):
            pass

        def upload_image(self, path: Path) -> str:
            return path.name

        def stage_media_input(self, path: Path, **_kw) -> str:
            return path.name

        def run_workflow(self, graph: dict, dst_path: Path, **_kw) -> Path:
            # Fail job 3 (r2v), succeed job 1 (mid_peak part1 & part2)
            save_prefix = next(
                n["inputs"]["filename_prefix"]
                for n in graph.values()
                if n["class_type"] == "SaveVideo"
            )
            if "v03_r2v" in save_prefix:
                raise ComfyExecutionError("Simulated OOM during r2v")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(f"mp4:{save_prefix}".encode("utf-8"))
            return dst_path

    # Mock ffmpeg stitch so this test doesn't depend on synthetic video streams
    def fake_stitch(p1: Path, p2: Path, out: Path, **_kw) -> Path:
        out.write_bytes(p1.read_bytes() + b"+" + p2.read_bytes())
        return out

    monkeypatch.setattr("colab_h3_runner.runner.stitch_mid_peak_videos", fake_stitch)

    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--skip-existing",
            "--keep-parts",
            "--comfy-dir",
            str(comfy_dir),
            "--summary-json",
            str(summary_path),
            "--auto-unassign",
        ],
        server_factory=lambda **kw: FakeServer(**kw),
        client_factory=lambda **kw: FakeClient(**kw),
        gpu_detector=lambda **_: build_gpu_profile("NVIDIA A100-SXM4-40GB", 40960, "8.0", sage_attention=False),
        weight_stager=lambda *a, **kw: {},
        unassign_fn=lambda **kw: unassign_called.append(True) or True,
        log=lambda _: None,
    )

    assert code == EXIT_PARTIAL_FAILURE
    assert unassign_called == [True]

    # Job 1 succeeded atomically and kept parts
    v01 = ws / "videos" / "v01_peak.mp4"
    assert v01.is_file()
    assert b"v01_peak_part1" in v01.read_bytes()
    assert b"v01_peak_part2" in v01.read_bytes()
    assert (ws / "videos" / "_parts" / "v01_peak_part1.mp4").is_file()
    assert (ws / "videos" / "_parts" / "v01_peak_part2.mp4").is_file()

    # Job 3 failure recorded in <manifest_dir>/_h3_video_failures.jsonl
    failures_path = manifest_path.parent / "_h3_video_failures.jsonl"
    assert failures_path.is_file()
    lines = [json.loads(line) for line in failures_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["index"] == 3
    assert rec["tag"] == "v03_r2v"
    assert rec["mode"] == "r2v"
    assert "Simulated OOM" in rec["error"]
    assert "seconds" in rec and "timestamp" in rec

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["counts"] == {
        "total_selected": 3,
        "succeeded": 1,
        "skipped": 1,
        "failed": 1,
        "dry_run": 0,
    }


def test_missing_comfy_node_returns_fatal_exit_2(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path)

    class BrokenNodeServer:
        def __init__(self, **_kw):
            pass

        def start(self, log=print):
            pass

        def verify_required_nodes(self, nodes):
            raise ComfyServerError("ComfyUI is missing required MiniMax H3 node(s): ['MiniMaxH3AddGuide']")

        def stop(self):
            pass

    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--indices",
            "1",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
        ],
        server_factory=lambda **kw: BrokenNodeServer(**kw),
        gpu_detector=lambda **_: build_gpu_profile("NVIDIA A100-SXM4-80GB", 81920, "8.0", sage_attention=False),
        weight_stager=lambda *a, **kw: {},
        log=lambda _: None,
    )
    assert code == EXIT_FATAL_ERROR


def test_zero_click_local_workspace_on_colab_a100_40gb_cu130(tmp_path: Path) -> None:
    """Verify ephemeral local /content/job_workspace style run picks int8_convrot on A100 40GB cu130."""
    ws = tmp_path / "job_workspace"
    ws.mkdir()
    _create_png(ws / "keyframes/v01_end.png", 1280, 720)
    manifest_path = ws / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "heroine_studio_h3_video_v1",
                "stage": "ballet/stage21",
                "defaults": {
                    "mode": "fl2v",
                    "width": 1280,
                    "height": 704,
                    "fps": 24,
                    "frames": 73,
                    "steps": 25,
                    "cfg": 1.0,
                    "audio_mode": "generate",
                    "frame_fit": "strict_16_9",
                    "out_dir": "videos",
                },
                "jobs": [
                    {
                        "tag": "v01_local",
                        "mode": "fl2v",
                        "start_frame": None,
                        "end_frame": "keyframes/v01_end.png",
                        "prompt": "Moonlit shrine leap toward final silhouette.",
                        "seed": 1001,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    summary_path = ws / "_summary.json"
    logs: list[str] = []

    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "manifest.json",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
            "--summary-json",
            str(summary_path),
            "--dry-run",
        ],
        gpu_detector=lambda **_: build_gpu_profile(
            "NVIDIA A100-SXM4-40GB",
            40960,
            "8.0",
            torch_cuda_version="13.0",
            sage_attention=False,
        ),
        log=logs.append,
    )
    assert code == EXIT_OK
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["gpu"]["torch_cuda_version"] == "13.0"
    assert summary["weight_plan"]["quant"] == "pruned_int8_convrot"
    assert summary["weight_plan"]["video_vae_quant"] == "int8_convrot"
    assert summary["context_windows"] is False
    assert any("local directory" in line for line in logs)
    assert any("context_windows=False" in line for line in logs)


def test_l4_23034mb_defaults_context_windows_off_and_cli_overrides(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path)
    summary_auto = tmp_path / "summary_auto.json"
    summary_on = tmp_path / "summary_on.json"
    summary_off = tmp_path / "summary_off.json"
    logs_auto: list[str] = []
    logs_on: list[str] = []

    l4_detector = lambda **_: build_gpu_profile(
        "NVIDIA L4",
        23034,
        "8.9",
        torch_cuda_version="13.0",
        sage_attention=True,
    )
    t4_detector = lambda **_: build_gpu_profile(
        "Tesla T4",
        15360,
        "7.5",
        torch_cuda_version="12.4",
        sage_attention=False,
    )

    code_auto = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--indices",
            "2",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
            "--summary-json",
            str(summary_auto),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=logs_auto.append,
    )
    assert code_auto == EXIT_OK
    assert json.loads(summary_auto.read_text(encoding="utf-8"))["context_windows"] is False
    assert any("context_windows=False" in line for line in logs_auto)

    code_on = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--indices",
            "2",
            "--context-windows",
            "on",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
            "--summary-json",
            str(summary_on),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=logs_on.append,
    )
    assert code_on == EXIT_OK
    assert json.loads(summary_on.read_text(encoding="utf-8"))["context_windows"] is True
    assert any("context_windows=True" in line for line in logs_on)

    code_off = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--indices",
            "2",
            "--context-windows",
            "off",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
            "--summary-json",
            str(summary_off),
            "--dry-run",
        ],
        gpu_detector=t4_detector,
        log=lambda _: None,
    )
    assert code_off == EXIT_OK
    assert json.loads(summary_off.read_text(encoding="utf-8"))["context_windows"] is False


def test_context_windows_on_emits_sequential_node_in_live_graph(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path)
    captured_graphs: list[dict] = []

    class FakeServer:
        def __init__(self, **_kw):
            pass

        def start(self, log=print):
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

        def run_workflow(self, graph: dict, dst_path: Path, **_kw) -> Path:
            captured_graphs.append(graph)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(b"ok")
            return dst_path

    code = run_batch(
        [
            "--workspace",
            str(ws),
            "--manifest",
            "queues/stage21.json",
            "--indices",
            "2",
            "--context-windows",
            "on",
            "--comfy-dir",
            str(tmp_path / "ComfyUI"),
        ],
        server_factory=lambda **kw: FakeServer(**kw),
        client_factory=lambda **kw: FakeClient(**kw),
        gpu_detector=lambda **_: build_gpu_profile(
            "NVIDIA L4", 23034, "8.9", torch_cuda_version="13.0", sage_attention=True
        ),
        weight_stager=lambda *a, **kw: {},
        log=lambda _: None,
    )
    assert code == EXIT_OK
    assert len(captured_graphs) == 1
    ctx_nodes = [n for n in captured_graphs[0].values() if n["class_type"] == "MiniMaxH3ContextWindows"]
    assert len(ctx_nodes) == 1
    assert ctx_nodes[0]["inputs"]["sequential_steps"] == 16
    assert ctx_nodes[0]["inputs"]["freenoise"] is False
    assert ctx_nodes[0]["inputs"]["carry_frames"] == 22
