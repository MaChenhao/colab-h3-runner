"""Offline TDD tests for MiniMax H3 Turbo LoRA presets, multi-repo weights, workflow wiring, and CLI overrides."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from colab_h3_runner.comfy_server import required_node_types_for_jobs
from colab_h3_runner.constants import (
    DEFAULT_SAMPLER,
    DEFAULT_SCHEDULER,
    EXIT_FATAL_ERROR,
    EXIT_OK,
    HF_REPO_ID,
    NODE_BASIC_GUIDER,
    NODE_BASIC_SCHEDULER,
    NODE_CONTEXT_WINDOWS,
    NODE_KSAMPLER_SELECT,
    NODE_LORA_LOADER_MODEL_ONLY,
    NODE_SAMPLER_CUSTOM_ADVANCED,
    NODE_SIGMA_SHIFT,
    NODE_SPLIT_SIGMAS,
    NODE_UNET_LOADER,
    SUPPORTED_TURBO_PRESETS,
    TURBO_PRESETS,
    resolve_turbo_variant,
)
from colab_h3_runner.gpu_profile import build_gpu_profile
from colab_h3_runner.manifest import ManifestValidationError, VideoJob, validate_manifest_data
from colab_h3_runner.runner import run_batch
from colab_h3_runner.weights import build_weight_plan, ensure_weights_on_local_disk
from colab_h3_runner.workflow_builder import (
    SegmentSpec,
    build_segment_workflow,
    split_mid_peak_segments,
)


def _nodes_by_type(graph: dict, class_type: str) -> list[tuple[str, dict]]:
    return [(nid, node) for nid, node in graph.items() if node["class_type"] == class_type]


def _create_png(path: Path, w: int = 1280, h: int = 720) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (90, 110, 130)).save(path, format="PNG")


def _base_manifest(**default_overrides) -> dict:
    defaults = {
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
    }
    defaults.update(default_overrides)
    return {
        "schema": "heroine_studio_h3_video_v1",
        "stage": "test/turbo",
        "defaults": defaults,
        "jobs": [
            {
                "tag": "v01_t2v",
                "mode": "t2v",
                "prompt": "Moonlit shrine courtyard with drifting blossoms.",
                "seed": 1001,
            },
            {
                "tag": "v02_fl2v",
                "mode": "fl2v",
                "start_frame": None,
                "end_frame": "frames/end.png",
                "prompt": "Wind sweeps across lanterns toward the final pose.",
                "seed": 1002,
            },
            {
                "tag": "v03_r2v",
                "mode": "r2v",
                "prompt": "<Picture 1> turns gracefully under spring rain.",
                "ref_images": ["refs/char.png"],
                "seed": 1003,
            },
        ],
    }


def _setup_workspace(tmp_path: Path, manifest: dict) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir()
    _create_png(ws / "frames/end.png")
    _create_png(ws / "frames/peak.png")
    _create_png(ws / "refs/char.png", 1024, 1024)
    manifest_path = ws / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ws, manifest_path


def test_turbo_presets_cover_verified_upstream_repos_and_shifts() -> None:
    assert "off" in SUPPORTED_TURBO_PRESETS
    for name in (
        "lightx2v_4step",
        "lightx2v_8step",
        "lightx2v_8step_v10",
        "lightx2v_fusion_4step",
        "lightx2v_fusion_8step",
        "lightx2v_8step_v12_full",
        "larry_v4",
    ):
        assert name in TURBO_PRESETS

    v4_fl2v = resolve_turbo_variant("lightx2v_4step", "fl2v")
    assert v4_fl2v is not None
    assert v4_fl2v.model.repo_id == "lightx2v/Minimax-h3-Turbo"
    assert v4_fl2v.model.filename == "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    assert v4_fl2v.model.local_relpath == "loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    assert (v4_fl2v.default_steps, v4_fl2v.sampler, v4_fl2v.scheduler) == (4, "euler", "simple")
    assert (v4_fl2v.shift_video, v4_fl2v.shift_audio) == (6.0, 3.0)
    assert v4_fl2v.pruned_safe is True

    v4_r2v = resolve_turbo_variant("lightx2v_4step", "r2v")
    assert v4_r2v is not None
    assert v4_r2v.model.filename == "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    assert (v4_r2v.shift_video, v4_r2v.shift_audio) == (12.0, 3.0)

    v8_fl2v = resolve_turbo_variant("lightx2v_8step", "i2v")
    assert v8_fl2v is not None
    assert v8_fl2v.model.filename == "minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
    assert (v8_fl2v.default_steps, v8_fl2v.shift_video, v8_fl2v.shift_audio) == (8, 6.0, 3.0)
    assert v8_fl2v.pruned_safe is True

    v8_r2v = resolve_turbo_variant("lightx2v_8step", "r2v")
    assert v8_r2v is not None
    assert v8_r2v.model.filename == "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
    assert (v8_r2v.default_steps, v8_r2v.shift_video, v8_r2v.shift_audio) == (8, 12.0, 3.0)

    v10_fl2v = resolve_turbo_variant("lightx2v_8step_v10", "t2v")
    assert v10_fl2v is not None
    assert v10_fl2v.model.repo_id == HF_REPO_ID
    assert v10_fl2v.model.repo_path == "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    assert (v10_fl2v.shift_video, v10_fl2v.shift_audio) == (12.0, 3.0)

    fus4 = resolve_turbo_variant("lightx2v_fusion_4step", "r2v")
    assert fus4 is not None
    assert fus4.model.repo_id == "lightx2v/Minimax-H3-Turbo-Fusion"
    assert fus4.model.repo_path == "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors"
    assert fus4.model.local_relpath == "loras/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors"
    assert fus4.pruned_safe is True
    assert resolve_turbo_variant("lightx2v_fusion_4step", "fl2v") is None

    v12 = resolve_turbo_variant("lightx2v_8step_v12_full", "fl2v")
    assert v12 is not None
    assert v12.model.filename == "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
    assert (v12.shift_video, v12.shift_audio) == (12.0, 3.0)
    assert v12.pruned_safe is False

    larry = resolve_turbo_variant("larry_v4", "fl2v")
    assert larry is not None
    assert larry.model.repo_id == "larryvrh/MiniMax-H3-Turbo-Lora"
    assert larry.model.filename == "minimax_h3_turbo_v4_step600_ema.safetensors"
    assert larry.default_steps == 6
    assert larry.pruned_safe is False
    assert resolve_turbo_variant("larry_v4", "r2v") is None


def test_manifest_backward_compat_and_turbo_resolution() -> None:
    # Existing 25-step manifest with no turbo fields stays 100% unchanged
    legacy = validate_manifest_data(_base_manifest(), check_files=False)
    for job in legacy.jobs:
        assert job.turbo == "off"
        assert job.steps == 25
        assert job.sampler == DEFAULT_SAMPLER
        assert job.scheduler == DEFAULT_SCHEDULER
        assert job.lora_strength is None

    # Manifest defaults turbo without steps -> preset default steps/sampler/strength
    m_def = _base_manifest(turbo="lightx2v_8step")
    del m_def["defaults"]["steps"]
    parsed_def = validate_manifest_data(m_def, check_files=False)
    assert all(j.turbo == "lightx2v_8step" and j.steps == 8 and j.sampler == "euler" and j.lora_strength == 1.0 for j in parsed_def.jobs)

    # Manifest defaults turbo WITH explicit steps=6 -> keeps 6
    m_exp = _base_manifest(turbo="lightx2v_8step", steps=6, lora_strength=0.9)
    parsed_exp = validate_manifest_data(m_exp, check_files=False)
    assert all(j.steps == 6 and j.lora_strength == 0.9 for j in parsed_exp.jobs)

    # Per-job turbo override on a 25-step non-turbo defaults manifest resets steps to preset default
    m_job = _base_manifest()
    m_job["jobs"][0]["turbo"] = "lightx2v_4step"
    m_job["jobs"][1]["turbo"] = "lightx2v_4step"
    m_job["jobs"][1]["steps"] = 6
    parsed_job = validate_manifest_data(m_job, check_files=False)
    assert (parsed_job.jobs[0].turbo, parsed_job.jobs[0].steps, parsed_job.jobs[0].sampler) == ("lightx2v_4step", 4, "euler")
    assert (parsed_job.jobs[1].turbo, parsed_job.jobs[1].steps, parsed_job.jobs[1].sampler) == ("lightx2v_4step", 6, "euler")
    assert (parsed_job.jobs[2].turbo, parsed_job.jobs[2].steps, parsed_job.jobs[2].sampler) == ("off", 25, "res_multistep")

    # Per-job turbo="off" on a turbo defaults manifest resets steps back to 25 and sampler to res_multistep
    m_off = _base_manifest(turbo="lightx2v_8step", steps=8)
    m_off["jobs"][0]["turbo"] = "off"
    parsed_off = validate_manifest_data(m_off, check_files=False)
    assert (parsed_off.jobs[0].turbo, parsed_off.jobs[0].steps, parsed_off.jobs[0].sampler) == ("off", 25, "res_multistep")
    assert (parsed_off.jobs[1].turbo, parsed_off.jobs[1].steps, parsed_off.jobs[1].sampler) == ("lightx2v_8step", 8, "euler")


def test_manifest_rejects_invalid_turbo_and_mode_mismatch() -> None:
    bad_preset = _base_manifest(turbo="not_a_real_preset")
    with pytest.raises(ManifestValidationError, match="turbo"):
        validate_manifest_data(bad_preset, check_files=False)

    bad_fusion = _base_manifest()
    bad_fusion["jobs"][1]["turbo"] = "lightx2v_fusion_4step"  # fl2v incompatible
    with pytest.raises(ManifestValidationError, match="lightx2v_fusion_4step"):
        validate_manifest_data(bad_fusion, check_files=False)

    bad_larry = _base_manifest()
    bad_larry["jobs"][2]["turbo"] = "larry_v4"  # r2v incompatible
    with pytest.raises(ManifestValidationError, match="larry_v4"):
        validate_manifest_data(bad_larry, check_files=False)

    bad_strength = _base_manifest(turbo="lightx2v_4step", lora_strength=0)
    with pytest.raises(ManifestValidationError, match="lora_strength"):
        validate_manifest_data(bad_strength, check_files=False)


def test_multi_repo_weight_planning_and_staging_into_loras(tmp_path: Path) -> None:
    manifest = validate_manifest_data(_base_manifest(), check_files=False)
    # Off -> zero LoRAs
    off_plan = build_weight_plan(manifest.jobs, quant="pruned_int8_convrot")
    assert off_plan.loras == ()

    # Mixed pending jobs: fl2v (lightx2v_4step) + r2v (lightx2v_fusion_4step)
    j_fl2v = manifest.jobs[1]
    j_fl2v.turbo = "lightx2v_4step"
    j_r2v = manifest.jobs[2]
    j_r2v.turbo = "lightx2v_fusion_4step"

    plan = build_weight_plan([j_fl2v, j_r2v], quant="pruned_int8_convrot")
    lora_repos = {(m.repo_id, m.local_relpath) for m in plan.loras}
    assert lora_repos == {
        (
            "lightx2v/Minimax-h3-Turbo",
            "loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        ),
        (
            "lightx2v/Minimax-H3-Turbo-Fusion",
            "loras/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
        ),
    }

    # Verify ensure_weights_on_local_disk downloads each file from its own repo_id and places it under models/loras/
    local_models = tmp_path / "ComfyUI" / "models"
    cache_dir = tmp_path / "cache"
    calls: list[tuple[str, str]] = []

    def fake_download(repo_id: str, repo_path: str, target_dir: Path) -> Path:
        assert os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
        calls.append((repo_id, repo_path))
        dst = target_dir / Path(*repo_path.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(f"{repo_id}:{repo_path}".encode("utf-8"))
        return dst

    resolved = ensure_weights_on_local_disk(
        plan,
        local_models,
        model_cache_dir=cache_dir,
        sync_back_to_cache=True,
        downloader=fake_download,
        log=lambda _: None,
    )

    assert (
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
    ) in calls
    assert (
        "lightx2v/Minimax-H3-Turbo-Fusion",
        "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
    ) in calls

    fl2v_lora_dst = local_models / "loras" / "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    fusion_lora_dst = local_models / "loras" / "minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors"
    assert fl2v_lora_dst.is_file()
    assert fusion_lora_dst.is_file()
    assert (cache_dir / "loras" / fusion_lora_dst.name).is_file()
    assert resolved[f"lora:{fl2v_lora_dst.name}"] == fl2v_lora_dst
    assert resolved[f"lora:{fusion_lora_dst.name}"] == fusion_lora_dst


def test_workflow_graph_wiring_off_vs_turbo_and_mid_peak() -> None:
    # turbo=off preserves exact legacy wiring
    j_off = VideoJob(
        index=1, tag="off", mode="fl2v", width=1280, height=704, fps=24, frames=73,
        steps=25, cfg=1.0, audio_mode="generate", frame_fit="strict_16_9",
        refine_upscale=False, out_dir="videos", seed=1, prompt="p",
    )
    plan_off = build_weight_plan([j_off], quant="pruned_int8_convrot")
    seg_off = SegmentSpec(
        tag="off", mode="fl2v", prompt="p", width=1280, height=704, frames=73,
        steps=25, cfg=1.0, seed=1, audio_mode="generate", last_frame_upload="end.png",
    )
    g_off = build_segment_workflow(seg_off, plan_off, enable_context_windows=False)
    assert _nodes_by_type(g_off, NODE_LORA_LOADER_MODEL_ONLY) == []
    assert _nodes_by_type(g_off, NODE_SIGMA_SHIFT) == []
    assert _nodes_by_type(g_off, NODE_CONTEXT_WINDOWS) == []
    assert _nodes_by_type(g_off, NODE_KSAMPLER_SELECT)[0][1]["inputs"]["sampler_name"] == "res_multistep"
    assert _nodes_by_type(g_off, NODE_BASIC_SCHEDULER)[0][1]["inputs"]["steps"] == 25

    # turbo=lightx2v_4step with continue_from_prev and refine_upscale
    j_turbo = VideoJob(
        index=2, tag="peak", mode="mid_peak", width=1280, height=704, fps=24, frames=73,
        steps=4, cfg=1.0, audio_mode="generate", frame_fit="strict_16_9",
        refine_upscale=True, out_dir="videos", seed=42, pre_prompt="pre", post_prompt="post",
        peak_frame="frames/peak.png", turbo="lightx2v_4step", sampler="euler",
        scheduler="simple", lora_strength=0.95, shift_video=6.0, shift_audio=3.0,
    )
    plan_turbo = build_weight_plan([j_turbo], quant="pruned_int8_convrot")
    p1, p2 = split_mid_peak_segments(
        j_turbo,
        start_frame_upload=None,
        peak_frame_upload="peak.png",
        end_frame_upload=None,
        continue_clip_upload="prev22.mp4",
    )
    for seg in (p1, p2):
        g = build_segment_workflow(seg, plan_turbo, enable_context_windows=False)
        unet_id = _nodes_by_type(g, NODE_UNET_LOADER)[0][0]
        lora_id, lora_node = _nodes_by_type(g, NODE_LORA_LOADER_MODEL_ONLY)[0]
        shift_id, shift_node = _nodes_by_type(g, NODE_SIGMA_SHIFT)[0]
        sched_node = _nodes_by_type(g, NODE_BASIC_SCHEDULER)[0][1]
        guider_nodes = [n for _, n in _nodes_by_type(g, NODE_BASIC_GUIDER)]
        sampler_sel = _nodes_by_type(g, NODE_KSAMPLER_SELECT)[0][1]

        assert lora_node["inputs"] == {
            "model": [unet_id, 0],
            "lora_name": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
            "strength_model": 0.95,
        }
        assert shift_node["inputs"] == {
            "model": [lora_id, 0],
            "shift_video": 6.0,
            "shift_audio": 3.0,
        }
        assert sched_node["inputs"]["model"] == [shift_id, 0]
        assert sched_node["inputs"]["steps"] == 4
        assert sched_node["inputs"]["scheduler"] == "simple"
        assert sampler_sel["inputs"]["sampler_name"] == "euler"
        assert all(gn["inputs"]["model"] == [shift_id, 0] for gn in guider_nodes)
        assert _nodes_by_type(g, NODE_CONTEXT_WINDOWS) == []
        assert _nodes_by_type(g, NODE_SPLIT_SIGMAS)[0][1]["inputs"]["step"] == 2
        assert len(_nodes_by_type(g, NODE_SAMPLER_CUSTOM_ADVANCED)) == 2

    # Required node check adds LoraLoaderModelOnly & MiniMaxH3SigmaShift only when turbo active
    assert NODE_LORA_LOADER_MODEL_ONLY not in required_node_types_for_jobs([j_off])
    assert NODE_SIGMA_SHIFT not in required_node_types_for_jobs([j_off])
    turbo_req = required_node_types_for_jobs([j_turbo])
    assert NODE_LORA_LOADER_MODEL_ONLY in turbo_req
    assert NODE_SIGMA_SHIFT in turbo_req


def test_cli_turbo_and_steps_override_on_25step_manifest_dry_run_and_summary(tmp_path: Path) -> None:
    ws, _ = _setup_workspace(tmp_path, _base_manifest())
    summary_path = tmp_path / "summary.json"
    logs: list[str] = []

    l4_detector = lambda **_: build_gpu_profile(
        "NVIDIA L4", 23034, "8.9", torch_cuda_version="13.0", sage_attention=True
    )

    # 1. --turbo lightx2v_4step (no --steps) overrides hardcoded manifest steps=25 -> 4
    code = run_batch(
        [
            "--workspace", str(ws),
            "--manifest", "manifest.json",
            "--indices", "2",
            "--turbo", "lightx2v_4step",
            "--comfy-dir", str(tmp_path / "ComfyUI"),
            "--summary-json", str(summary_path),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=logs.append,
    )
    assert code == EXIT_OK
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["turbo"] == "lightx2v_4step"
    assert summary["context_windows"] is False
    job_rec = summary["jobs"][0]
    assert job_rec["turbo"] == "lightx2v_4step"
    assert job_rec["steps"] == 4
    assert job_rec["sampler"] == "euler"
    assert job_rec["lora"] == "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
    joined = "\n".join(logs)
    assert "lightx2v_4step" in joined
    assert "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors" in joined
    assert "steps=4" in joined
    assert "sampler=euler" in joined

    # 2. --turbo lightx2v_4step --steps 8 lets user A/B test 8-step on same manifest
    summary_8 = tmp_path / "summary_8.json"
    code_8 = run_batch(
        [
            "--workspace", str(ws),
            "--manifest", "manifest.json",
            "--indices", "2",
            "--turbo", "lightx2v_4step",
            "--steps", "8",
            "--comfy-dir", str(tmp_path / "ComfyUI"),
            "--summary-json", str(summary_8),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=lambda _: None,
    )
    assert code_8 == EXIT_OK
    rec_8 = json.loads(summary_8.read_text(encoding="utf-8"))["jobs"][0]
    assert rec_8["turbo"] == "lightx2v_4step"
    assert rec_8["steps"] == 8
    assert rec_8["sampler"] == "euler"

    # 3. --indices 3 --turbo lightx2v_fusion_4step works on mixed manifest (skips fl2v jobs 1-2)
    summary_fus = tmp_path / "summary_fus.json"
    code_fus = run_batch(
        [
            "--workspace", str(ws),
            "--manifest", "manifest.json",
            "--indices", "3",
            "--turbo", "lightx2v_fusion_4step",
            "--comfy-dir", str(tmp_path / "ComfyUI"),
            "--summary-json", str(summary_fus),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=lambda _: None,
    )
    assert code_fus == EXIT_OK
    rec_fus = json.loads(summary_fus.read_text(encoding="utf-8"))["jobs"][0]
    assert rec_fus["lora"] == "minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors"

    # 4. Unpruned-only preset on pruned_int8_convrot emits warning
    warn_logs: list[str] = []
    code_warn = run_batch(
        [
            "--workspace", str(ws),
            "--manifest", "manifest.json",
            "--indices", "2",
            "--turbo", "larry_v4",
            "--comfy-dir", str(tmp_path / "ComfyUI"),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=warn_logs.append,
    )
    assert code_warn == EXIT_OK
    assert any("warning" in line.lower() and "adaln" in line.lower() for line in warn_logs)

    # 5. Incompatible CLI --turbo lightx2v_fusion_4step on fl2v job -> exit code 2
    code_bad = run_batch(
        [
            "--workspace", str(ws),
            "--manifest", "manifest.json",
            "--indices", "2",
            "--turbo", "lightx2v_fusion_4step",
            "--comfy-dir", str(tmp_path / "ComfyUI"),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=lambda _: None,
    )
    assert code_bad == EXIT_FATAL_ERROR

    # 6. Invalid --steps 0 -> exit code 2
    code_steps = run_batch(
        [
            "--workspace", str(ws),
            "--manifest", "manifest.json",
            "--steps", "0",
            "--comfy-dir", str(tmp_path / "ComfyUI"),
            "--dry-run",
        ],
        gpu_detector=l4_detector,
        log=lambda _: None,
    )
    assert code_steps == EXIT_FATAL_ERROR
