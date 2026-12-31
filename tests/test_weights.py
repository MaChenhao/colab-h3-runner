"""Offline tests for on-demand MiniMax H3 weight planning and local-disk cache staging."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from colab_h3_runner.manifest import VideoJob
from colab_h3_runner.weights import (
    build_weight_plan,
    ensure_weights_on_local_disk,
    validate_comfy_dir,
    validate_model_cache_dir,
)


def _job(
    idx: int,
    mode: str = "fl2v",
    *,
    audio_mode: str = "generate",
    refine_upscale: bool = False,
    ref_audios: list[str] | None = None,
) -> VideoJob:
    return VideoJob(
        index=idx,
        tag=f"job_{idx}",
        mode=mode,
        width=1280,
        height=720,
        fps=24,
        frames=124,
        steps=25,
        cfg=1.0,
        audio_mode=audio_mode,
        frame_fit="strict_16_9",
        refine_upscale=refine_upscale,
        out_dir="videos",
        seed=1000 + idx,
        prompt="test prompt",
        ref_audios=ref_audios or [],
    )


def test_fl2v_and_mid_peak_never_download_ref2va_or_upscaler() -> None:
    jobs = [_job(1, "t2v"), _job(2, "i2v"), _job(3, "fl2v"), _job(4, "mid_peak")]
    plan = build_weight_plan(jobs, quant="pruned_bf16")
    assert plan.fl2va_model is not None
    assert plan.fl2va_model.filename == "minimax_h3_fl2va_pruned_bf16.safetensors"
    assert plan.ref2va_model is None
    assert plan.latent_upscaler is None
    assert plan.text_encoder is not None
    assert plan.video_vae is not None
    assert plan.audio_vae is not None


def test_r2v_only_downloads_ref2va_and_skips_fl2va() -> None:
    plan = build_weight_plan([_job(1, "r2v")], quant="pruned_fp8_scaled")
    assert plan.fl2va_model is None
    assert plan.ref2va_model is not None
    assert plan.ref2va_model.filename == "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
    assert plan.latent_upscaler is None


def test_refine_upscale_triggers_3d_latent_upscaler() -> None:
    plan = build_weight_plan([_job(1, "fl2v", refine_upscale=True)], quant="pruned_bf16")
    assert plan.latent_upscaler is not None
    assert plan.latent_upscaler.filename == "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors"


def test_mute_only_skips_audio_vae_and_empty_plan_downloads_nothing() -> None:
    mute_plan = build_weight_plan([_job(1, "t2v", audio_mode="mute")], quant="pruned_bf16")
    assert mute_plan.audio_vae is None

    empty_plan = build_weight_plan([], quant="pruned_bf16")
    assert empty_plan.files == ()
    assert empty_plan.total_approx_gb == 0.0


def test_rejects_cache_or_comfy_dir_inside_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "heroine_studio"
    ws.mkdir()
    with pytest.raises(ValueError):
        validate_model_cache_dir(ws / "_cache", ws)
    with pytest.raises(ValueError):
        validate_comfy_dir(ws / "ComfyUI", ws)

    # Outside workspace is allowed
    validate_model_cache_dir(tmp_path / "_colab_cache" / "minimax_h3", ws)
    validate_comfy_dir(tmp_path / "ComfyUI", ws)


def test_cache_copy_to_local_ssd_and_hf_transfer_sync_back(tmp_path: Path) -> None:
    plan = build_weight_plan([_job(1, "t2v", audio_mode="mute")], quant="pruned_fp8_scaled")
    local_models = tmp_path / "local_comfy" / "models"
    drive_cache = tmp_path / "drive_cache"

    # Pre-populate ONLY the text encoder in Drive cache
    assert plan.text_encoder is not None
    cached_te = drive_cache / Path(*plan.text_encoder.repo_path.split("/"))
    cached_te.parent.mkdir(parents=True)
    cached_te.write_bytes(b"cached-text-encoder")

    downloaded_calls: list[str] = []

    def fake_download(repo_id: str, repo_path: str, target_dir: Path) -> Path:
        assert os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
        downloaded_calls.append(repo_path)
        dst = target_dir / Path(*repo_path.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(f"hf:{repo_path}".encode("utf-8"))
        return dst

    resolved = ensure_weights_on_local_disk(
        plan,
        local_models,
        model_cache_dir=drive_cache,
        sync_back_to_cache=True,
        downloader=fake_download,
        log=lambda _: None,
    )

    # Text encoder copied from cache -> NOT downloaded from HF
    assert plan.text_encoder.repo_path not in downloaded_calls
    assert resolved["text_encoder"].read_bytes() == b"cached-text-encoder"
    assert str(resolved["text_encoder"]).startswith(str(local_models))

    # UNET and Video VAE were downloaded to local SSD and synced back to Drive cache
    assert plan.fl2va_model is not None
    assert plan.fl2va_model.repo_path in downloaded_calls
    cached_unet = drive_cache / Path(*plan.fl2va_model.repo_path.split("/"))
    assert cached_unet.is_file()
    assert cached_unet.read_bytes().startswith(b"hf:")
