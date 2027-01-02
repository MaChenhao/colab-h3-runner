"""On-demand MiniMax H3 weight planning, fast HF download, and local-disk cache staging."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .constants import (
    AUDIO_VAE_MODEL,
    FL2VA_MODELS,
    HF_REPO_ID,
    LATENT_UPSCALER_MODEL,
    ModelSpec,
    REF2VA_MODELS,
    SUPPORTED_TEXT_ENCODER_QUANTS,
    SUPPORTED_VIDEO_VAE_QUANTS,
    TEXT_ENCODER_MODELS,
    VIDEO_VAE_MODELS,
    resolve_turbo_variant,
)
from .manifest import VideoJob


@dataclass(frozen=True)
class WeightPlan:
    """Resolved set of Comfy-Org/MiniMax-H3 files required by the pending job subset."""

    quant: str
    text_encoder_quant: str
    video_vae_quant: str
    fl2va_model: ModelSpec | None
    ref2va_model: ModelSpec | None
    text_encoder: ModelSpec | None
    video_vae: ModelSpec | None
    audio_vae: ModelSpec | None
    latent_upscaler: ModelSpec | None
    loras: tuple[ModelSpec, ...] = ()

    @property
    def files(self) -> tuple[ModelSpec, ...]:
        ordered: list[ModelSpec | None] = [
            self.fl2va_model,
            self.ref2va_model,
            self.text_encoder,
            self.video_vae,
            self.audio_vae,
            self.latent_upscaler,
            *self.loras,
        ]
        return tuple(m for m in ordered if m is not None)

    @property
    def total_approx_gb(self) -> float:
        return round(sum(m.approx_gb for m in self.files), 2)

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "quant": self.quant,
            "text_encoder_quant": self.text_encoder_quant,
            "video_vae_quant": self.video_vae_quant,
            "total_approx_gb": self.total_approx_gb,
            "loras": [
                {
                    "role": m.role,
                    "repo_id": m.repo_id,
                    "repo_path": m.repo_path,
                    "local_relpath": m.local_relpath,
                    "approx_gb": m.approx_gb,
                }
                for m in self.loras
            ],
            "files": [
                {
                    "role": m.role,
                    "repo_id": m.repo_id,
                    "repo_path": m.repo_path,
                    "local_relpath": m.local_relpath,
                    "approx_gb": m.approx_gb,
                }
                for m in self.files
            ],
        }


def build_weight_plan(
    pending_jobs: Iterable[VideoJob],
    *,
    quant: str = "pruned_bf16",
    text_encoder_quant: str = "nvfp4_awq",
    video_vae_quant: str = "fp16",
) -> WeightPlan:
    """Compute the exact minimal model files required for the *pending* jobs only.

    - Never downloads ref2va unless at least one pending job has mode == 'r2v'.
    - Never downloads fl2va unless at least one pending job uses t2v/i2v/fl2v/mid_peak.
    - Never downloads latent_upscaler unless at least one pending job sets refine_upscale=True.
    - Downloads audio_vae only if any pending job generates audio, uses r2v ref audio/video,
      or uses continue_from_prev with audio.
    """
    if quant not in FL2VA_MODELS:
        raise ValueError(f"Unsupported resolved quant: {quant!r}")
    if text_encoder_quant not in SUPPORTED_TEXT_ENCODER_QUANTS:
        raise ValueError(f"Unsupported text_encoder_quant: {text_encoder_quant!r}")
    if video_vae_quant not in VIDEO_VAE_MODELS:
        raise ValueError(
            f"Unsupported resolved video_vae_quant: {video_vae_quant!r} (expected one of {tuple(VIDEO_VAE_MODELS)})"
        )

    jobs = list(pending_jobs)
    if not jobs:
        return WeightPlan(
            quant=quant,
            text_encoder_quant=text_encoder_quant,
            video_vae_quant=video_vae_quant,
            fl2va_model=None,
            ref2va_model=None,
            text_encoder=None,
            video_vae=None,
            audio_vae=None,
            latent_upscaler=None,
        )

    need_fl2va = any(j.mode in ("t2v", "i2v", "fl2v", "mid_peak") for j in jobs)
    need_ref2va = any(j.mode == "r2v" for j in jobs)
    need_upscaler = any(j.refine_upscale for j in jobs)
    need_audio_vae = any(
        j.audio_mode == "generate"
        or (j.mode == "r2v" and (bool(j.ref_audios) or bool(j.ref_videos)))
        for j in jobs
    )

    lora_map: dict[str, ModelSpec] = {}
    for j in jobs:
        if j.turbo != "off":
            variant = resolve_turbo_variant(j.turbo, j.mode)
            if variant is None:
                raise ValueError(
                    f"Turbo preset {j.turbo!r} is not supported for mode {j.mode!r} (job {j.tag!r})"
                )
            lora_map.setdefault(variant.model.local_relpath, variant.model)

    return WeightPlan(
        quant=quant,
        text_encoder_quant=text_encoder_quant,
        video_vae_quant=video_vae_quant,
        fl2va_model=FL2VA_MODELS[quant] if need_fl2va else None,
        ref2va_model=REF2VA_MODELS[quant] if need_ref2va else None,
        text_encoder=TEXT_ENCODER_MODELS[text_encoder_quant],
        video_vae=VIDEO_VAE_MODELS[video_vae_quant],
        audio_vae=AUDIO_VAE_MODEL if need_audio_vae else None,
        latent_upscaler=LATENT_UPSCALER_MODEL if need_upscaler else None,
        loras=tuple(lora_map.values()),
    )


def validate_model_cache_dir(cache_dir: Path | None, workspace: Path) -> None:
    """Ensure model cache directory is strictly outside the user's Drive workspace."""
    if cache_dir is None:
        return
    resolved_cache = cache_dir.resolve()
    resolved_ws = workspace.resolve()
    if resolved_cache == resolved_ws or resolved_ws in resolved_cache.parents:
        raise ValueError(
            f"--model-cache-dir ({cache_dir}) must NOT be placed inside --workspace ({workspace}). "
            "Store model caches outside the creative workspace (e.g. /content/drive/MyDrive/_colab_cache/minimax_h3)."
        )


def validate_comfy_dir(comfy_dir: Path, workspace: Path) -> None:
    """Ensure ComfyUI installation directory is strictly outside --workspace."""
    resolved_comfy = comfy_dir.resolve()
    resolved_ws = workspace.resolve()
    if resolved_comfy == resolved_ws or resolved_ws in resolved_comfy.parents:
        raise ValueError(
            f"--comfy-dir ({comfy_dir}) must NOT be placed inside --workspace ({workspace}). "
            "Keep ComfyUI and model weights on fast local disk (e.g. /content/ComfyUI)."
        )


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _default_hf_download(repo_id: str, repo_path: str, local_models_dir: Path) -> Path:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download MiniMax H3 weights. "
            "Run scripts/colab_bootstrap.sh or `pip install huggingface_hub hf_transfer`."
        ) from exc

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=repo_path,
        local_dir=str(local_models_dir),
    )
    return Path(downloaded)


def ensure_weights_on_local_disk(
    plan: WeightPlan,
    local_models_dir: Path,
    *,
    model_cache_dir: Path | None = None,
    sync_back_to_cache: bool = True,
    repo_id: str = HF_REPO_ID,
    downloader: Callable[[str, str, Path], Path] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    """Ensure every required weight in `plan` exists on fast local disk under `local_models_dir`.

    Never loads weights directly from Google Drive FUSE:
    1. If already present and non-empty on local disk (`local_models_dir/<repo_path>`), reuse.
    2. Else if present in `model_cache_dir/<repo_path>`, copy to local disk first.
    3. Else download from Hugging Face (`HF_HUB_ENABLE_HF_TRANSFER=1`) directly to local disk,
       and optionally mirror back to `model_cache_dir` atomically for future sessions.
    """
    download_fn = downloader or _default_hf_download
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    local_models_dir.mkdir(parents=True, exist_ok=True)

    resolved_paths: dict[str, Path] = {}
    for spec in plan.files:
        effective_repo_id = repo_id if spec.repo_id == HF_REPO_ID else spec.repo_id
        local_rel_parts = spec.local_relpath.split("/")
        local_target = local_models_dir / Path(*local_rel_parts)
        if local_target.is_file() and local_target.stat().st_size > 0:
            log(f"[weights] local hit: {spec.local_relpath}")
            resolved_paths[spec.role] = local_target
            continue

        if model_cache_dir is not None:
            cache_src = model_cache_dir / Path(*local_rel_parts)
            if cache_src.is_file() and cache_src.stat().st_size > 0:
                log(f"[weights] copying from cache -> local SSD: {spec.local_relpath} (~{spec.approx_gb} GB)")
                _atomic_copy_file(cache_src, local_target)
                resolved_paths[spec.role] = local_target
                continue

        log(
            f"[weights] downloading from HF ({effective_repo_id}): {spec.repo_path} "
            f"-> {spec.local_relpath} (~{spec.approx_gb} GB)"
        )
        needs_stage_move = spec.local_relpath != spec.repo_path
        download_root = (
            local_models_dir / ".hf_staging" / effective_repo_id.replace("/", "__")
            if needs_stage_move
            else local_models_dir
        )
        if needs_stage_move:
            download_root.mkdir(parents=True, exist_ok=True)
        downloaded_path = download_fn(effective_repo_id, spec.repo_path, download_root)
        if not local_target.is_file():
            if downloaded_path.is_file():
                if needs_stage_move:
                    local_target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.replace(downloaded_path, local_target)
                    except OSError:
                        _atomic_copy_file(downloaded_path, local_target)
                else:
                    _atomic_copy_file(downloaded_path, local_target)
            else:
                raise FileNotFoundError(
                    f"Download for {effective_repo_id}:{spec.repo_path} did not produce expected file {local_target}"
                )
        resolved_paths[spec.role] = local_target

        if model_cache_dir is not None and sync_back_to_cache:
            cache_dst = model_cache_dir / Path(*local_rel_parts)
            if not (cache_dst.is_file() and cache_dst.stat().st_size > 0):
                log(f"[weights] caching back to {cache_dst}")
                _atomic_copy_file(local_target, cache_dst)

    return resolved_paths
