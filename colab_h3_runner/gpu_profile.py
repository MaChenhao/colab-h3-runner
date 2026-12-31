"""GPU/VRAM probing via nvidia-smi + PyTorch CUDA version and adaptive ComfyUI/quant profiles."""

from __future__ import annotations

import importlib.util
import subprocess
from dataclasses import dataclass

from .constants import (
    SUPPORTED_CONTEXT_WINDOWS,
    SUPPORTED_QUANTS,
    SUPPORTED_VIDEO_VAE_QUANTS,
)


@dataclass(frozen=True)
class GPUProfile:
    """Detected CUDA hardware profile and derived runtime tuning."""

    name: str
    vram_mb: int
    compute_capability: str | None
    torch_cuda_version: str | None
    sage_attention_available: bool
    recommended_quant: str
    recommended_video_vae_quant: str
    comfy_extra_args: tuple[str, ...]
    enable_context_windows: bool

    @property
    def vram_gb(self) -> float:
        return round(self.vram_mb / 1024.0, 1)


def is_sage_attention_available() -> bool:
    """Return True if the sageattention Python package is importable."""
    return importlib.util.find_spec("sageattention") is not None


def detect_torch_cuda_version() -> str | None:
    """Return installed PyTorch CUDA version string (e.g. '13.0', '12.6'), or None."""
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch  # type: ignore[import-not-found]

        cuda_ver = getattr(torch.version, "cuda", None)
        return str(cuda_ver) if cuda_ver else None
    except Exception:
        return None


def is_cu130_or_newer(torch_cuda_version: str | None) -> bool:
    """Return True when PyTorch is built with CUDA >= 13.0 (required for int8_convrot)."""
    if not torch_cuda_version:
        return False
    parts = torch_cuda_version.strip().split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return False
    return (major, minor) >= (13, 0)


def _parse_compute_major(compute_cap: str | None) -> int:
    if not compute_cap:
        return 0
    try:
        return int(compute_cap.strip().split(".", 1)[0])
    except ValueError:
        return 0


def build_gpu_profile(
    name: str,
    vram_mb: int,
    compute_capability: str | None = None,
    *,
    torch_cuda_version: str | None = None,
    sage_attention: bool | None = None,
    force_no_sage: bool = False,
) -> GPUProfile:
    """Derive ComfyUI launch flags and optimal quantization for a GPU + PyTorch CUDA runtime.

    Colab A100 tuning:
    - >= 70 GB VRAM (A100 80GB / H100 80GB): native BF16 (`pruned_bf16`) + `fp16` video VAE,
      full-speed residency without `--lowvram`.
    - 36-69 GB VRAM (verified Colab A100-SXM4-40GB + 83.5GB RAM + PyTorch 2.14+cu130):
      - With cu130+: `pruned_int8_convrot` (19.53 GB) + `int8_convrot` video VAE (2.62 GB)
        + `nvfp4_awq` Qwen3-VL (14.61 GB) — official Comfy-Org cu130 recommendation (~37.3 GB).
      - Without cu130: falls back cleanly to `pruned_fp8_scaled` + `fp16` video VAE.
      - Adds `--reserve-vram 2.0` so ComfyUI async offloading smoothly utilizes host RAM.
    - 20-35 GB VRAM (24GB L4 23034 MiB / 3090 / 4090): same cu130 quant logic + `--lowvram`,
      with context windows OFF by default for native <= 362-frame (15s) MiniMax H3 clips.
    - < 20 GB VRAM (e.g. T4 15GB): same cu130 quant logic + `--lowvram` + context windows.
    """
    sage_ok = (
        False
        if force_no_sage
        else (is_sage_attention_available() if sage_attention is None else sage_attention)
    )
    # SageAttention kernels require Ampere (sm_80) or newer
    if sage_ok and compute_capability is not None and _parse_compute_major(compute_capability) < 8:
        sage_ok = False

    has_cu130 = is_cu130_or_newer(torch_cuda_version)

    args: list[str] = []
    if vram_mb >= 70_000:
        recommended_quant = "pruned_bf16"
        recommended_vae = "fp16"
        enable_ctx = False
    elif vram_mb >= 36_000:
        if has_cu130:
            recommended_quant = "pruned_int8_convrot"
            recommended_vae = "int8_convrot"
        else:
            recommended_quant = "pruned_fp8_scaled"
            recommended_vae = "fp16"
        args.extend(["--reserve-vram", "2.0"])
        enable_ctx = False
    else:
        if has_cu130:
            recommended_quant = "pruned_int8_convrot"
            recommended_vae = "int8_convrot"
        else:
            recommended_quant = "pruned_fp8_scaled"
            recommended_vae = "fp16"
        args.append("--lowvram")
        enable_ctx = vram_mb < 20_000

    if sage_ok:
        args.append("--use-sage-attention")

    return GPUProfile(
        name=name,
        vram_mb=vram_mb,
        compute_capability=compute_capability,
        torch_cuda_version=torch_cuda_version,
        sage_attention_available=sage_ok,
        recommended_quant=recommended_quant,
        recommended_video_vae_quant=recommended_vae,
        comfy_extra_args=tuple(args),
        enable_context_windows=enable_ctx,
    )


def resolve_quant_choice(requested_quant: str, gpu_profile: GPUProfile | None) -> str:
    """Resolve 'auto' to a concrete Comfy-Org/MiniMax-H3 diffusion quantization."""
    if requested_quant not in SUPPORTED_QUANTS:
        raise ValueError(f"Unsupported quant {requested_quant!r}; expected one of {SUPPORTED_QUANTS}")
    if requested_quant != "auto":
        return requested_quant
    if gpu_profile is None:
        return "pruned_int8_convrot"
    return gpu_profile.recommended_quant


def resolve_video_vae_quant_choice(requested_vae: str, gpu_profile: GPUProfile | None) -> str:
    """Resolve 'auto' to a concrete MiniMax H3 Video VAE precision ('fp16' or 'int8_convrot')."""
    if requested_vae not in SUPPORTED_VIDEO_VAE_QUANTS:
        raise ValueError(
            f"Unsupported video_vae_quant {requested_vae!r}; expected one of {SUPPORTED_VIDEO_VAE_QUANTS}"
        )
    if requested_vae != "auto":
        return requested_vae
    if gpu_profile is None:
        return "int8_convrot"
    return gpu_profile.recommended_video_vae_quant


def resolve_context_windows_choice(requested: str, gpu_profile: GPUProfile | None) -> bool:
    """Resolve '--context-windows' ('auto'|'on'|'off') to a boolean flag."""
    if requested not in SUPPORTED_CONTEXT_WINDOWS:
        raise ValueError(
            f"Unsupported context_windows {requested!r}; expected one of {SUPPORTED_CONTEXT_WINDOWS}"
        )
    if requested == "on":
        return True
    if requested == "off":
        return False
    return gpu_profile.enable_context_windows if gpu_profile is not None else False


def detect_gpu_profile(*, force_no_sage: bool = False) -> GPUProfile | None:
    """Probe the local GPU via nvidia-smi and PyTorch CUDA version. Returns None if no GPU."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 2:
        return None
    name = parts[0]
    try:
        vram_mb = int(float(parts[1]))
    except ValueError:
        return None
    compute_cap = parts[2] if len(parts) >= 3 and parts[2] else None
    torch_cuda = detect_torch_cuda_version()
    return build_gpu_profile(
        name=name,
        vram_mb=vram_mb,
        compute_capability=compute_cap,
        torch_cuda_version=torch_cuda,
        force_no_sage=force_no_sage,
    )
