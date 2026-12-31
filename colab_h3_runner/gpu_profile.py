"""GPU/VRAM probing via nvidia-smi and adaptive ComfyUI / quantization profiles."""

from __future__ import annotations

import importlib.util
import subprocess
from dataclasses import dataclass

from .constants import SUPPORTED_QUANTS


@dataclass(frozen=True)
class GPUProfile:
    """Detected CUDA hardware profile and derived runtime tuning."""

    name: str
    vram_mb: int
    compute_capability: str | None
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
    sage_attention: bool | None = None,
    force_no_sage: bool = False,
) -> GPUProfile:
    """Derive ComfyUI launch flags and optimal quantization for a GPU.

    Colab A100 tuning:
    - >= 70 GB VRAM (A100 80GB / H100 80GB): native BF16 (`pruned_bf16`) + fp16 video VAE,
      full-speed residency without `--lowvram`.
    - 36-69 GB VRAM (A100 40GB / L40S 48GB): `pruned_fp8_scaled` + fp16 video VAE (no cu130
      dependency), `--reserve-vram 2.0` so ComfyUI async offload leverages Colab 83GB RAM.
    - < 36 GB VRAM (24GB L4 / 3090 / 4090): `pruned_fp8_scaled` + fp16 video VAE,
      `--lowvram`, and context windows enabled for long clips.
    """
    sage_ok = (
        False
        if force_no_sage
        else (is_sage_attention_available() if sage_attention is None else sage_attention)
    )
    # SageAttention kernels require Ampere (sm_80) or newer
    if sage_ok and compute_capability is not None and _parse_compute_major(compute_capability) < 8:
        sage_ok = False

    args: list[str] = []
    if vram_mb >= 70_000:
        recommended_quant = "pruned_bf16"
        recommended_vae = "fp16"
        enable_ctx = False
    elif vram_mb >= 36_000:
        recommended_quant = "pruned_fp8_scaled"
        recommended_vae = "fp16"
        args.extend(["--reserve-vram", "2.0"])
        enable_ctx = False
    else:
        recommended_quant = "pruned_fp8_scaled"
        recommended_vae = "fp16"
        args.append("--lowvram")
        enable_ctx = True

    if sage_ok:
        args.append("--use-sage-attention")

    return GPUProfile(
        name=name,
        vram_mb=vram_mb,
        compute_capability=compute_capability,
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
        return "pruned_fp8_scaled"
    return gpu_profile.recommended_quant


def detect_gpu_profile(*, force_no_sage: bool = False) -> GPUProfile | None:
    """Probe the local GPU via nvidia-smi. Returns None when no NVIDIA GPU is available."""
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
    return build_gpu_profile(
        name=name,
        vram_mb=vram_mb,
        compute_capability=compute_cap,
        force_no_sage=force_no_sage,
    )
