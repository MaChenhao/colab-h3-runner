"""Offline tests for GPU/VRAM + PyTorch CUDA auto-adaptation (Colab A100 40GB cu130, 80GB, 24GB)."""

from __future__ import annotations

from colab_h3_runner.gpu_profile import (
    build_gpu_profile,
    is_cu130_or_newer,
    resolve_context_windows_choice,
    resolve_quant_choice,
    resolve_video_vae_quant_choice,
)
import pytest


def test_cu130_version_detection() -> None:
    assert is_cu130_or_newer("13.0") is True
    assert is_cu130_or_newer("13.1") is True
    assert is_cu130_or_newer("12.8") is False
    assert is_cu130_or_newer("12.4") is False
    assert is_cu130_or_newer(None) is False


def test_colab_a100_40gb_cu130_picks_int8_convrot_and_offload() -> None:
    # Verified live Colab A100 runtime: A100-SXM4-40GB + PyTorch 2.14.1+cu130
    prof = build_gpu_profile(
        "NVIDIA A100-SXM4-40GB",
        40960,
        "8.0",
        torch_cuda_version="13.0",
        sage_attention=False,
    )
    assert prof.recommended_quant == "pruned_int8_convrot"
    assert prof.recommended_video_vae_quant == "int8_convrot"
    assert resolve_quant_choice("auto", prof) == "pruned_int8_convrot"
    assert resolve_video_vae_quant_choice("auto", prof) == "int8_convrot"
    assert "--reserve-vram" in prof.comfy_extra_args
    assert "--lowvram" not in prof.comfy_extra_args
    assert prof.enable_context_windows is False


def test_a100_40gb_cu124_falls_back_to_fp8_scaled() -> None:
    prof = build_gpu_profile(
        "NVIDIA A100-SXM4-40GB",
        40960,
        "8.0",
        torch_cuda_version="12.4",
        sage_attention=False,
    )
    assert prof.recommended_quant == "pruned_fp8_scaled"
    assert prof.recommended_video_vae_quant == "fp16"
    assert resolve_quant_choice("auto", prof) == "pruned_fp8_scaled"
    assert resolve_video_vae_quant_choice("auto", prof) == "fp16"
    assert "--reserve-vram" in prof.comfy_extra_args


def test_a100_80gb_profile() -> None:
    prof = build_gpu_profile(
        "NVIDIA A100-SXM4-80GB",
        81920,
        "8.0",
        torch_cuda_version="13.0",
        sage_attention=True,
    )
    assert prof.recommended_quant == "pruned_bf16"
    assert prof.recommended_video_vae_quant == "fp16"
    assert resolve_quant_choice("auto", prof) == "pruned_bf16"
    assert "--lowvram" not in prof.comfy_extra_args
    assert "--use-sage-attention" in prof.comfy_extra_args
    assert prof.enable_context_windows is False


def test_24gb_profile_enables_lowvram_without_context_windows() -> None:
    # Real Colab NVIDIA L4 reports 23034 MiB VRAM
    l4 = build_gpu_profile(
        "NVIDIA L4",
        23034,
        "8.9",
        torch_cuda_version="13.0",
        sage_attention=True,
    )
    assert l4.recommended_quant == "pruned_int8_convrot"
    assert l4.recommended_video_vae_quant == "int8_convrot"
    assert "--lowvram" in l4.comfy_extra_args
    assert "--use-sage-attention" in l4.comfy_extra_args
    assert l4.enable_context_windows is False

    rtx = build_gpu_profile(
        "NVIDIA GeForce RTX 4090",
        24576,
        "8.9",
        torch_cuda_version="12.4",
        sage_attention=True,
    )
    assert rtx.recommended_quant == "pruned_fp8_scaled"
    assert "--lowvram" in rtx.comfy_extra_args
    assert rtx.enable_context_windows is False


def test_under_20gb_profile_enables_context_windows() -> None:
    t4 = build_gpu_profile(
        "Tesla T4",
        15360,
        "7.5",
        torch_cuda_version="12.4",
        sage_attention=False,
    )
    assert "--lowvram" in t4.comfy_extra_args
    assert t4.enable_context_windows is True


def test_resolve_context_windows_choice() -> None:
    l4 = build_gpu_profile("NVIDIA L4", 23034, "8.9", torch_cuda_version="13.0", sage_attention=True)
    t4 = build_gpu_profile("Tesla T4", 15360, "7.5", torch_cuda_version="12.4", sage_attention=False)

    assert resolve_context_windows_choice("auto", l4) is False
    assert resolve_context_windows_choice("auto", t4) is True
    assert resolve_context_windows_choice("auto", None) is False
    assert resolve_context_windows_choice("on", l4) is True
    assert resolve_context_windows_choice("on", None) is True
    assert resolve_context_windows_choice("off", t4) is False
    with pytest.raises(ValueError, match="Unsupported context_windows"):
        resolve_context_windows_choice("invalid", l4)


def test_pre_ampere_and_force_no_sage() -> None:
    t4 = build_gpu_profile("Tesla T4", 15360, "7.5", torch_cuda_version="12.4", sage_attention=True)
    assert t4.sage_attention_available is False
    assert "--use-sage-attention" not in t4.comfy_extra_args

    a100_no_sage = build_gpu_profile("NVIDIA A100-SXM4-80GB", 81920, "8.0", force_no_sage=True)
    assert "--use-sage-attention" not in a100_no_sage.comfy_extra_args
    assert resolve_quant_choice("pruned_int8_convrot", a100_no_sage) == "pruned_int8_convrot"
    assert resolve_video_vae_quant_choice("fp16", a100_no_sage) == "fp16"
