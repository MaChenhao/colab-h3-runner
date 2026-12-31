"""Offline tests for GPU/VRAM auto-adaptation (A100 80GB, A100 40GB, 24GB, SageAttention)."""

from __future__ import annotations

from colab_h3_runner.gpu_profile import build_gpu_profile, resolve_quant_choice


def test_a100_80gb_profile() -> None:
    prof = build_gpu_profile("NVIDIA A100-SXM4-80GB", 81920, "8.0", sage_attention=True)
    assert prof.recommended_quant == "pruned_bf16"
    assert resolve_quant_choice("auto", prof) == "pruned_bf16"
    assert "--lowvram" not in prof.comfy_extra_args
    assert "--use-sage-attention" in prof.comfy_extra_args
    assert prof.enable_context_windows is False


def test_a100_40gb_profile() -> None:
    prof = build_gpu_profile("NVIDIA A100-SXM4-40GB", 40960, "8.0", sage_attention=False)
    assert prof.recommended_quant == "pruned_fp8_scaled"
    assert resolve_quant_choice("auto", prof) == "pruned_fp8_scaled"
    assert "--reserve-vram" in prof.comfy_extra_args
    assert "--lowvram" not in prof.comfy_extra_args
    assert "--use-sage-attention" not in prof.comfy_extra_args
    assert prof.enable_context_windows is False


def test_24gb_profile_enables_lowvram_and_context_windows() -> None:
    prof = build_gpu_profile("NVIDIA L4", 24576, "8.9", sage_attention=True)
    assert prof.recommended_quant == "pruned_fp8_scaled"
    assert "--lowvram" in prof.comfy_extra_args
    assert "--use-sage-attention" in prof.comfy_extra_args
    assert prof.enable_context_windows is True


def test_pre_ampere_and_force_no_sage() -> None:
    t4 = build_gpu_profile("Tesla T4", 15360, "7.5", sage_attention=True)
    assert t4.sage_attention_available is False
    assert "--use-sage-attention" not in t4.comfy_extra_args

    a100_no_sage = build_gpu_profile("NVIDIA A100-SXM4-80GB", 81920, "8.0", force_no_sage=True)
    assert "--use-sage-attention" not in a100_no_sage.comfy_extra_args
    assert resolve_quant_choice("pruned_int8_convrot", a100_no_sage) == "pruned_int8_convrot"
