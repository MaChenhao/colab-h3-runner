"""Constants, contract limits, exit codes, and Comfy-Org/MiniMax-H3 weight registry."""

from __future__ import annotations

from dataclasses import dataclass

# Strict CLI exit codes
EXIT_OK = 0
EXIT_PARTIAL_FAILURE = 1
EXIT_FATAL_ERROR = 2

# Manifest contract constants
MANIFEST_SCHEMA = "heroine_studio_h3_video_v1"
SUPPORTED_MODES = ("t2v", "i2v", "fl2v", "mid_peak", "r2v")
SUPPORTED_AUDIO_MODES = ("generate", "mute")
SUPPORTED_FRAME_FITS = ("strict_16_9", "contain_blur", "crop_center")
SUPPORTED_QUANTS = (
    "auto",
    "pruned_bf16",
    "pruned_fp8_scaled",
    "pruned_int8_convrot",
    "pruned_w6a8",
    "int8_convrot",
    "bf16",
)
SUPPORTED_TEXT_ENCODER_QUANTS = ("nvfp4_awq", "int8_convrot", "bf16")
SUPPORTED_VIDEO_VAE_QUANTS = ("auto", "fp16", "int8_convrot")
SUPPORTED_CONTEXT_WINDOWS = ("auto", "on", "off")
DEFAULT_SAMPLER = "res_multistep"
DEFAULT_SCHEDULER = "simple"
DEFAULT_STEPS = 25

# Video geometry & temporal constraints (ComfyUI nodes_minimax_h3.py)
REQUIRED_FPS = 24
CANVAS_MULTIPLE = 32
MAX_SIDE = 1344
MAX_PIXELS = 1_032_192  # 1344 * 768
STRICT_16_9_MIN_RATIO = 1.70
STRICT_16_9_MAX_RATIO = 1.85
FRAME_GRID_STEP = 17
FRAME_GRID_OFFSET = 5
MIN_FRAMES = 5
CONTINUE_GUIDE_FRAMES = 22  # 17 * 1 + 5
DEFAULT_UPSCALE_FACTOR = 1.5
MID_PEAK_AUDIO_CROSSFADE_SEC = 0.04  # 40ms acrossfade

# Hugging Face source repository
HF_REPO_ID = "Comfy-Org/MiniMax-H3"

# Default ComfyUI connection
DEFAULT_COMFY_HOST = "127.0.0.1"
DEFAULT_COMFY_PORT = 8188
DEFAULT_COMFY_DIR = "/content/ComfyUI"
MIN_COMFY_VERSION = (0, 30, 0)

# Official ComfyUI >= 0.30.0 MiniMax H3 node class_types
NODE_UNET_LOADER = "UNETLoader"
NODE_LORA_LOADER_MODEL_ONLY = "LoraLoaderModelOnly"
NODE_CLIP_LOADER = "CLIPLoader"
NODE_VAE_LOADER = "VAELoader"
NODE_LATENT_UPSCALE_LOADER = "LatentUpscaleModelLoader"
NODE_IMAGE_TO_VIDEO = "MiniMaxH3ImageToVideo"
NODE_REFERENCE_TO_VIDEO = "MiniMaxH3ReferenceToVideo"
NODE_ADD_GUIDE = "MiniMaxH3AddGuide"
NODE_LATENT_UPSCALE = "MiniMaxH3LatentUpscaleWithModel"
NODE_SIGMA_SHIFT = "MiniMaxH3SigmaShift"
NODE_CONTEXT_WINDOWS = "MiniMaxH3ContextWindows"
NODE_RANDOM_NOISE = "RandomNoise"
NODE_KSAMPLER_SELECT = "KSamplerSelect"
NODE_BASIC_SCHEDULER = "BasicScheduler"
NODE_BASIC_GUIDER = "BasicGuider"
NODE_SPLIT_SIGMAS = "SplitSigmas"
NODE_SAMPLER_CUSTOM_ADVANCED = "SamplerCustomAdvanced"
NODE_VAE_DECODE = "VAEDecode"
NODE_VAE_DECODE_AUDIO = "VAEDecodeAudio"
NODE_CREATE_VIDEO = "CreateVideo"
NODE_SAVE_VIDEO = "SaveVideo"
NODE_LOAD_IMAGE = "LoadImage"
NODE_LOAD_VIDEO = "LoadVideo"
NODE_GET_VIDEO_COMPONENTS = "GetVideoComponents"
NODE_LOAD_AUDIO = "LoadAudio"


@dataclass(frozen=True)
class ModelSpec:
    """Single weight file inside a Hugging Face repo and ComfyUI/models/."""

    role: str
    repo_path: str
    approx_gb: float
    repo_id: str = HF_REPO_ID
    local_relpath_override: str | None = None

    @property
    def filename(self) -> str:
        return self.repo_path.rsplit("/", 1)[-1]

    @property
    def local_relpath(self) -> str:
        return self.local_relpath_override or self.repo_path

    @property
    def subdir(self) -> str:
        return self.local_relpath.split("/", 1)[0]


@dataclass(frozen=True)
class TurboVariant:
    """Verified ComfyUI Turbo LoRA specification for one H3 model family (fl2va or ref2va)."""

    model: ModelSpec
    default_steps: int
    sampler: str
    scheduler: str
    shift_video: float
    shift_audio: float
    lora_strength: float
    pruned_safe: bool
    caveat: str | None = None


@dataclass(frozen=True)
class TurboPreset:
    """Named Turbo acceleration preset covering fl2va and/or ref2va H3 backbones."""

    name: str
    description: str
    fl2va: TurboVariant | None = None
    ref2va: TurboVariant | None = None


def _lora_spec(repo_id: str, repo_path: str, approx_gb: float) -> ModelSpec:
    filename = repo_path.rsplit("/", 1)[-1]
    local_relpath = f"loras/{filename}"
    return ModelSpec(
        role=f"lora:{filename}",
        repo_path=repo_path,
        approx_gb=approx_gb,
        repo_id=repo_id,
        local_relpath_override=None if repo_path == local_relpath else local_relpath,
    )


_LIGHTX2V_TURBO_REPO = "lightx2v/Minimax-h3-Turbo"
_LIGHTX2V_FUSION_REPO = "lightx2v/Minimax-H3-Turbo-Fusion"
_LARRY_TURBO_REPO = "larryvrh/MiniMax-H3-Turbo-Lora"

_ADALN_UNPRUNED_WARNING_V12 = (
    "lightx2v_8step_v12_full contains 153 unpruned adaln_proj.linear LoRA tensors (no diff_b). "
    "On pruned_* checkpoints, stock LoraLoaderModelOnly cannot apply those adaLN updates cleanly; "
    "prefer --quant int8_convrot or --quant bf16, or switch to --turbo lightx2v_8step (v1.1, pruned-safe)."
)
_ADALN_UNPRUNED_WARNING_LARRY = (
    "larry_v4 contains 102 unpruned adaln_proj.linear LoRA tensors (no diff_b). "
    "On pruned_* checkpoints, Larry's weights require the Larryvrh/ComfyUI-MiniMax-H3-Turbo custom node "
    "(with h3_silu_temb_grid.safetensors) instead of stock LoraLoaderModelOnly; "
    "prefer --quant int8_convrot or --quant bf16, or switch to --turbo lightx2v_4step / lightx2v_8step."
)

TURBO_PRESETS: dict[str, TurboPreset] = {
    "lightx2v_4step": TurboPreset(
        name="lightx2v_4step",
        description="LightX2V 4-step 768p ComfyUI LoRAs (FL2V v1.3 shift 6/3, REF2V v1.0 shift 12/3; pruned-safe).",
        fl2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
                1.82,
            ),
            default_steps=4,
            sampler="euler",
            scheduler="simple",
            shift_video=6.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
        ref2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                1.82,
            ),
            default_steps=4,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
    ),
    "lightx2v_8step": TurboPreset(
        name="lightx2v_8step",
        description="LightX2V 8-step 768p ComfyUI LoRAs (FL2V v1.1 shift 6/3, REF2V v1.1 shift 12/3; pruned-safe).",
        fl2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                1.82,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=6.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
        ref2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                1.82,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
    ),
    "lightx2v_8step_v10": TurboPreset(
        name="lightx2v_8step_v10",
        description="Comfy-Org template FL2V 8-step v1.0 (544p mixed, shift 12/3) + REF2V 8-step v1.0 (shift 12/3; pruned-safe).",
        fl2va=TurboVariant(
            model=_lora_spec(
                HF_REPO_ID,
                "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                1.82,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
        ref2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
                1.82,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
    ),
    "lightx2v_fusion_4step": TurboPreset(
        name="lightx2v_fusion_4step",
        description="LightX2V Ref2VA Turbo Fusion 4-step Lite r32 (pruned diff_b converted, shift 12/3; r2v only).",
        fl2va=None,
        ref2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_FUSION_REPO,
                "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
                0.76,
            ),
            default_steps=4,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
    ),
    "lightx2v_fusion_8step": TurboPreset(
        name="lightx2v_fusion_8step",
        description="LightX2V Ref2VA Turbo Fusion 8-step Lite r32 (pruned diff_b converted, shift 12/3; r2v only).",
        fl2va=None,
        ref2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_FUSION_REPO,
                "pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors",
                0.76,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=True,
        ),
    ),
    "lightx2v_8step_v12_full": TurboPreset(
        name="lightx2v_8step_v12_full",
        description="LightX2V FL2V/Ref2VA 8-step v1.2 (shift 12/3; contains unpruned adaLN keys — best on unpruned bf16/int8_convrot).",
        fl2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
                1.97,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=False,
            caveat=_ADALN_UNPRUNED_WARNING_V12,
        ),
        ref2va=TurboVariant(
            model=_lora_spec(
                _LIGHTX2V_TURBO_REPO,
                "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
                1.97,
            ),
            default_steps=8,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=False,
            caveat=_ADALN_UNPRUNED_WARNING_V12,
        ),
    ),
    "larry_v4": TurboPreset(
        name="larry_v4",
        description="larryvrh MiniMax-H3 Turbo v4 step-600 EMA (6 steps, shift 12/3; unpruned adaLN keys; fl2va/t2v/i2v/mid_peak only).",
        fl2va=TurboVariant(
            model=_lora_spec(
                _LARRY_TURBO_REPO,
                "minimax_h3_turbo_v4_step600_ema.safetensors",
                0.73,
            ),
            default_steps=6,
            sampler="euler",
            scheduler="simple",
            shift_video=12.0,
            shift_audio=3.0,
            lora_strength=1.0,
            pruned_safe=False,
            caveat=_ADALN_UNPRUNED_WARNING_LARRY,
        ),
        ref2va=None,
    ),
}

SUPPORTED_TURBO_PRESETS: tuple[str, ...] = ("off", *TURBO_PRESETS.keys())


def resolve_turbo_variant(preset_name: str, mode: str) -> TurboVariant | None:
    """Return the TurboVariant for (preset_name, job_mode), or None if off or unsupported for mode."""
    if preset_name == "off":
        return None
    preset = TURBO_PRESETS.get(preset_name)
    if preset is None:
        raise ValueError(
            f"Unsupported turbo preset: {preset_name!r} (expected one of {SUPPORTED_TURBO_PRESETS})"
        )
    if mode == "r2v":
        return preset.ref2va
    return preset.fl2va


FL2VA_MODELS: dict[str, ModelSpec] = {
    "pruned_bf16": ModelSpec(
        "fl2va_unet",
        "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
        37.46,
    ),
    "pruned_fp8_scaled": ModelSpec(
        "fl2va_unet",
        "diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        19.52,
    ),
    "pruned_int8_convrot": ModelSpec(
        "fl2va_unet",
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        19.53,
    ),
    "pruned_w6a8": ModelSpec(
        "fl2va_unet",
        "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
        14.89,
    ),
    "int8_convrot": ModelSpec(
        "fl2va_unet",
        "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
        31.70,
    ),
    "bf16": ModelSpec(
        "fl2va_unet",
        "diffusion_models/minimax_h3_fl2va_bf16.safetensors",
        61.73,
    ),
}

REF2VA_MODELS: dict[str, ModelSpec] = {
    "pruned_bf16": ModelSpec(
        "ref2va_unet",
        "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        37.46,
    ),
    "pruned_fp8_scaled": ModelSpec(
        "ref2va_unet",
        "diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        19.52,
    ),
    "pruned_int8_convrot": ModelSpec(
        "ref2va_unet",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        19.53,
    ),
    "pruned_w6a8": ModelSpec(
        "ref2va_unet",
        "diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors",
        14.89,
    ),
    "int8_convrot": ModelSpec(
        "ref2va_unet",
        "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
        31.70,
    ),
    "bf16": ModelSpec(
        "ref2va_unet",
        "diffusion_models/minimax_h3_ref2va_bf16.safetensors",
        61.73,
    ),
}

TEXT_ENCODER_MODELS: dict[str, ModelSpec] = {
    "nvfp4_awq": ModelSpec(
        "text_encoder",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        14.61,
    ),
    "int8_convrot": ModelSpec(
        "text_encoder",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        25.28,
    ),
    "bf16": ModelSpec(
        "text_encoder",
        "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
        47.97,
    ),
}

VIDEO_VAE_MODELS: dict[str, ModelSpec] = {
    "fp16": ModelSpec(
        "video_vae",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        4.85,
    ),
    "int8_convrot": ModelSpec(
        "video_vae",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        2.62,
    ),
}

AUDIO_VAE_MODEL = ModelSpec(
    "audio_vae",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    0.56,
)

LATENT_UPSCALER_MODEL = ModelSpec(
    "latent_upscaler",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors",
    0.64,
)
