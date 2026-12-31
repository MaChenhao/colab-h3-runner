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
    """Single weight file inside Comfy-Org/MiniMax-H3 and ComfyUI/models/."""

    role: str
    repo_path: str
    approx_gb: float

    @property
    def filename(self) -> str:
        return self.repo_path.rsplit("/", 1)[-1]

    @property
    def subdir(self) -> str:
        return self.repo_path.split("/", 1)[0]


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
