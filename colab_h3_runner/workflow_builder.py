"""Dynamic ComfyUI >= 0.30.0 API workflow builder for MiniMax H3 modes.

Supported official node topologies:
- t2v / i2v / fl2v (including last_frame-only): MiniMaxH3ImageToVideo
- mid_peak: split into two sequential fl2v segments (pre: start->peak, post: peak->end)
- r2v: MiniMaxH3ReferenceToVideo (dot-notation Autogrow ref_images/ref_videos/ref_audios)
- continue_from_prev: native MiniMaxH3AddGuide anchoring 22-frame clip + audio at frame_idx=0
- refine_upscale: Pass-1 base sampling -> MiniMaxH3LatentUpscaleWithModel -> SplitSigmas -> Pass-2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .constants import (
    CANVAS_MULTIPLE,
    DEFAULT_SAMPLER,
    DEFAULT_SCHEDULER,
    NODE_ADD_GUIDE,
    NODE_BASIC_GUIDER,
    NODE_BASIC_SCHEDULER,
    NODE_CLIP_LOADER,
    NODE_CONTEXT_WINDOWS,
    NODE_CREATE_VIDEO,
    NODE_GET_VIDEO_COMPONENTS,
    NODE_IMAGE_TO_VIDEO,
    NODE_KSAMPLER_SELECT,
    NODE_LATENT_UPSCALE,
    NODE_LATENT_UPSCALE_LOADER,
    NODE_LOAD_AUDIO,
    NODE_LOAD_IMAGE,
    NODE_LOAD_VIDEO,
    NODE_LORA_LOADER_MODEL_ONLY,
    NODE_RANDOM_NOISE,
    NODE_REFERENCE_TO_VIDEO,
    NODE_SAMPLER_CUSTOM_ADVANCED,
    NODE_SAVE_VIDEO,
    NODE_SIGMA_SHIFT,
    NODE_SPLIT_SIGMAS,
    NODE_UNET_LOADER,
    NODE_VAE_DECODE,
    NODE_VAE_DECODE_AUDIO,
    NODE_VAE_LOADER,
    REQUIRED_FPS,
    resolve_turbo_variant,
)
from .manifest import VideoJob
from .weights import WeightPlan


@dataclass(frozen=True)
class SegmentSpec:
    """Single ComfyUI sampling pass specification (one job or one half of mid_peak)."""

    tag: str
    mode: str  # t2v, i2v, fl2v, r2v
    prompt: str
    width: int
    height: int
    frames: int
    steps: int
    cfg: float
    seed: int
    audio_mode: str
    refine_upscale: bool = False
    upscale_factor: float = 1.5
    ref_image_size: str = "match"
    first_frame_upload: str | None = None
    last_frame_upload: str | None = None
    ref_image_uploads: list[str] = field(default_factory=list)
    ref_video_uploads: list[str] = field(default_factory=list)
    ref_audio_uploads: list[str] = field(default_factory=list)
    continue_clip_upload: str | None = None
    turbo: str = "off"
    sampler: str = DEFAULT_SAMPLER
    scheduler: str = DEFAULT_SCHEDULER
    lora_strength: float | None = None
    shift_video: float | None = None
    shift_audio: float | None = None


def compute_base_resolution(width: int, height: int, upscale_factor: float = 1.5) -> tuple[int, int]:
    """Compute Pass-1 base resolution (aligned to 32) prior to 3D Latent Upscale."""
    base_w = max(CANVAS_MULTIPLE, round((width / upscale_factor) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    base_h = max(CANVAS_MULTIPLE, round((height / upscale_factor) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return min(base_w, width), min(base_h, height)


def split_mid_peak_segments(
    job: VideoJob,
    *,
    start_frame_upload: str | None,
    peak_frame_upload: str,
    end_frame_upload: str | None,
    continue_clip_upload: str | None = None,
) -> tuple[SegmentSpec, SegmentSpec]:
    """Split a mid_peak job into two sequential fl2v SegmentSpecs.

    - Part 1 (蓄力 -> 巅峰): start=start_frame (optional) -> end=peak_frame
    - Part 2 (巅峰 -> 余韵): start=peak_frame -> end=end_frame (optional)
    """
    if job.mode != "mid_peak":
        raise ValueError(f"split_mid_peak_segments requires mode='mid_peak', got {job.mode!r}")

    part1 = SegmentSpec(
        tag=f"{job.tag}_part1",
        mode="fl2v",
        prompt=job.resolved_pre_prompt(),
        width=job.width,
        height=job.height,
        frames=job.resolved_pre_frames(),
        steps=job.steps,
        cfg=job.cfg,
        seed=job.seed,
        audio_mode=job.audio_mode,
        refine_upscale=job.refine_upscale,
        upscale_factor=job.upscale_factor,
        first_frame_upload=start_frame_upload,
        last_frame_upload=peak_frame_upload,
        continue_clip_upload=continue_clip_upload,
        turbo=job.turbo,
        sampler=job.sampler,
        scheduler=job.scheduler,
        lora_strength=job.lora_strength,
        shift_video=job.shift_video,
        shift_audio=job.shift_audio,
    )
    part2 = SegmentSpec(
        tag=f"{job.tag}_part2",
        mode="fl2v",
        prompt=job.resolved_post_prompt(),
        width=job.width,
        height=job.height,
        frames=job.resolved_post_frames(),
        steps=job.steps,
        cfg=job.cfg,
        seed=job.seed + 1,
        audio_mode=job.audio_mode,
        refine_upscale=job.refine_upscale,
        upscale_factor=job.upscale_factor,
        first_frame_upload=peak_frame_upload,
        last_frame_upload=end_frame_upload,
        continue_clip_upload=None,
        turbo=job.turbo,
        sampler=job.sampler,
        scheduler=job.scheduler,
        lora_strength=job.lora_strength,
        shift_video=job.shift_video,
        shift_audio=job.shift_audio,
    )
    return part1, part2


class _GraphAllocator:
    def __init__(self) -> None:
        self._counter = 0
        self.graph: dict[str, dict[str, Any]] = {}

    def add(self, class_type: str, inputs: dict[str, Any]) -> str:
        self._counter += 1
        node_id = str(self._counter)
        self.graph[node_id] = {"class_type": class_type, "inputs": inputs}
        return node_id


def build_segment_workflow(
    segment: SegmentSpec,
    weight_plan: WeightPlan,
    *,
    enable_context_windows: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI >= 0.30.0 API prompt graph for a single MiniMax H3 segment."""
    if segment.mode not in ("t2v", "i2v", "fl2v", "r2v"):
        raise ValueError(f"Unsupported segment mode: {segment.mode!r}")

    if segment.mode == "r2v":
        unet_spec = weight_plan.ref2va_model
    else:
        unet_spec = weight_plan.fl2va_model

    if unet_spec is None:
        raise ValueError(f"WeightPlan is missing UNET required for mode={segment.mode!r}")
    if weight_plan.text_encoder is None or weight_plan.video_vae is None:
        raise ValueError("WeightPlan is missing text_encoder or video_vae")

    need_audio_vae = (
        segment.audio_mode == "generate"
        or (segment.mode == "r2v" and (bool(segment.ref_audio_uploads) or bool(segment.ref_video_uploads)))
    )
    if need_audio_vae and weight_plan.audio_vae is None:
        raise ValueError("WeightPlan is missing audio_vae required by this segment")
    if segment.refine_upscale and weight_plan.latent_upscaler is None:
        raise ValueError("WeightPlan is missing latent_upscaler required for refine_upscale=True")

    g = _GraphAllocator()

    # 1. Model loaders
    unet_id = g.add(
        NODE_UNET_LOADER,
        {"unet_name": unet_spec.filename, "weight_dtype": "default"},
    )
    model_ref: list[Any] = [unet_id, 0]

    # Optional Turbo LoRA + MiniMaxH3SigmaShift (placed before ContextWindows / BasicGuider / BasicScheduler)
    if segment.turbo != "off":
        turbo_variant = resolve_turbo_variant(segment.turbo, segment.mode)
        if turbo_variant is None:
            raise ValueError(
                f"Turbo preset {segment.turbo!r} is not supported for mode {segment.mode!r}"
            )
        available_loras = {m.local_relpath for m in weight_plan.loras}
        if turbo_variant.model.local_relpath not in available_loras:
            raise ValueError(
                f"WeightPlan is missing LoRA {turbo_variant.model.local_relpath!r} required for turbo={segment.turbo!r}"
            )
        lora_strength = (
            segment.lora_strength
            if segment.lora_strength is not None
            else turbo_variant.lora_strength
        )
        lora_id = g.add(
            NODE_LORA_LOADER_MODEL_ONLY,
            {
                "model": model_ref,
                "lora_name": turbo_variant.model.filename,
                "strength_model": lora_strength,
            },
        )
        shift_video = (
            segment.shift_video
            if segment.shift_video is not None
            else turbo_variant.shift_video
        )
        shift_audio = (
            segment.shift_audio
            if segment.shift_audio is not None
            else turbo_variant.shift_audio
        )
        shift_id = g.add(
            NODE_SIGMA_SHIFT,
            {
                "model": [lora_id, 0],
                "shift_video": shift_video,
                "shift_audio": shift_audio,
            },
        )
        model_ref = [shift_id, 0]

    if enable_context_windows:
        context_length = max(22, min(segment.frames, 124))
        context_overlap = 39 if context_length >= 56 else 5
        carry_frames = 22 if context_overlap >= 22 else 5
        # ComfyUI's MiniMaxH3._window_payload() already slices minimax_keyframes (first_frame /
        # last_frame) per window; split_conds_to_windows only splits multi-cond ConditioningCombine
        # lists and is a no-op for single-prompt segments. Using sequential_steps (>0) with
        # freenoise=False and carry_frames=22 (17*1+5) avoids joint pyramid cross-fades and
        # FreeNoise repetition resetting i2v/fl2v windows back toward first_frame.
        sequential_steps = max(1, (segment.steps * 2) // 3)
        ctx_id = g.add(
            NODE_CONTEXT_WINDOWS,
            {
                "model": model_ref,
                "context_length": context_length,
                "context_overlap": context_overlap,
                "fuse_method": "pyramid",
                "freenoise": False,
                "split_conds_to_windows": False,
                "sequential_steps": sequential_steps,
                "carry_frames": carry_frames,
            },
        )
        model_ref = [ctx_id, 0]

    clip_id = g.add(
        NODE_CLIP_LOADER,
        {
            "clip_name": weight_plan.text_encoder.filename,
            "type": "minimax",
            "device": "default",
        },
    )
    video_vae_id = g.add(
        NODE_VAE_LOADER,
        {"vae_name": weight_plan.video_vae.filename},
    )
    audio_vae_id: str | None = None
    if need_audio_vae and weight_plan.audio_vae is not None:
        audio_vae_id = g.add(
            NODE_VAE_LOADER,
            {"vae_name": weight_plan.audio_vae.filename},
        )

    # 2. Load media inputs once so Pass-1 and Pass-2 (refine_upscale) can reuse them
    first_frame_id = (
        g.add(NODE_LOAD_IMAGE, {"image": segment.first_frame_upload})
        if segment.first_frame_upload
        else None
    )
    last_frame_id = (
        g.add(NODE_LOAD_IMAGE, {"image": segment.last_frame_upload})
        if segment.last_frame_upload
        else None
    )

    ref_image_ids = [
        g.add(NODE_LOAD_IMAGE, {"image": name}) for name in segment.ref_image_uploads
    ]
    ref_video_component_ids: list[str] = []
    for name in segment.ref_video_uploads:
        lv_id = g.add(NODE_LOAD_VIDEO, {"file": name})
        comp_id = g.add(NODE_GET_VIDEO_COMPONENTS, {"video": [lv_id, 0]})
        ref_video_component_ids.append(comp_id)
    ref_audio_ids = [
        g.add(NODE_LOAD_AUDIO, {"audio": name}) for name in segment.ref_audio_uploads
    ]

    continue_comp_id: str | None = None
    if segment.continue_clip_upload:
        cont_lv_id = g.add(NODE_LOAD_VIDEO, {"file": segment.continue_clip_upload})
        continue_comp_id = g.add(NODE_GET_VIDEO_COMPONENTS, {"video": [cont_lv_id, 0]})

    def _add_conditioning_node(target_w: int, target_h: int) -> tuple[list[Any], list[Any]]:
        if segment.mode == "r2v":
            r2v_inputs: dict[str, Any] = {
                "clip": [clip_id, 0],
                "vae": [video_vae_id, 0],
                "prompt": segment.prompt,
                "width": target_w,
                "height": target_h,
                "length": segment.frames,
                "ref_image_size": segment.ref_image_size,
            }
            if audio_vae_id is not None:
                r2v_inputs["audio_vae"] = [audio_vae_id, 0]
            for idx, img_id in enumerate(ref_image_ids):
                r2v_inputs[f"ref_images.ref_image_{idx}"] = [img_id, 0]
            for idx, comp_id in enumerate(ref_video_component_ids):
                r2v_inputs[f"ref_videos.ref_video_{idx}"] = [comp_id, 0]
                if audio_vae_id is not None:
                    r2v_inputs[f"ref_video_audios.ref_video_audio_{idx}"] = [comp_id, 1]
            for idx, aud_id in enumerate(ref_audio_ids):
                r2v_inputs[f"ref_audios.ref_audio_{idx}"] = [aud_id, 0]
            cond_node_id = g.add(NODE_REFERENCE_TO_VIDEO, r2v_inputs)
        else:
            i2v_inputs: dict[str, Any] = {
                "clip": [clip_id, 0],
                "vae": [video_vae_id, 0],
                "prompt": segment.prompt,
                "width": target_w,
                "height": target_h,
                "length": segment.frames,
            }
            if first_frame_id is not None:
                i2v_inputs["first_frame"] = [first_frame_id, 0]
            if last_frame_id is not None:
                i2v_inputs["last_frame"] = [last_frame_id, 0]
            cond_node_id = g.add(NODE_IMAGE_TO_VIDEO, i2v_inputs)

        positive_ref: list[Any] = [cond_node_id, 0]
        latent_ref: list[Any] = [cond_node_id, 1]

        # Native 22-frame motion + audio continuation via MiniMaxH3AddGuide
        if continue_comp_id is not None:
            guide_inputs: dict[str, Any] = {
                "positive": positive_ref,
                "vae": [video_vae_id, 0],
                "latent": latent_ref,
                "image": [continue_comp_id, 0],
                "frame_idx": 0,
            }
            if audio_vae_id is not None and segment.audio_mode == "generate":
                guide_inputs["audio_vae"] = [audio_vae_id, 0]
                guide_inputs["audio"] = [continue_comp_id, 1]
            guide_id = g.add(NODE_ADD_GUIDE, guide_inputs)
            positive_ref = [guide_id, 0]

        return positive_ref, latent_ref

    # 3. Pass-1 sampling (at base resolution if refine_upscale else target resolution)
    if segment.refine_upscale:
        pass1_w, pass1_h = compute_base_resolution(
            segment.width, segment.height, segment.upscale_factor
        )
    else:
        pass1_w, pass1_h = segment.width, segment.height

    pos1_ref, lat1_ref = _add_conditioning_node(pass1_w, pass1_h)

    noise1_id = g.add(NODE_RANDOM_NOISE, {"noise_seed": segment.seed})
    sampler_id = g.add(NODE_KSAMPLER_SELECT, {"sampler_name": segment.sampler})
    scheduler_id = g.add(
        NODE_BASIC_SCHEDULER,
        {
            "model": model_ref,
            "scheduler": segment.scheduler,
            "steps": segment.steps,
            "denoise": 1.0,
        },
    )
    guider1_id = g.add(
        NODE_BASIC_GUIDER,
        {"model": model_ref, "conditioning": pos1_ref},
    )
    sampler1_id = g.add(
        NODE_SAMPLER_CUSTOM_ADVANCED,
        {
            "noise": [noise1_id, 0],
            "guider": [guider1_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [scheduler_id, 0],
            "latent_image": lat1_ref,
        },
    )

    video_latent_ref: list[Any] = [sampler1_id, 0]
    audio_latent_ref: list[Any] = [sampler1_id, 0]

    # 4. Optional Pass-2: 3D Latent Upscaler refinement to target width x height
    if segment.refine_upscale and weight_plan.latent_upscaler is not None:
        upscaler_loader_id = g.add(
            NODE_LATENT_UPSCALE_LOADER,
            {"model_name": weight_plan.latent_upscaler.filename},
        )
        upscaled_lat_id = g.add(
            NODE_LATENT_UPSCALE,
            {
                "model": [upscaler_loader_id, 0],
                "samples": [sampler1_id, 0],
                "width": segment.width,
                "height": segment.height,
            },
        )
        pos2_ref, _ = _add_conditioning_node(segment.width, segment.height)
        split_step = max(1, segment.steps // 2)
        split_sigmas_id = g.add(
            NODE_SPLIT_SIGMAS,
            {"sigmas": [scheduler_id, 0], "step": split_step},
        )
        guider2_id = g.add(
            NODE_BASIC_GUIDER,
            {"model": model_ref, "conditioning": pos2_ref},
        )
        noise2_id = g.add(NODE_RANDOM_NOISE, {"noise_seed": segment.seed + 100_000})
        sampler2_id = g.add(
            NODE_SAMPLER_CUSTOM_ADVANCED,
            {
                "noise": [noise2_id, 0],
                "guider": [guider2_id, 0],
                "sampler": [sampler_id, 0],
                "sigmas": [split_sigmas_id, 1],  # low_sigmas
                "latent_image": [upscaled_lat_id, 0],
            },
        )
        video_latent_ref = [sampler2_id, 0]
        # Audio passes through unchanged from Pass-1 (matching official H3 templates)

    # 5. Decode & export MP4
    decode_video_id = g.add(
        NODE_VAE_DECODE,
        {"samples": video_latent_ref, "vae": [video_vae_id, 0]},
    )

    create_video_inputs: dict[str, Any] = {
        "images": [decode_video_id, 0],
        "fps": float(REQUIRED_FPS),
    }
    if segment.audio_mode == "generate" and audio_vae_id is not None:
        decode_audio_id = g.add(
            NODE_VAE_DECODE_AUDIO,
            {"samples": audio_latent_ref, "vae": [audio_vae_id, 0]},
        )
        create_video_inputs["audio"] = [decode_audio_id, 0]

    create_video_id = g.add(NODE_CREATE_VIDEO, create_video_inputs)
    g.add(
        NODE_SAVE_VIDEO,
        {
            "video": [create_video_id, 0],
            "filename_prefix": f"h3/{segment.tag}",
            "format": "mp4",
            "codec": {"codec": "h264"},
        },
    )

    return g.graph
