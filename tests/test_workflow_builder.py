"""Offline tests for ComfyUI >= 0.30.0 MiniMax H3 workflow JSON graph construction."""

from __future__ import annotations

from colab_h3_runner.constants import (
    NODE_ADD_GUIDE,
    NODE_CLIP_LOADER,
    NODE_CONTEXT_WINDOWS,
    NODE_CREATE_VIDEO,
    NODE_GET_VIDEO_COMPONENTS,
    NODE_IMAGE_TO_VIDEO,
    NODE_LATENT_UPSCALE,
    NODE_LATENT_UPSCALE_LOADER,
    NODE_LOAD_AUDIO,
    NODE_LOAD_IMAGE,
    NODE_LOAD_VIDEO,
    NODE_REFERENCE_TO_VIDEO,
    NODE_SAMPLER_CUSTOM_ADVANCED,
    NODE_SAVE_VIDEO,
    NODE_SPLIT_SIGMAS,
    NODE_UNET_LOADER,
    NODE_VAE_DECODE,
    NODE_VAE_DECODE_AUDIO,
)
from colab_h3_runner.manifest import VideoJob
from colab_h3_runner.weights import build_weight_plan
from colab_h3_runner.workflow_builder import (
    SegmentSpec,
    build_segment_workflow,
    compute_base_resolution,
    split_mid_peak_segments,
)


def _nodes_by_type(graph: dict, class_type: str) -> list[tuple[str, dict]]:
    return [(nid, node) for nid, node in graph.items() if node["class_type"] == class_type]


def _make_plan(mode: str = "fl2v", *, refine_upscale: bool = False, audio_mode: str = "generate"):
    job = VideoJob(
        index=1,
        tag="sample",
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
        seed=42,
        prompt="test",
    )
    return build_weight_plan([job], quant="pruned_bf16")


def test_t2v_and_end_frame_only_fl2v_workflows() -> None:
    plan = _make_plan("fl2v")

    # Pure t2v
    t2v = SegmentSpec(
        tag="v01_t2v",
        mode="t2v",
        prompt="Shrine under moonlight",
        width=1280,
        height=720,
        frames=124,
        steps=25,
        cfg=1.0,
        seed=1001,
        audio_mode="generate",
    )
    g_t2v = build_segment_workflow(t2v, plan)
    i2v_nodes = _nodes_by_type(g_t2v, NODE_IMAGE_TO_VIDEO)
    assert len(i2v_nodes) == 1
    assert "first_frame" not in i2v_nodes[0][1]["inputs"]
    assert "last_frame" not in i2v_nodes[0][1]["inputs"]
    assert _nodes_by_type(g_t2v, NODE_CLIP_LOADER)[0][1]["inputs"]["type"] == "minimax"
    assert len(_nodes_by_type(g_t2v, NODE_VAE_DECODE_AUDIO)) == 1
    assert "audio" in _nodes_by_type(g_t2v, NODE_CREATE_VIDEO)[0][1]["inputs"]
    assert _nodes_by_type(g_t2v, NODE_SAVE_VIDEO)[0][1]["inputs"]["format"] == "mp4"

    # End-frame only fl2v (start_frame=None, end_frame!=None)
    end_only = SegmentSpec(
        tag="v02_end",
        mode="fl2v",
        prompt="Accelerating toward peak pose",
        width=1280,
        height=720,
        frames=73,
        steps=25,
        cfg=1.0,
        seed=1002,
        audio_mode="mute",
        first_frame_upload=None,
        last_frame_upload="peak.png",
    )
    g_end = build_segment_workflow(end_only, plan)
    cond_in = _nodes_by_type(g_end, NODE_IMAGE_TO_VIDEO)[0][1]["inputs"]
    assert "first_frame" not in cond_in
    assert "last_frame" in cond_in
    assert len(_nodes_by_type(g_end, NODE_LOAD_IMAGE)) == 1
    # audio_mode="mute" skips audio decode and omits audio on CreateVideo
    assert len(_nodes_by_type(g_end, NODE_VAE_DECODE_AUDIO)) == 0
    assert "audio" not in _nodes_by_type(g_end, NODE_CREATE_VIDEO)[0][1]["inputs"]


def test_mid_peak_split_segments() -> None:
    job = VideoJob(
        index=1,
        tag="v01_peak",
        mode="mid_peak",
        width=1280,
        height=720,
        fps=24,
        frames=124,
        steps=25,
        cfg=1.0,
        audio_mode="generate",
        frame_fit="strict_16_9",
        refine_upscale=False,
        out_dir="videos",
        seed=1001,
        prompt="fallback prompt",
        start_frame=None,
        peak_frame="frames/peak.png",
        end_frame="frames/end.png",
        pre_prompt="build up to peak",
        post_prompt="afterglow from peak",
        pre_frames=73,
        post_frames=90,
    )
    p1, p2 = split_mid_peak_segments(
        job,
        start_frame_upload=None,
        peak_frame_upload="peak_up.png",
        end_frame_upload="end_up.png",
    )
    assert p1.first_frame_upload is None
    assert p1.last_frame_upload == "peak_up.png"
    assert p1.prompt == "build up to peak"
    assert p1.frames == 73
    assert p1.seed == 1001

    assert p2.first_frame_upload == "peak_up.png"
    assert p2.last_frame_upload == "end_up.png"
    assert p2.prompt == "afterglow from peak"
    assert p2.frames == 90
    assert p2.seed == 1002


def test_r2v_workflow_autogrow_keys_and_ref2va_unet() -> None:
    plan = _make_plan("r2v")
    seg = SegmentSpec(
        tag="v05_r2v",
        mode="r2v",
        prompt="<Picture 1> and <Picture 2> follow <Video 1> with <Audio 2>",
        width=1280,
        height=720,
        frames=124,
        steps=25,
        cfg=1.0,
        seed=555,
        audio_mode="generate",
        ref_image_uploads=["img1.png", "img2.png"],
        ref_video_uploads=["vid1.mp4"],
        ref_audio_uploads=["aud1.wav"],
    )
    g = build_segment_workflow(seg, plan)
    unet = _nodes_by_type(g, NODE_UNET_LOADER)[0][1]["inputs"]["unet_name"]
    assert "ref2va" in unet

    r2v_nodes = _nodes_by_type(g, NODE_REFERENCE_TO_VIDEO)
    assert len(r2v_nodes) == 1
    r2v_in = r2v_nodes[0][1]["inputs"]
    assert "ref_images.ref_image_0" in r2v_in
    assert "ref_images.ref_image_1" in r2v_in
    assert "ref_videos.ref_video_0" in r2v_in
    assert "ref_video_audios.ref_video_audio_0" in r2v_in
    assert "ref_audios.ref_audio_0" in r2v_in
    assert len(_nodes_by_type(g, NODE_LOAD_VIDEO)) == 1
    assert len(_nodes_by_type(g, NODE_GET_VIDEO_COMPONENTS)) == 1
    assert len(_nodes_by_type(g, NODE_LOAD_AUDIO)) == 1


def test_continue_from_prev_and_refine_upscale_and_context_windows() -> None:
    assert compute_base_resolution(1280, 720, 1.5) == (864, 480)
    plan = _make_plan("fl2v", refine_upscale=True)
    seg = SegmentSpec(
        tag="v06_cont_up",
        mode="fl2v",
        prompt="Continuous sweep with crisp upscale",
        width=1280,
        height=720,
        frames=124,
        steps=24,
        cfg=1.0,
        seed=777,
        audio_mode="generate",
        refine_upscale=True,
        last_frame_upload="end.png",
        continue_clip_upload="prev_tail22.mp4",
    )
    g = build_segment_workflow(seg, plan, enable_context_windows=True)

    # Context windows enabled with sequential continuation (no FreeNoise repetition)
    ctx_nodes = _nodes_by_type(g, NODE_CONTEXT_WINDOWS)
    assert len(ctx_nodes) == 1
    ctx_in = ctx_nodes[0][1]["inputs"]
    assert ctx_in["freenoise"] is False
    assert ctx_in["split_conds_to_windows"] is False
    assert ctx_in["sequential_steps"] == 16
    assert ctx_in["carry_frames"] == 22

    # Native MiniMaxH3AddGuide wired for BOTH Pass-1 and Pass-2 conditioning
    guides = _nodes_by_type(g, NODE_ADD_GUIDE)
    assert len(guides) == 2
    for _, node in guides:
        assert node["inputs"]["frame_idx"] == 0
        assert "image" in node["inputs"]
        assert "audio" in node["inputs"]

    # Two-pass sampling with 3D Latent Upscaler + SplitSigmas
    assert len(_nodes_by_type(g, NODE_LATENT_UPSCALE_LOADER)) == 1
    upscalers = _nodes_by_type(g, NODE_LATENT_UPSCALE)
    assert len(upscalers) == 1
    assert upscalers[0][1]["inputs"]["width"] == 1280
    assert upscalers[0][1]["inputs"]["height"] == 720

    splits = _nodes_by_type(g, NODE_SPLIT_SIGMAS)
    assert len(splits) == 1
    assert splits[0][1]["inputs"]["step"] == 12

    samplers = _nodes_by_type(g, NODE_SAMPLER_CUSTOM_ADVANCED)
    assert len(samplers) == 2
    # Pass-1 sampled at 864x480, Pass-2 conditioned at 1280x720
    cond_nodes = _nodes_by_type(g, NODE_IMAGE_TO_VIDEO)
    assert [(n["inputs"]["width"], n["inputs"]["height"]) for _, n in cond_nodes] == [
        (864, 480),
        (1280, 720),
    ]
    # Video decodes from sampler2, audio decodes from sampler1
    assert _nodes_by_type(g, NODE_VAE_DECODE)[0][1]["inputs"]["samples"] == [samplers[1][0], 0]
    assert _nodes_by_type(g, NODE_VAE_DECODE_AUDIO)[0][1]["inputs"]["samples"] == [samplers[0][0], 0]


def test_15s_i2v_context_windows_uses_sequential_carry_and_disables_freenoise() -> None:
    plan = _make_plan("i2v")
    seg = SegmentSpec(
        tag="v15s_i2v",
        mode="i2v",
        prompt="Dancer slowly turns beneath lanterns for 15 seconds",
        width=1024,
        height=576,
        frames=362,
        steps=25,
        cfg=1.0,
        seed=2026,
        audio_mode="generate",
        first_frame_upload="start.png",
    )
    g = build_segment_workflow(seg, plan, enable_context_windows=True)
    ctx_nodes = _nodes_by_type(g, NODE_CONTEXT_WINDOWS)
    assert len(ctx_nodes) == 1
    ctx_in = ctx_nodes[0][1]["inputs"]
    assert ctx_in["context_length"] == 124
    assert ctx_in["context_overlap"] == 39
    assert ctx_in["fuse_method"] == "pyramid"
    assert ctx_in["freenoise"] is False
    assert ctx_in["split_conds_to_windows"] is False
    assert ctx_in["sequential_steps"] == 16
    assert ctx_in["carry_frames"] == 22


def test_context_windows_clamps_short_frame_count_to_valid_schema_grid() -> None:
    plan = _make_plan("i2v")
    seg = SegmentSpec(
        tag="v_short",
        mode="i2v",
        prompt="Brief shimmer",
        width=1024,
        height=576,
        frames=5,
        steps=1,
        cfg=1.0,
        seed=7,
        audio_mode="mute",
        first_frame_upload="start.png",
    )
    g = build_segment_workflow(seg, plan, enable_context_windows=True)
    ctx_in = _nodes_by_type(g, NODE_CONTEXT_WINDOWS)[0][1]["inputs"]
    assert ctx_in["context_length"] == 22
    assert ctx_in["context_overlap"] == 5
    assert ctx_in["carry_frames"] == 5
    assert ctx_in["sequential_steps"] == 1
