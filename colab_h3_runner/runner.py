"""Main CLI & batch orchestration engine for colab-h3-runner."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .comfy_client import ComfyExecutionError, ComfyUIClient
from .comfy_server import ComfyServerError, ComfyUIServer, required_node_types_for_jobs
from .constants import (
    DEFAULT_COMFY_DIR,
    DEFAULT_COMFY_HOST,
    DEFAULT_COMFY_PORT,
    DEFAULT_SAMPLER,
    DEFAULT_SCHEDULER,
    DEFAULT_STEPS,
    EXIT_FATAL_ERROR,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    NODE_CREATE_VIDEO,
    NODE_IMAGE_TO_VIDEO,
    NODE_LATENT_UPSCALE,
    NODE_REFERENCE_TO_VIDEO,
    NODE_SAMPLER_CUSTOM_ADVANCED,
    NODE_SAVE_VIDEO,
    NODE_VAE_DECODE,
    NODE_VAE_DECODE_AUDIO,
    SUPPORTED_CONTEXT_WINDOWS,
    SUPPORTED_QUANTS,
    SUPPORTED_TEXT_ENCODER_QUANTS,
    SUPPORTED_TURBO_PRESETS,
    SUPPORTED_VIDEO_VAE_QUANTS,
    resolve_turbo_variant,
)
from .gpu_profile import (
    GPUProfile,
    detect_gpu_profile,
    resolve_context_windows_choice,
    resolve_quant_choice,
    resolve_video_vae_quant_choice,
)
from .image_fit import FrameFitError, fit_keyframe_image, validate_keyframe_fit
from .manifest import (
    Manifest,
    ManifestValidationError,
    VideoJob,
    load_and_validate_manifest,
    parse_indices_spec,
    resolve_workspace_path,
)
from .stitch import StitchError, extract_tail_clip, stitch_mid_peak_videos
from .weights import (
    WeightPlan,
    build_weight_plan,
    ensure_weights_on_local_disk,
    validate_comfy_dir,
    validate_model_cache_dir,
)
from .workflow_builder import SegmentSpec, build_segment_workflow, split_mid_peak_segments


def default_log(message: str) -> None:
    """Print a log message immediately with flush=True for real-time Colab cell streaming."""
    print(message, flush=True)


def format_duration(seconds: float) -> str:
    """Format elapsed/ETA seconds compactly (e.g. '12s', '1m12s', '1h02m05s')."""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m{secs:02d}s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def format_progress_bar(
    step: int,
    total: int,
    elapsed_seconds: float,
    *,
    bar_width: int = 10,
    prefix: str = "",
) -> str:
    """Render a real-time text progress bar with percentage, step ratio, elapsed, and ETA."""
    if total <= 0:
        clamped = 0
        ratio = 0.0
        eta_str = "--"
    else:
        clamped = max(0, min(step, total))
        ratio = clamped / total
        if clamped <= 0:
            eta_str = "--"
        elif clamped >= total:
            eta_str = "0s"
        elif elapsed_seconds <= 0:
            eta_str = "--"
        else:
            eta_seconds = elapsed_seconds * (total - clamped) / clamped
            eta_str = format_duration(eta_seconds)

    pct = int(round(ratio * 100))
    filled = max(0, min(bar_width, int(round(ratio * bar_width))))
    bar = "█" * filled + "░" * (bar_width - filled)
    core = f"[{bar}] {pct}% ({clamped}/{total}) | elapsed {format_duration(elapsed_seconds)} | ETA {eta_str}"
    return f"{prefix} {core}" if prefix else core


class SegmentProgressTracker:
    """Tracks per-step sampling progress and ComfyUI execution stages with elapsed/ETA output."""

    _NODE_STAGES: dict[str, tuple[str, str, str]] = {
        NODE_IMAGE_TO_VIDEO: ("conditioning", "encoding prompt & keyframes...", "prompt & keyframe encoding"),
        NODE_REFERENCE_TO_VIDEO: ("conditioning", "encoding prompt & reference media...", "prompt & reference encoding"),
        NODE_LATENT_UPSCALE: ("upscale", "3D latent upscaling...", "3D latent upscaling"),
        NODE_VAE_DECODE: ("video_vae", "decoding video via Video VAE...", "Video VAE decode"),
        NODE_VAE_DECODE_AUDIO: ("audio_vae", "decoding audio via Audio VAE...", "Audio VAE decode"),
        NODE_CREATE_VIDEO: ("mp4_save", "encoding & saving MP4...", "MP4 encode & save"),
        NODE_SAVE_VIDEO: ("mp4_save", "encoding & saving MP4...", "MP4 encode & save"),
    }

    def __init__(
        self,
        *,
        tag: str,
        part_label: str | None = None,
        refine_upscale: bool = False,
        log: Callable[[str], None] = default_log,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tag = tag
        self.part_label = part_label
        self.refine_upscale = refine_upscale
        self.log = log
        self.clock = clock

        self._created_at = self.clock()
        self._pass_index = 1
        self._sampler_node_count = 0
        self._pass_start: float | None = None
        self._last_step: int | None = None
        self._last_total: int | None = None
        self._active_stage: tuple[str, str, str, float] | None = None

    def _base_prefix(self) -> str:
        parts = [self.tag]
        if self.part_label:
            parts.append(self.part_label)
        return f"  [{' | '.join(parts)}]"

    def _sampling_prefix(self) -> str:
        parts = [self.tag]
        if self.part_label:
            parts.append(self.part_label)
        if self.refine_upscale:
            parts.append(f"Pass {self._pass_index}")
        return f"  [{' | '.join(parts)}]"

    def _close_active_stage(self) -> None:
        if self._active_stage is None:
            return
        _key, done_label, stage_prefix, started_at = self._active_stage
        elapsed = max(0.0, self.clock() - started_at)
        self.log(f"{stage_prefix} {done_label} finished ({elapsed:.1f}s)")
        self._active_stage = None

    def on_node_start(self, _node_id: str, class_type: str) -> None:
        if not class_type:
            self._close_active_stage()
            return

        if class_type == NODE_SAMPLER_CUSTOM_ADVANCED:
            self._close_active_stage()
            self._sampler_node_count += 1
            if self._sampler_node_count > 1:
                self._pass_index = self._sampler_node_count
            now = self.clock()
            self._pass_start = now
            self._last_step = None
            self._last_total = None
            prefix = self._sampling_prefix()
            self.log(f"{prefix} sampling started...")
            self._active_stage = ("sampling", "sampling", prefix, now)
            return

        stage_info = self._NODE_STAGES.get(class_type)
        if stage_info is None:
            return

        stage_key, start_msg, done_label = stage_info
        if self._active_stage is not None and self._active_stage[0] == stage_key:
            return

        self._close_active_stage()
        now = self.clock()
        prefix = self._base_prefix()
        self.log(f"{prefix} {start_msg}")
        self._active_stage = (stage_key, done_label, prefix, now)

    def on_progress(self, step: int, total: int) -> None:
        if total <= 0:
            return

        now = self.clock()
        if (
            self.refine_upscale
            and self._last_step is not None
            and (
                step < self._last_step
                or (self._last_total is not None and self._last_step >= self._last_total and step == 1)
            )
        ):
            self._close_active_stage()
            self._pass_index += 1
            self._pass_start = now
            self._last_step = None
            self._last_total = None

        if self._pass_start is None:
            self._pass_start = self._created_at

        elapsed = max(0.0, now - self._pass_start)
        self.log(
            format_progress_bar(
                step,
                total,
                elapsed,
                prefix=self._sampling_prefix(),
            )
        )
        self._last_step = step
        self._last_total = total

    def finish(self) -> None:
        self._close_active_stage()


def _commit_output_atomically(
    src_local_path: Path,
    dst_path: Path,
    *,
    tag: str,
    label: str = "output",
    log: Callable[[str], None] = default_log,
) -> None:
    size_mb = (
        src_local_path.stat().st_size / (1024 * 1024)
        if src_local_path.is_file()
        else 0.0
    )
    target_desc = "Google Drive" if "/content/drive" in dst_path.as_posix() else "workspace"
    log(f"  [{tag}] writing {label} atomically to {target_desc}: {dst_path} ({size_mb:.2f} MB)...")
    t0 = time.monotonic()
    atomic_write_file(src_local_path, dst_path)
    log(f"  [{tag}] atomic write finished ({time.monotonic() - t0:.1f}s) -> {dst_path}")


def atomic_write_file(src_local_path: Path, dst_path: Path) -> None:
    """Copy a verified local file into destination atomically via temp file + os.replace.

    Prevents truncated or half-synced files on Google Drive FUSE mounts.
    """
    if not src_local_path.is_file() or src_local_path.stat().st_size == 0:
        raise RuntimeError(f"Refusing to commit empty output file: {src_local_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_path.parent / f".{dst_path.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src_local_path, tmp_dst)
        os.replace(tmp_dst, dst_path)
    finally:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass


def append_failure_record(
    failures_jsonl: Path,
    *,
    job: VideoJob,
    error: str,
    seconds: float,
) -> None:
    """Append a single structured failure line to <manifest_dir>/_h3_video_failures.jsonl."""
    failures_jsonl.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "index": job.index,
        "tag": job.tag,
        "mode": job.mode,
        "error": error,
        "seconds": round(seconds, 3),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    with failures_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def safe_auto_unassign(
    *,
    sleep_seconds: float = 5.0,
    log: Callable[[str], None] = default_log,
) -> bool:
    """Flush OS/Drive buffers, wait `sleep_seconds`, and call google.colab.runtime.unassign().

    Returns True if Colab unassign was invoked, False on non-Colab environments.
    Never raises.
    """
    log(f"[shutdown] syncing filesystems and waiting {sleep_seconds:.0f}s before auto-unassign...")
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)
    try:
        from google.colab import runtime  # type: ignore[import-not-found]
    except ImportError:
        log("[shutdown] non-Colab environment detected; skipping runtime.unassign()")
        return False
    try:
        log("[shutdown] calling google.colab.runtime.unassign()")
        runtime.unassign()
        return True
    except Exception as exc:
        log(f"[shutdown] runtime.unassign() raised an error (ignored): {exc}")
        return False


def is_existing_valid_output(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


@dataclass
class JobRunResult:
    index: int
    tag: str
    mode: str
    status: str  # "ok", "skipped", "failed", "dry_run"
    output: str
    seconds: float = 0.0
    error: str | None = None
    parts: list[str] = field(default_factory=list)
    turbo: str = "off"
    sampler: str = DEFAULT_SAMPLER
    steps: int = DEFAULT_STEPS
    lora: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "tag": self.tag,
            "mode": self.mode,
            "status": self.status,
            "output": self.output,
            "seconds": round(self.seconds, 3),
            "turbo": self.turbo,
            "sampler": self.sampler,
            "steps": self.steps,
            "lora": self.lora,
        }
        if self.error is not None:
            d["error"] = self.error
        if self.parts:
            d["parts"] = self.parts
        return d


def _job_lora_filename(job: VideoJob) -> str | None:
    if job.turbo == "off":
        return None
    variant = resolve_turbo_variant(job.turbo, job.mode)
    return variant.model.filename if variant is not None else None


def _format_job_turbo_info(job: VideoJob) -> str:
    lora_name = _job_lora_filename(job) or "none"
    if job.turbo != "off" and job.shift_video is not None and job.shift_audio is not None:
        return (
            f"turbo={job.turbo}, lora={lora_name}, steps={job.steps}, "
            f"sampler={job.sampler}, shift={job.shift_video}/{job.shift_audio}"
        )
    return f"turbo={job.turbo}, lora={lora_name}, steps={job.steps}, sampler={job.sampler}"


def _apply_cli_turbo_and_steps(
    jobs: Sequence[VideoJob],
    *,
    cli_turbo: str | None,
    cli_steps: int | None,
) -> None:
    """Apply CLI --turbo and --steps overrides cleanly onto pending jobs.

    When --turbo switches a job's preset (e.g. off -> lightx2v_4step on a 25-step manifest,
    or turbo -> off), reset steps/sampler/lora_strength/shifts to the target preset defaults
    unless --steps was also explicitly passed on the CLI.
    """
    for job in jobs:
        if cli_turbo is not None:
            if cli_turbo == "off":
                if job.turbo != "off":
                    job.turbo = "off"
                    if cli_steps is None:
                        job.steps = DEFAULT_STEPS
                    job.sampler = DEFAULT_SAMPLER
                    job.scheduler = DEFAULT_SCHEDULER
                    job.lora_strength = None
                    job.shift_video = None
                    job.shift_audio = None
            else:
                variant = resolve_turbo_variant(cli_turbo, job.mode)
                if variant is None:
                    raise ValueError(
                        f"CLI --turbo {cli_turbo!r} is not supported for mode {job.mode!r} "
                        f"(jobs[{job.index}] {job.tag})"
                    )
                if cli_turbo != job.turbo:
                    job.turbo = cli_turbo
                    if cli_steps is None:
                        job.steps = variant.default_steps
                    job.sampler = variant.sampler
                    job.scheduler = variant.scheduler
                    job.lora_strength = variant.lora_strength
                    job.shift_video = variant.shift_video
                    job.shift_audio = variant.shift_audio
        if cli_steps is not None:
            job.steps = cli_steps


def _summarize_turbo_mode(cli_turbo: str | None, pending_jobs: Sequence[VideoJob]) -> str:
    if not pending_jobs:
        return cli_turbo if cli_turbo is not None else "off"
    distinct = sorted({j.turbo for j in pending_jobs})
    if len(distinct) == 1:
        return distinct[0]
    return "mixed"


def preflight_validate_keyframes(jobs: Sequence[VideoJob], workspace: Path) -> None:
    """Validate frame_fit policy (especially strict_16_9) for every keyframe of selected jobs."""
    errors: list[str] = []
    for job in jobs:
        for field_name, relpath in job.keyframe_relpaths():
            img_path = resolve_workspace_path(workspace, relpath)
            try:
                validate_keyframe_fit(
                    img_path,
                    job.frame_fit,
                    label=f"jobs[{job.index}]({job.tag}).{field_name} ({relpath})",
                )
            except FrameFitError as exc:
                errors.append(str(exc))
    if errors:
        raise ManifestValidationError(errors)


def _prepare_and_upload_keyframe(
    client: ComfyUIClient,
    workspace: Path,
    relpath: str,
    job: VideoJob,
    role: str,
    tmp_dir: Path,
) -> str:
    src = resolve_workspace_path(workspace, relpath)
    fitted = tmp_dir / f"{job.tag}_{role}_{job.width}x{job.height}.png"
    fit_keyframe_image(src, fitted, job.width, job.height, job.frame_fit)
    return client.upload_image(fitted)


def _execute_single_job(
    job: VideoJob,
    manifest: Manifest,
    workspace: Path,
    client: ComfyUIClient,
    weight_plan: WeightPlan,
    *,
    keep_parts: bool,
    enable_context_windows: bool,
    log: Callable[[str], None] = default_log,
) -> list[str]:
    """Execute one job (single pass or mid_peak 2-pass + stitch) and commit atomically."""
    saved_parts: list[str] = []
    with tempfile.TemporaryDirectory(prefix=f"h3_{job.tag}_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # Optional 22-frame continuation clip from previous job
        continue_upload: str | None = None
        if job.continue_from_prev:
            prev_job = manifest.jobs[job.index - 2]
            prev_video = prev_job.output_path(workspace)
            tail_clip = tmp_dir / f"{job.tag}_prev_tail22.mp4"
            extract_tail_clip(
                prev_video,
                tail_clip,
                include_audio=(job.audio_mode == "generate"),
            )
            continue_upload = client.stage_media_input(tail_clip, prefix=f"cont_{job.tag}")

        if job.mode == "mid_peak":
            assert job.peak_frame is not None
            start_up = (
                _prepare_and_upload_keyframe(
                    client, workspace, job.start_frame, job, "start", tmp_dir
                )
                if job.start_frame
                else None
            )
            peak_up = _prepare_and_upload_keyframe(
                client, workspace, job.peak_frame, job, "peak", tmp_dir
            )
            end_up = (
                _prepare_and_upload_keyframe(
                    client, workspace, job.end_frame, job, "end", tmp_dir
                )
                if job.end_frame
                else None
            )

            part1_spec, part2_spec = split_mid_peak_segments(
                job,
                start_frame_upload=start_up,
                peak_frame_upload=peak_up,
                end_frame_upload=end_up,
                continue_clip_upload=continue_upload,
            )

            part1_local = tmp_dir / f"{job.tag}_part1.mp4"
            part2_local = tmp_dir / f"{job.tag}_part2.mp4"
            stitched_local = tmp_dir / f"{job.tag}.mp4"

            log(f"  [{job.tag}] mid_peak Part 1 (pre: {part1_spec.frames}f -> peak)")
            wf1 = build_segment_workflow(
                part1_spec, weight_plan, enable_context_windows=enable_context_windows
            )
            tracker1 = SegmentProgressTracker(
                tag=job.tag,
                part_label="Part 1",
                refine_upscale=job.refine_upscale,
                log=log,
            )
            client.run_workflow(
                wf1,
                part1_local,
                on_progress=tracker1.on_progress,
                on_node_start=tracker1.on_node_start,
            )
            tracker1.finish()

            log(f"  [{job.tag}] mid_peak Part 2 (post: peak -> {part2_spec.frames}f)")
            wf2 = build_segment_workflow(
                part2_spec, weight_plan, enable_context_windows=enable_context_windows
            )
            tracker2 = SegmentProgressTracker(
                tag=job.tag,
                part_label="Part 2",
                refine_upscale=job.refine_upscale,
                log=log,
            )
            client.run_workflow(
                wf2,
                part2_local,
                on_progress=tracker2.on_progress,
                on_node_start=tracker2.on_node_start,
            )
            tracker2.finish()

            stitch_t0 = time.monotonic()
            log(f"  [{job.tag}] stitching mid_peak parts via ffmpeg (drop frame 0 + 40ms acrossfade)...")
            stitch_mid_peak_videos(
                part1_local,
                part2_local,
                stitched_local,
                audio_mode=job.audio_mode,
                fps=job.fps,
            )
            log(f"  [{job.tag}] ffmpeg stitch finished ({time.monotonic() - stitch_t0:.1f}s)")

            if keep_parts:
                parts_dir = job.parts_dir(workspace)
                p1_dst = parts_dir / f"{job.tag}_part1.mp4"
                p2_dst = parts_dir / f"{job.tag}_part2.mp4"
                _commit_output_atomically(part1_local, p1_dst, tag=job.tag, label="Part 1", log=log)
                _commit_output_atomically(part2_local, p2_dst, tag=job.tag, label="Part 2", log=log)
                saved_parts = [str(p1_dst), str(p2_dst)]

            _commit_output_atomically(
                stitched_local, job.output_path(workspace), tag=job.tag, label="output", log=log
            )
            return saved_parts

        # Single-pass modes: t2v, i2v, fl2v, r2v
        first_up: str | None = None
        last_up: str | None = None
        ref_img_ups: list[str] = []
        ref_vid_ups: list[str] = []
        ref_aud_ups: list[str] = []

        if job.mode in ("i2v", "fl2v"):
            if job.start_frame:
                first_up = _prepare_and_upload_keyframe(
                    client, workspace, job.start_frame, job, "start", tmp_dir
                )
            if job.end_frame:
                last_up = _prepare_and_upload_keyframe(
                    client, workspace, job.end_frame, job, "end", tmp_dir
                )
        elif job.mode == "r2v":
            for i, rel in enumerate(job.ref_images, 1):
                src = resolve_workspace_path(workspace, rel)
                ref_img_ups.append(client.upload_image(src))
            for i, rel in enumerate(job.ref_videos, 1):
                src = resolve_workspace_path(workspace, rel)
                ref_vid_ups.append(client.stage_media_input(src, prefix=f"r2v_vid{i}_{job.tag}"))
            for i, rel in enumerate(job.ref_audios, 1):
                src = resolve_workspace_path(workspace, rel)
                ref_aud_ups.append(client.stage_media_input(src, prefix=f"r2v_aud{i}_{job.tag}"))

        seg = SegmentSpec(
            tag=job.tag,
            mode=job.mode,
            prompt=job.prompt or "",
            width=job.width,
            height=job.height,
            frames=job.frames,
            steps=job.steps,
            cfg=job.cfg,
            seed=job.seed,
            audio_mode=job.audio_mode,
            refine_upscale=job.refine_upscale,
            upscale_factor=job.upscale_factor,
            ref_image_size=job.ref_image_size,
            first_frame_upload=first_up,
            last_frame_upload=last_up,
            ref_image_uploads=ref_img_ups,
            ref_video_uploads=ref_vid_ups,
            ref_audio_uploads=ref_aud_ups,
            continue_clip_upload=continue_upload,
            turbo=job.turbo,
            sampler=job.sampler,
            scheduler=job.scheduler,
            lora_strength=job.lora_strength,
            shift_video=job.shift_video,
            shift_audio=job.shift_audio,
        )
        wf = build_segment_workflow(
            seg, weight_plan, enable_context_windows=enable_context_windows
        )
        local_mp4 = tmp_dir / f"{job.tag}.mp4"
        tracker = SegmentProgressTracker(
            tag=job.tag,
            refine_upscale=job.refine_upscale,
            log=log,
        )
        client.run_workflow(
            wf,
            local_mp4,
            on_progress=tracker.on_progress,
            on_node_start=tracker.on_node_start,
        )
        tracker.finish()
        _commit_output_atomically(
            local_mp4, job.output_path(workspace), tag=job.tag, label="output", log=log
        )
        return saved_parts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_h3_jobs.py",
        description="Headless ComfyUI + MiniMax H3 batch video runner for Google Colab & Linux CUDA hosts.",
    )
    parser.add_argument(
        "--workspace",
        required=True,
        help=(
            "Root directory of user creative workspace: either a Google Drive mount "
            "(e.g. /content/drive/MyDrive/heroine_studio) or an ephemeral local directory "
            "(e.g. /content/job_workspace) for zero-click colab upload/download workflows."
        ),
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Manifest JSON path (relative to --workspace or absolute).",
    )
    parser.add_argument(
        "--indices",
        default=None,
        help="1-based job selection ranges, e.g. '1-5' or '1,3,7-9'. Defaults to all jobs.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip jobs whose output .mp4 already exists and is non-empty.",
    )
    parser.add_argument(
        "--snap-frames",
        action="store_true",
        help="Automatically snap frame counts upward to MiniMax H3's 17k+5 grid.",
    )
    parser.add_argument(
        "--keep-parts",
        action="store_true",
        help="Keep intermediate Part 1 / Part 2 MP4s for mid_peak jobs under <out_dir>/_parts/.",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write structured batch execution summary JSON.",
    )
    parser.add_argument(
        "--model-cache-dir",
        default=None,
        help="Optional persistent weight cache directory OUTSIDE --workspace (copied to local SSD before launch).",
    )
    parser.add_argument(
        "--no-cache-sync-back",
        action="store_true",
        help="Read from --model-cache-dir without writing newly downloaded weights back to it.",
    )
    parser.add_argument(
        "--comfy-dir",
        default=DEFAULT_COMFY_DIR,
        help=f"Local ComfyUI installation directory OUTSIDE --workspace (default: {DEFAULT_COMFY_DIR}).",
    )
    parser.add_argument(
        "--comfy-host",
        default=DEFAULT_COMFY_HOST,
        help=f"Headless ComfyUI listen host (default: {DEFAULT_COMFY_HOST}).",
    )
    parser.add_argument(
        "--comfy-port",
        type=int,
        default=DEFAULT_COMFY_PORT,
        help=f"Headless ComfyUI listen port (default: {DEFAULT_COMFY_PORT}).",
    )
    parser.add_argument(
        "--quant",
        default="auto",
        choices=SUPPORTED_QUANTS,
        help=(
            "MiniMax H3 diffusion quantization preset (default: auto -> pruned_bf16 on >=70GB; "
            "pruned_int8_convrot on <=48GB with PyTorch cu130+, else pruned_fp8_scaled)."
        ),
    )
    parser.add_argument(
        "--turbo",
        default=None,
        choices=SUPPORTED_TURBO_PRESETS,
        help=(
            "Optional MiniMax H3 distilled/Turbo LoRA preset (overrides manifest defaults/per-job turbo; "
            "default: omit to respect manifest, which defaults to 'off')."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=(
            "Optional sampling step count override for pending jobs (e.g. 4 or 8 when A/B testing Turbo LoRAs "
            "on an existing 25-step manifest without editing JSON)."
        ),
    )
    parser.add_argument(
        "--text-encoder-quant",
        default="nvfp4_awq",
        choices=SUPPORTED_TEXT_ENCODER_QUANTS,
        help="Qwen3-VL-32B text encoder quantization (default: nvfp4_awq).",
    )
    parser.add_argument(
        "--video-vae-quant",
        default="auto",
        choices=SUPPORTED_VIDEO_VAE_QUANTS,
        help="MiniMax H3 Video VAE precision (default: auto -> int8_convrot on cu130 <=48GB, fp16 otherwise).",
    )
    parser.add_argument(
        "--context-windows",
        default="auto",
        choices=SUPPORTED_CONTEXT_WINDOWS,
        help=(
            "MiniMaxH3ContextWindows override (default: auto -> enabled only on <20GB VRAM; "
            "off on >=20GB GPUs such as L4 24GB and A100 for native <=362-frame clips). "
            "Use 'on' for very low VRAM or videos longer than 15s (362 frames)."
        ),
    )
    parser.add_argument(
        "--no-sage-attention",
        action="store_true",
        help="Disable automatic --use-sage-attention even if sageattention is installed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, keyframes, index filtering, weight plan, and workflow graphs without downloading weights or starting ComfyUI.",
    )
    parser.add_argument(
        "--auto-unassign",
        action="store_true",
        help="In outermost finally block, sync buffers, wait 5s, and call google.colab.runtime.unassign().",
    )
    return parser


def _resolve_manifest_path(workspace: Path, manifest_arg: str) -> Path:
    candidate = Path(manifest_arg)
    if candidate.is_absolute():
        return candidate
    ws_candidate = resolve_workspace_path(workspace, manifest_arg)
    if ws_candidate.exists():
        return ws_candidate
    return candidate


def _write_summary(summary_path: Path, payload: dict[str, Any]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = summary_path.parent / f".{summary_path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, summary_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def run_batch(
    argv: Sequence[str] | None = None,
    *,
    server_factory: Callable[..., Any] | None = None,
    client_factory: Callable[..., Any] | None = None,
    gpu_detector: Callable[..., GPUProfile | None] = detect_gpu_profile,
    weight_stager: Callable[..., dict[str, Path]] = ensure_weights_on_local_disk,
    unassign_fn: Callable[..., bool] = safe_auto_unassign,
    log: Callable[[str], None] = default_log,
) -> int:
    """Execute the full CLI lifecycle and return strict exit code (0, 1, or 2)."""
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_FATAL_ERROR
        return EXIT_OK if code == 0 else EXIT_FATAL_ERROR

    start_wall = time.monotonic()
    server = None
    exit_code = EXIT_FATAL_ERROR

    try:
        workspace = Path(args.workspace)
        if not workspace.is_dir():
            log(f"[error] --workspace does not exist or is not a directory: {workspace}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        ws_posix = workspace.as_posix()
        is_drive_workspace = "/content/drive" in ws_posix
        ws_kind = "Google Drive mount" if is_drive_workspace else "local directory"
        log(f"[workspace] {workspace} ({ws_kind})")
        if args.auto_unassign and not is_drive_workspace and not args.dry_run:
            log(
                "[warning] --auto-unassign is set with a non-Drive local workspace; "
                "ensure outputs are downloaded before VM teardown, or omit --auto-unassign "
                "and unassign after `colab download`."
            )

        comfy_dir = Path(args.comfy_dir)
        model_cache_dir = Path(args.model_cache_dir) if args.model_cache_dir else None

        try:
            validate_comfy_dir(comfy_dir, workspace)
            validate_model_cache_dir(model_cache_dir, workspace)
        except ValueError as exc:
            log(f"[error] {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        manifest_path = _resolve_manifest_path(workspace, args.manifest)
        try:
            manifest = load_and_validate_manifest(
                manifest_path,
                workspace=workspace,
                snap_frames=args.snap_frames,
                check_files=True,
            )
        except ManifestValidationError as exc:
            log(f"[error] {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        for note in manifest.snap_notes:
            log(f"[snap-frames] {note}")

        try:
            selected_indices = parse_indices_spec(args.indices, len(manifest.jobs))
        except ValueError as exc:
            log(f"[error] {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        selected_jobs = [manifest.jobs[i - 1] for i in selected_indices]

        # Keyframe strict_16_9 / frame_fit preflight on all selected jobs
        try:
            preflight_validate_keyframes(selected_jobs, workspace)
        except ManifestValidationError as exc:
            log(f"[error] {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        if args.steps is not None and args.steps < 1:
            log(f"[error] --steps must be a positive integer, got {args.steps}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        # Partition skipped vs pending BEFORE planning weights (Engineering Rule #1)
        results: list[JobRunResult] = []
        pending_jobs: list[VideoJob] = []
        for job in selected_jobs:
            out_path = job.output_path(workspace)
            if args.skip_existing and is_existing_valid_output(out_path):
                log(f"[skip] #{job.index} {job.tag} -> already exists ({out_path})")
                results.append(
                    JobRunResult(
                        index=job.index,
                        tag=job.tag,
                        mode=job.mode,
                        status="skipped",
                        output=job.output_relpath(),
                        turbo=job.turbo,
                        sampler=job.sampler,
                        steps=job.steps,
                        lora=_job_lora_filename(job),
                    )
                )
            else:
                pending_jobs.append(job)

        try:
            _apply_cli_turbo_and_steps(
                pending_jobs,
                cli_turbo=args.turbo,
                cli_steps=args.steps,
            )
        except ValueError as exc:
            log(f"[error] {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        gpu_profile = gpu_detector(force_no_sage=args.no_sage_attention)
        resolved_quant = resolve_quant_choice(args.quant, gpu_profile)
        resolved_video_vae = resolve_video_vae_quant_choice(args.video_vae_quant, gpu_profile)
        enable_ctx = resolve_context_windows_choice(args.context_windows, gpu_profile)
        turbo_summary = _summarize_turbo_mode(args.turbo, pending_jobs)
        weight_plan = build_weight_plan(
            pending_jobs,
            quant=resolved_quant,
            text_encoder_quant=args.text_encoder_quant,
            video_vae_quant=resolved_video_vae,
        )

        if resolved_quant.startswith("pruned_"):
            warned_caveats: set[str] = set()
            for job in pending_jobs:
                if job.turbo == "off":
                    continue
                variant = resolve_turbo_variant(job.turbo, job.mode)
                if variant is not None and not variant.pruned_safe and variant.caveat:
                    if variant.caveat not in warned_caveats:
                        warned_caveats.add(variant.caveat)
                        log(f"[warning] {variant.caveat}")

        if gpu_profile is not None:
            log(
                f"[gpu] {gpu_profile.name} ({gpu_profile.vram_gb} GB VRAM, sm={gpu_profile.compute_capability}, "
                f"torch_cuda={gpu_profile.torch_cuda_version}, sage={gpu_profile.sage_attention_available}) "
                f"-> quant={resolved_quant}, video_vae={resolved_video_vae}, "
                f"context_windows={enable_ctx}, comfy_args={list(gpu_profile.comfy_extra_args)}"
            )
        else:
            log(
                f"[gpu] no NVIDIA GPU detected -> quant={resolved_quant}, "
                f"video_vae={resolved_video_vae}, context_windows={enable_ctx}"
            )

        log(
            f"[plan] selected={len(selected_jobs)}, skipped={len(results)}, pending={len(pending_jobs)}, "
            f"turbo={turbo_summary}, weights={len(weight_plan.files)} file(s) (~{weight_plan.total_approx_gb} GB)"
        )
        for spec in weight_plan.files:
            repo_note = f" [{spec.repo_id}]" if spec.repo_id != "Comfy-Org/MiniMax-H3" else ""
            log(f"  - [{spec.role}]{repo_note} {spec.local_relpath} (~{spec.approx_gb} GB)")

        # Dry-run: also verify workflow graph construction for every pending job and exit 0
        if args.dry_run:
            for job in pending_jobs:
                log(
                    f"[dry-run] #{job.index} {job.tag} (mode={job.mode}, {job.width}x{job.height}, "
                    f"{_format_job_turbo_info(job)}, audio={job.audio_mode}, upscale={job.refine_upscale})"
                )
                if job.mode == "mid_peak":
                    p1, p2 = split_mid_peak_segments(
                        job,
                        start_frame_upload="dry_start.png" if job.start_frame else None,
                        peak_frame_upload="dry_peak.png",
                        end_frame_upload="dry_end.png" if job.end_frame else None,
                        continue_clip_upload="dry_prev.mp4" if job.continue_from_prev else None,
                    )
                    build_segment_workflow(p1, weight_plan, enable_context_windows=enable_ctx)
                    build_segment_workflow(p2, weight_plan, enable_context_windows=enable_ctx)
                else:
                    seg = SegmentSpec(
                        tag=job.tag,
                        mode=job.mode,
                        prompt=job.prompt or "",
                        width=job.width,
                        height=job.height,
                        frames=job.frames,
                        steps=job.steps,
                        cfg=job.cfg,
                        seed=job.seed,
                        audio_mode=job.audio_mode,
                        refine_upscale=job.refine_upscale,
                        upscale_factor=job.upscale_factor,
                        ref_image_size=job.ref_image_size,
                        first_frame_upload="dry_start.png" if job.start_frame else None,
                        last_frame_upload="dry_end.png" if job.end_frame else None,
                        ref_image_uploads=[f"dry_ref_{i}.png" for i in range(len(job.ref_images))],
                        ref_video_uploads=[f"dry_vid_{i}.mp4" for i in range(len(job.ref_videos))],
                        ref_audio_uploads=[f"dry_aud_{i}.wav" for i in range(len(job.ref_audios))],
                        continue_clip_upload="dry_prev.mp4" if job.continue_from_prev else None,
                        turbo=job.turbo,
                        sampler=job.sampler,
                        scheduler=job.scheduler,
                        lora_strength=job.lora_strength,
                        shift_video=job.shift_video,
                        shift_audio=job.shift_audio,
                    )
                    build_segment_workflow(seg, weight_plan, enable_context_windows=enable_ctx)
                results.append(
                    JobRunResult(
                        index=job.index,
                        tag=job.tag,
                        mode=job.mode,
                        status="dry_run",
                        output=job.output_relpath(),
                        turbo=job.turbo,
                        sampler=job.sampler,
                        steps=job.steps,
                        lora=_job_lora_filename(job),
                    )
                )

            results.sort(key=lambda r: r.index)
            if args.summary_json:
                _write_summary(
                    Path(args.summary_json),
                    _build_summary_payload(
                        manifest=manifest,
                        manifest_path=manifest_path,
                        dry_run=True,
                        enable_context_windows=enable_ctx,
                        turbo=turbo_summary,
                        gpu_profile=gpu_profile,
                        weight_plan=weight_plan,
                        results=results,
                        elapsed_seconds=time.monotonic() - start_wall,
                    ),
                )
            log("[dry-run] all preflight checks and workflow builds passed.")
            exit_code = EXIT_OK
            return exit_code

        # Nothing pending -> skip weight download & ComfyUI startup completely!
        if not pending_jobs:
            log("[done] all selected jobs already exist; nothing to run.")
            if args.summary_json:
                _write_summary(
                    Path(args.summary_json),
                    _build_summary_payload(
                        manifest=manifest,
                        manifest_path=manifest_path,
                        dry_run=False,
                        enable_context_windows=enable_ctx,
                        turbo=turbo_summary,
                        gpu_profile=gpu_profile,
                        weight_plan=weight_plan,
                        results=results,
                        elapsed_seconds=time.monotonic() - start_wall,
                    ),
                )
            exit_code = EXIT_OK
            return exit_code

        # Stage required weights onto fast local disk before launching ComfyUI
        try:
            weight_stager(
                weight_plan,
                comfy_dir / "models",
                model_cache_dir=model_cache_dir,
                sync_back_to_cache=not args.no_cache_sync_back,
                log=log,
            )
        except Exception as exc:
            log(f"[error] failed to prepare weights: {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        # Launch headless ComfyUI and verify MiniMax H3 nodes
        try:
            if server_factory is not None:
                server = server_factory(
                    comfy_dir=comfy_dir,
                    host=args.comfy_host,
                    port=args.comfy_port,
                    gpu_profile=gpu_profile,
                )
            else:
                server = ComfyUIServer(
                    comfy_dir=comfy_dir,
                    host=args.comfy_host,
                    port=args.comfy_port,
                    gpu_profile=gpu_profile,
                    log_path=Path(tempfile.gettempdir()) / "comfyui_h3_runner.log",
                )
            server.start(log=log)
            server.verify_required_nodes(required_node_types_for_jobs(pending_jobs))
        except ComfyServerError as exc:
            log(f"[error] ComfyUI startup/verification failed: {exc}")
            exit_code = EXIT_FATAL_ERROR
            return exit_code

        if client_factory is not None:
            client = client_factory(
                host=args.comfy_host,
                port=args.comfy_port,
                comfy_input_dir=comfy_dir / "input",
            )
        else:
            client = ComfyUIClient(
                host=args.comfy_host,
                port=args.comfy_port,
                comfy_input_dir=comfy_dir / "input",
            )

        failures_jsonl = manifest_path.parent / "_h3_video_failures.jsonl"
        failed_count = 0

        for job in pending_jobs:
            job_t0 = time.monotonic()
            log(
                f"[run] #{job.index} {job.tag} (mode={job.mode}, {job.width}x{job.height}, "
                f"{_format_job_turbo_info(job)}, audio={job.audio_mode}, upscale={job.refine_upscale})"
            )
            try:
                parts = _execute_single_job(
                    job,
                    manifest,
                    workspace,
                    client,
                    weight_plan,
                    keep_parts=args.keep_parts,
                    enable_context_windows=enable_ctx,
                    log=log,
                )
                elapsed = time.monotonic() - job_t0
                log(f"[ok] #{job.index} {job.tag} -> {job.output_relpath()} ({elapsed:.1f}s)")
                results.append(
                    JobRunResult(
                        index=job.index,
                        tag=job.tag,
                        mode=job.mode,
                        status="ok",
                        output=job.output_relpath(),
                        seconds=elapsed,
                        parts=parts,
                        turbo=job.turbo,
                        sampler=job.sampler,
                        steps=job.steps,
                        lora=_job_lora_filename(job),
                    )
                )
            except (ComfyExecutionError, StitchError, FrameFitError, Exception) as exc:
                elapsed = time.monotonic() - job_t0
                err_msg = str(exc)
                failed_count += 1
                log(f"[fail] #{job.index} {job.tag}: {err_msg} ({elapsed:.1f}s)")
                append_failure_record(failures_jsonl, job=job, error=err_msg, seconds=elapsed)
                results.append(
                    JobRunResult(
                        index=job.index,
                        tag=job.tag,
                        mode=job.mode,
                        status="failed",
                        output=job.output_relpath(),
                        seconds=elapsed,
                        error=err_msg,
                        turbo=job.turbo,
                        sampler=job.sampler,
                        steps=job.steps,
                        lora=_job_lora_filename(job),
                    )
                )

        results.sort(key=lambda r: r.index)
        if args.summary_json:
            _write_summary(
                Path(args.summary_json),
                _build_summary_payload(
                    manifest=manifest,
                    manifest_path=manifest_path,
                    dry_run=False,
                    enable_context_windows=enable_ctx,
                    turbo=turbo_summary,
                    gpu_profile=gpu_profile,
                    weight_plan=weight_plan,
                    results=results,
                    elapsed_seconds=time.monotonic() - start_wall,
                ),
            )

        exit_code = EXIT_PARTIAL_FAILURE if failed_count > 0 else EXIT_OK
        return exit_code
    finally:
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass
        if args.auto_unassign:
            unassign_fn(sleep_seconds=5.0, log=log)


def _build_summary_payload(
    *,
    manifest: Manifest,
    manifest_path: Path,
    dry_run: bool,
    enable_context_windows: bool,
    turbo: str,
    gpu_profile: GPUProfile | None,
    weight_plan: WeightPlan,
    results: list[JobRunResult],
    elapsed_seconds: float,
) -> dict[str, Any]:
    counts = {
        "total_selected": len(results),
        "succeeded": sum(1 for r in results if r.status == "ok"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "failed": sum(1 for r in results if r.status == "failed"),
        "dry_run": sum(1 for r in results if r.status == "dry_run"),
    }
    return {
        "schema": manifest.schema,
        "stage": manifest.stage,
        "manifest": str(manifest_path),
        "dry_run": dry_run,
        "context_windows": enable_context_windows,
        "turbo": turbo,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "gpu": (
            {
                "name": gpu_profile.name,
                "vram_mb": gpu_profile.vram_mb,
                "compute_capability": gpu_profile.compute_capability,
                "torch_cuda_version": gpu_profile.torch_cuda_version,
                "sage_attention": gpu_profile.sage_attention_available,
                "comfy_extra_args": list(gpu_profile.comfy_extra_args),
            }
            if gpu_profile
            else None
        ),
        "weight_plan": weight_plan.to_summary_dict(),
        "counts": counts,
        "jobs": [r.to_dict() for r in results],
    }


def cli_main() -> None:
    sys.exit(run_batch())


if __name__ == "__main__":
    cli_main()
