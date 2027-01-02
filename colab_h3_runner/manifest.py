"""Manifest schema validation, index filtering, and 17k+5 frame grid helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .constants import (
    CANVAS_MULTIPLE,
    DEFAULT_SAMPLER,
    DEFAULT_SCHEDULER,
    DEFAULT_STEPS,
    FRAME_GRID_OFFSET,
    FRAME_GRID_STEP,
    MANIFEST_SCHEMA,
    MAX_PIXELS,
    MAX_SIDE,
    MIN_FRAMES,
    REQUIRED_FPS,
    SUPPORTED_AUDIO_MODES,
    SUPPORTED_FRAME_FITS,
    SUPPORTED_MODES,
    SUPPORTED_TURBO_PRESETS,
    resolve_turbo_variant,
)

TAG_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class ManifestValidationError(ValueError):
    """Raised when a manifest violates the heroine_studio_h3_video_v1 contract."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        bullet = "\n  - ".join(self.errors)
        super().__init__(f"Manifest validation failed ({len(self.errors)} error(s)):\n  - {bullet}")


def is_valid_frame_count(n: int) -> bool:
    """Return True if n satisfies MiniMax H3's 17k + 5 frame grid (n >= 5)."""
    return isinstance(n, int) and not isinstance(n, bool) and n >= MIN_FRAMES and (n - FRAME_GRID_OFFSET) % FRAME_GRID_STEP == 0


def snap_frame_count(n: int) -> int:
    """Snap n upward to the smallest valid 17k + 5 frame count (matching ComfyUI)."""
    if n <= MIN_FRAMES:
        return MIN_FRAMES
    rem = (n - FRAME_GRID_OFFSET) % FRAME_GRID_STEP
    if rem == 0:
        return n
    return n + (FRAME_GRID_STEP - rem)


def parse_indices_spec(spec: str | None, total_jobs: int) -> list[int]:
    """Parse 1-based index ranges like '1-5,7,10-12' into sorted unique 1-based indices."""
    if spec is None or not spec.strip():
        return list(range(1, total_jobs + 1))

    selected: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid index range token: {part!r}")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end < start or end > total_jobs:
                raise ValueError(
                    f"Index range {part!r} out of bounds for manifest with {total_jobs} job(s)"
                )
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid index token: {part!r}")
            idx = int(part)
            if idx < 1 or idx > total_jobs:
                raise ValueError(
                    f"Index {idx} out of bounds for manifest with {total_jobs} job(s)"
                )
            selected.add(idx)

    if not selected:
        raise ValueError(f"Empty --indices specification: {spec!r}")
    return sorted(selected)


def _validate_posix_relpath(value: Any, field_name: str, ctx: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{ctx}.{field_name}: must be a non-empty POSIX relative path string")
        return None
    if "\\" in value:
        errors.append(f"{ctx}.{field_name}: must use POSIX forward slashes, got {value!r}")
        return None
    posix = PurePosixPath(value)
    if posix.is_absolute() or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        errors.append(f"{ctx}.{field_name}: must be relative to --workspace, got {value!r}")
        return None
    if ".." in posix.parts:
        errors.append(f"{ctx}.{field_name}: must not escape --workspace via '..', got {value!r}")
        return None
    return value


def _validate_prompt(value: Any, field_name: str, ctx: str, errors: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{ctx}.{field_name}: must be a non-empty string")
        return ""
    if "\n" in value or "\r" in value:
        errors.append(
            f"{ctx}.{field_name}: internal newlines are forbidden in MiniMax H3 prompts"
        )
    return value


def _validate_frame_field(
    value: Any,
    field_name: str,
    ctx: str,
    snap_frames: bool,
    errors: list[str],
    snap_notes: list[str],
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        errors.append(f"{ctx}.{field_name}: must be an integer, got {value!r}")
        return 0
    if is_valid_frame_count(value):
        return value
    snapped = snap_frame_count(value)
    if snap_frames:
        snap_notes.append(f"{ctx}.{field_name}: snapped {value} -> {snapped} (17k+5 grid)")
        return snapped
    errors.append(
        f"{ctx}.{field_name}: {value} does not satisfy 17k+5 grid (valid: 5, 22, 39, 56, 73, 90, 107, 124, ...; pass --snap-frames to auto-align to {snapped})"
    )
    return value


@dataclass
class VideoJob:
    """Validated, normalized single video job from a manifest."""

    index: int  # 1-based position in manifest
    tag: str
    mode: str
    width: int
    height: int
    fps: int
    frames: int
    steps: int
    cfg: float
    audio_mode: str
    frame_fit: str
    refine_upscale: bool
    out_dir: str
    seed: int
    prompt: str | None = None
    start_frame: str | None = None
    end_frame: str | None = None
    peak_frame: str | None = None
    pre_prompt: str | None = None
    post_prompt: str | None = None
    pre_frames: int | None = None
    post_frames: int | None = None
    ref_images: list[str] = field(default_factory=list)
    ref_videos: list[str] = field(default_factory=list)
    ref_audios: list[str] = field(default_factory=list)
    continue_from_prev: bool = False
    ref_image_size: str = "match"
    upscale_factor: float = 1.5
    turbo: str = "off"
    sampler: str = DEFAULT_SAMPLER
    scheduler: str = DEFAULT_SCHEDULER
    lora_strength: float | None = None
    shift_video: float | None = None
    shift_audio: float | None = None

    def output_relpath(self) -> str:
        return str(PurePosixPath(self.out_dir) / f"{self.tag}.mp4")

    def output_path(self, workspace: Path) -> Path:
        return workspace / Path(*PurePosixPath(self.out_dir).parts) / f"{self.tag}.mp4"

    def parts_dir(self, workspace: Path) -> Path:
        return workspace / Path(*PurePosixPath(self.out_dir).parts) / "_parts"

    def keyframe_relpaths(self) -> list[tuple[str, str]]:
        """Return (field_name, relpath) pairs for all keyframe images subject to frame_fit."""
        pairs: list[tuple[str, str]] = []
        if self.start_frame:
            pairs.append(("start_frame", self.start_frame))
        if self.peak_frame:
            pairs.append(("peak_frame", self.peak_frame))
        if self.end_frame:
            pairs.append(("end_frame", self.end_frame))
        return pairs

    def all_input_relpaths(self) -> list[tuple[str, str]]:
        pairs = list(self.keyframe_relpaths())
        for i, p in enumerate(self.ref_images, 1):
            pairs.append((f"ref_images[{i}]", p))
        for i, p in enumerate(self.ref_videos, 1):
            pairs.append((f"ref_videos[{i}]", p))
        for i, p in enumerate(self.ref_audios, 1):
            pairs.append((f"ref_audios[{i}]", p))
        return pairs

    def resolved_pre_prompt(self) -> str:
        return self.pre_prompt if self.pre_prompt is not None else (self.prompt or "")

    def resolved_post_prompt(self) -> str:
        return self.post_prompt if self.post_prompt is not None else (self.prompt or "")

    def resolved_pre_frames(self) -> int:
        return self.pre_frames if self.pre_frames is not None else self.frames

    def resolved_post_frames(self) -> int:
        return self.post_frames if self.post_frames is not None else self.frames


@dataclass
class Manifest:
    """Validated heroine_studio_h3_video_v1 manifest."""

    schema: str
    stage: str
    defaults: dict[str, Any]
    jobs: list[VideoJob]
    snap_notes: list[str] = field(default_factory=list)


def resolve_workspace_path(workspace: Path, relpath: str) -> Path:
    """Resolve a validated POSIX relative path beneath workspace."""
    return workspace.joinpath(*PurePosixPath(relpath).parts)


def load_and_validate_manifest(
    manifest_path: Path,
    workspace: Path | None = None,
    *,
    snap_frames: bool = False,
    check_files: bool = True,
) -> Manifest:
    """Load, validate, and normalize a manifest JSON file."""
    if not manifest_path.exists():
        raise ManifestValidationError([f"Manifest file not found: {manifest_path}"])
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestValidationError([f"Invalid JSON in {manifest_path}: {exc}"]) from exc

    return validate_manifest_data(
        raw,
        workspace=workspace,
        snap_frames=snap_frames,
        check_files=check_files,
    )


def validate_manifest_data(
    raw: Any,
    workspace: Path | None = None,
    *,
    snap_frames: bool = False,
    check_files: bool = True,
) -> Manifest:
    """Validate an already-parsed manifest dictionary."""
    errors: list[str] = []
    snap_notes: list[str] = []

    if not isinstance(raw, dict):
        raise ManifestValidationError(["Manifest root must be a JSON object"])

    schema = raw.get("schema")
    if schema != MANIFEST_SCHEMA:
        errors.append(f"schema: expected {MANIFEST_SCHEMA!r}, got {schema!r}")

    stage = raw.get("stage", "")
    if not isinstance(stage, str) or not stage.strip():
        errors.append("stage: must be a non-empty string")

    defaults = raw.get("defaults")
    if defaults is None:
        defaults = {}
    elif not isinstance(defaults, dict):
        errors.append("defaults: must be a JSON object")
        defaults = {}

    if "negative_prompt" in defaults and defaults["negative_prompt"] not in (None, ""):
        errors.append("defaults.negative_prompt: MiniMax H3 does not support negative_prompt")

    defaults_turbo = defaults.get("turbo", "off")
    if defaults_turbo is None:
        defaults_turbo = "off"
    if not isinstance(defaults_turbo, str) or defaults_turbo not in SUPPORTED_TURBO_PRESETS:
        errors.append(
            f"defaults.turbo: must be one of {SUPPORTED_TURBO_PRESETS}, got {defaults_turbo!r}"
        )
        defaults_turbo = "off"

    raw_jobs = raw.get("jobs")
    if not isinstance(raw_jobs, list) or len(raw_jobs) == 0:
        errors.append("jobs: must be a non-empty JSON array")
        raise ManifestValidationError(errors)

    seen_tags: dict[str, int] = {}
    parsed_jobs: list[VideoJob] = []

    for idx, entry in enumerate(raw_jobs, start=1):
        ctx = f"jobs[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{ctx}: must be a JSON object")
            continue

        merged = {**defaults, **entry}

        # Reject negative_prompt anywhere
        if "negative_prompt" in entry and entry["negative_prompt"] not in (None, ""):
            errors.append(f"{ctx}.negative_prompt: MiniMax H3 does not support negative_prompt")

        # tag
        tag = entry.get("tag")
        if not isinstance(tag, str) or not TAG_PATTERN.match(tag):
            errors.append(f"{ctx}.tag: must match ^[A-Za-z0-9_-]+$, got {tag!r}")
            tag_safe = f"invalid_{idx}"
        else:
            tag_safe = tag
            if tag in seen_tags:
                errors.append(
                    f"{ctx}.tag: duplicate tag {tag!r} (already used by jobs[{seen_tags[tag]}])"
                )
            else:
                seen_tags[tag] = idx
            ctx = f"jobs[{idx}]({tag})"

        # mode
        mode = merged.get("mode", "fl2v")
        if mode not in SUPPORTED_MODES:
            errors.append(f"{ctx}.mode: must be one of {SUPPORTED_MODES}, got {mode!r}")

        # geometry (ComfyUI MiniMax H3 requires multiples of 32: VAE 16x * DiT 2x2 patch)
        width = merged.get("width", 1344)
        height = merged.get("height", 768)
        if not isinstance(width, int) or isinstance(width, bool) or width < CANVAS_MULTIPLE:
            errors.append(f"{ctx}.width: must be an integer >= {CANVAS_MULTIPLE}, got {width!r}")
        else:
            if width % CANVAS_MULTIPLE != 0:
                lo = (width // CANVAS_MULTIPLE) * CANVAS_MULTIPLE
                hi = lo + CANVAS_MULTIPLE
                errors.append(
                    f"{ctx}.width: {width} must be a multiple of {CANVAS_MULTIPLE} (nearest valid: {lo} or {hi})"
                )
            if width > MAX_SIDE:
                errors.append(f"{ctx}.width: {width} exceeds max side {MAX_SIDE}")

        if not isinstance(height, int) or isinstance(height, bool) or height < CANVAS_MULTIPLE:
            errors.append(f"{ctx}.height: must be an integer >= {CANVAS_MULTIPLE}, got {height!r}")
        else:
            if height % CANVAS_MULTIPLE != 0:
                lo = (height // CANVAS_MULTIPLE) * CANVAS_MULTIPLE
                hi = lo + CANVAS_MULTIPLE
                errors.append(
                    f"{ctx}.height: {height} must be a multiple of {CANVAS_MULTIPLE} (nearest valid: {lo} or {hi})"
                )
            if height > MAX_SIDE:
                errors.append(f"{ctx}.height: {height} exceeds max side {MAX_SIDE}")

        if (
            isinstance(width, int)
            and not isinstance(width, bool)
            and isinstance(height, int)
            and not isinstance(height, bool)
            and width * height > MAX_PIXELS
        ):
            errors.append(
                f"{ctx}: width*height={width * height} exceeds max {MAX_PIXELS} ({width}x{height})"
            )

        # fps
        fps = merged.get("fps", REQUIRED_FPS)
        if fps != REQUIRED_FPS or isinstance(fps, bool):
            errors.append(f"{ctx}.fps: must be fixed {REQUIRED_FPS}, got {fps!r}")

        # frames
        frames_raw = merged.get("frames", 124)
        frames = _validate_frame_field(frames_raw, "frames", ctx, snap_frames, errors, snap_notes)

        # turbo, steps, sampler, scheduler, lora_strength, shifts
        raw_entry_turbo = entry.get("turbo") if "turbo" in entry else None
        if "turbo" in entry:
            turbo_raw = "off" if raw_entry_turbo is None else raw_entry_turbo
            turbo_from_entry = True
        else:
            turbo_raw = defaults_turbo
            turbo_from_entry = False

        if not isinstance(turbo_raw, str) or turbo_raw not in SUPPORTED_TURBO_PRESETS:
            errors.append(
                f"{ctx}.turbo: must be one of {SUPPORTED_TURBO_PRESETS}, got {turbo_raw!r}"
            )
            turbo = "off"
        else:
            turbo = turbo_raw

        turbo_changed_by_entry = turbo_from_entry and turbo != defaults_turbo
        turbo_variant = (
            resolve_turbo_variant(turbo, mode)
            if turbo != "off" and mode in SUPPORTED_MODES
            else None
        )
        if turbo != "off" and mode in SUPPORTED_MODES and turbo_variant is None:
            errors.append(
                f"{ctx}.turbo: preset {turbo!r} is not supported for mode {mode!r}"
            )

        if "steps" in entry:
            steps = entry["steps"]
        elif turbo_changed_by_entry:
            steps = turbo_variant.default_steps if turbo_variant is not None else DEFAULT_STEPS
        elif "steps" in defaults:
            steps = defaults["steps"]
        else:
            steps = turbo_variant.default_steps if turbo_variant is not None else DEFAULT_STEPS
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            errors.append(f"{ctx}.steps: must be a positive integer, got {steps!r}")

        if "sampler" in entry and entry["sampler"] is not None:
            sampler = entry["sampler"]
        elif turbo_changed_by_entry:
            sampler = turbo_variant.sampler if turbo_variant is not None else DEFAULT_SAMPLER
        elif defaults.get("sampler") is not None:
            sampler = defaults["sampler"]
        else:
            sampler = turbo_variant.sampler if turbo_variant is not None else DEFAULT_SAMPLER
        if not isinstance(sampler, str) or not sampler.strip():
            errors.append(f"{ctx}.sampler: must be a non-empty string, got {sampler!r}")
            sampler = DEFAULT_SAMPLER

        scheduler = (
            turbo_variant.scheduler if turbo_variant is not None else DEFAULT_SCHEDULER
        )
        shift_video = turbo_variant.shift_video if turbo_variant is not None else None
        shift_audio = turbo_variant.shift_audio if turbo_variant is not None else None

        if "lora_strength" in entry and entry["lora_strength"] is not None:
            raw_lora_strength: Any = entry["lora_strength"]
        elif turbo_changed_by_entry:
            raw_lora_strength = turbo_variant.lora_strength if turbo_variant is not None else None
        elif defaults.get("lora_strength") is not None:
            raw_lora_strength = defaults["lora_strength"]
        else:
            raw_lora_strength = turbo_variant.lora_strength if turbo_variant is not None else None

        lora_strength: float | None
        if raw_lora_strength is None:
            lora_strength = None
        elif (
            not isinstance(raw_lora_strength, (int, float))
            or isinstance(raw_lora_strength, bool)
            or float(raw_lora_strength) <= 0
        ):
            errors.append(
                f"{ctx}.lora_strength: must be a positive number, got {raw_lora_strength!r}"
            )
            lora_strength = turbo_variant.lora_strength if turbo_variant is not None else None
        else:
            lora_strength = float(raw_lora_strength) if turbo != "off" else None

        cfg = merged.get("cfg", 1.0)
        if not isinstance(cfg, (int, float)) or isinstance(cfg, bool) or cfg <= 0:
            errors.append(f"{ctx}.cfg: must be a positive number, got {cfg!r}")
            cfg = 1.0
        else:
            cfg = float(cfg)

        # audio_mode & frame_fit
        audio_mode = merged.get("audio_mode", "generate")
        if audio_mode not in SUPPORTED_AUDIO_MODES:
            errors.append(
                f"{ctx}.audio_mode: must be one of {SUPPORTED_AUDIO_MODES}, got {audio_mode!r}"
            )

        frame_fit = merged.get("frame_fit", "strict_16_9")
        if frame_fit not in SUPPORTED_FRAME_FITS:
            errors.append(
                f"{ctx}.frame_fit: must be one of {SUPPORTED_FRAME_FITS}, got {frame_fit!r}"
            )

        refine_upscale = merged.get("refine_upscale", False)
        if not isinstance(refine_upscale, bool):
            errors.append(f"{ctx}.refine_upscale: must be boolean, got {refine_upscale!r}")
            refine_upscale = False

        continue_from_prev = entry.get("continue_from_prev", merged.get("continue_from_prev", False))
        if not isinstance(continue_from_prev, bool):
            errors.append(
                f"{ctx}.continue_from_prev: must be boolean, got {continue_from_prev!r}"
            )
            continue_from_prev = False

        if continue_from_prev and idx == 1:
            errors.append(f"{ctx}.continue_from_prev: cannot be true on the first job (index 1)")

        out_dir_raw = merged.get("out_dir")
        out_dir = _validate_posix_relpath(out_dir_raw, "out_dir", ctx, errors) or ""

        seed = merged.get("seed", 1000 + idx)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            errors.append(f"{ctx}.seed: must be a non-negative integer, got {seed!r}")
            seed = 0

        ref_image_size = merged.get("ref_image_size", "match")
        if ref_image_size not in ("match", "max"):
            errors.append(
                f"{ctx}.ref_image_size: must be 'match' or 'max', got {ref_image_size!r}"
            )

        upscale_factor = merged.get("upscale_factor", 1.5)
        if not isinstance(upscale_factor, (int, float)) or isinstance(upscale_factor, bool) or not (1.0 < float(upscale_factor) <= 2.0):
            errors.append(
                f"{ctx}.upscale_factor: must be in (1.0, 2.0], got {upscale_factor!r}"
            )
            upscale_factor = 1.5
        else:
            upscale_factor = float(upscale_factor)

        # Optional path fields (use entry directly for frame fields so defaults don't leak unexpectedly)
        start_frame = entry.get("start_frame", defaults.get("start_frame"))
        end_frame = entry.get("end_frame", defaults.get("end_frame"))
        peak_frame = entry.get("peak_frame", defaults.get("peak_frame"))

        if start_frame is not None:
            start_frame = _validate_posix_relpath(start_frame, "start_frame", ctx, errors)
        if end_frame is not None:
            end_frame = _validate_posix_relpath(end_frame, "end_frame", ctx, errors)
        if peak_frame is not None:
            peak_frame = _validate_posix_relpath(peak_frame, "peak_frame", ctx, errors)

        prompt: str | None = entry.get("prompt", defaults.get("prompt"))
        pre_prompt: str | None = entry.get("pre_prompt")
        post_prompt: str | None = entry.get("post_prompt")
        pre_frames: int | None = None
        post_frames: int | None = None
        ref_images: list[str] = []
        ref_videos: list[str] = []
        ref_audios: list[str] = []

        # Validate prompts & mode-specific fields
        if prompt is not None:
            prompt = _validate_prompt(prompt, "prompt", ctx, errors)
        if pre_prompt is not None:
            pre_prompt = _validate_prompt(pre_prompt, "pre_prompt", ctx, errors)
        if post_prompt is not None:
            post_prompt = _validate_prompt(post_prompt, "post_prompt", ctx, errors)

        if mode == "t2v":
            if prompt is None:
                errors.append(f"{ctx}.prompt: required for t2v mode")
            if start_frame is not None or end_frame is not None or peak_frame is not None:
                errors.append(f"{ctx}: t2v mode must not set start_frame, end_frame, or peak_frame")
        elif mode == "i2v":
            if prompt is None:
                errors.append(f"{ctx}.prompt: required for i2v mode")
            if start_frame is None:
                errors.append(f"{ctx}.start_frame: required for i2v mode")
            if end_frame is not None:
                errors.append(f"{ctx}.end_frame: not allowed in i2v mode (use fl2v)")
        elif mode == "fl2v":
            if prompt is None:
                errors.append(f"{ctx}.prompt: required for fl2v mode")
            if start_frame is None and end_frame is None:
                errors.append(
                    f"{ctx}: fl2v mode requires at least one of start_frame or end_frame"
                )
        elif mode == "mid_peak":
            if peak_frame is None:
                errors.append(f"{ctx}.peak_frame: required for mid_peak mode")
            if pre_prompt is None and prompt is None:
                errors.append(f"{ctx}: mid_peak requires pre_prompt or prompt")
            if post_prompt is None and prompt is None:
                errors.append(f"{ctx}: mid_peak requires post_prompt or prompt")
            raw_pre = entry.get("pre_frames", defaults.get("pre_frames"))
            raw_post = entry.get("post_frames", defaults.get("post_frames"))
            if raw_pre is not None:
                pre_frames = _validate_frame_field(
                    raw_pre, "pre_frames", ctx, snap_frames, errors, snap_notes
                )
            else:
                pre_frames = frames
            if raw_post is not None:
                post_frames = _validate_frame_field(
                    raw_post, "post_frames", ctx, snap_frames, errors, snap_notes
                )
            else:
                post_frames = frames
        elif mode == "r2v":
            if prompt is None:
                errors.append(f"{ctx}.prompt: required for r2v mode")
            raw_ref_images = entry.get("ref_images")
            if not isinstance(raw_ref_images, list) or not (1 <= len(raw_ref_images) <= 9):
                errors.append(f"{ctx}.ref_images: r2v requires 1 to 9 reference image paths")
            else:
                for i, p in enumerate(raw_ref_images, 1):
                    vp = _validate_posix_relpath(p, f"ref_images[{i}]", ctx, errors)
                    if vp:
                        ref_images.append(vp)

            raw_ref_videos = entry.get("ref_videos", [])
            if raw_ref_videos is None:
                raw_ref_videos = []
            if not isinstance(raw_ref_videos, list) or len(raw_ref_videos) > 3:
                errors.append(f"{ctx}.ref_videos: must be a list of 0 to 3 paths")
            else:
                for i, p in enumerate(raw_ref_videos, 1):
                    vp = _validate_posix_relpath(p, f"ref_videos[{i}]", ctx, errors)
                    if vp:
                        ref_videos.append(vp)

            raw_ref_audios = entry.get("ref_audios", [])
            if raw_ref_audios is None:
                raw_ref_audios = []
            if not isinstance(raw_ref_audios, list) or len(raw_ref_audios) > 3:
                errors.append(f"{ctx}.ref_audios: must be a list of 0 to 3 paths")
            else:
                for i, p in enumerate(raw_ref_audios, 1):
                    vp = _validate_posix_relpath(p, f"ref_audios[{i}]", ctx, errors)
                    if vp:
                        ref_audios.append(vp)

        job = VideoJob(
            index=idx,
            tag=tag_safe,
            mode=mode,
            width=width if isinstance(width, int) else 1344,
            height=height if isinstance(height, int) else 768,
            fps=REQUIRED_FPS,
            frames=frames,
            steps=steps if isinstance(steps, int) else 25,
            cfg=cfg,
            audio_mode=audio_mode,
            frame_fit=frame_fit,
            refine_upscale=refine_upscale,
            out_dir=out_dir,
            seed=seed,
            prompt=prompt,
            start_frame=start_frame,
            end_frame=end_frame,
            peak_frame=peak_frame,
            pre_prompt=pre_prompt,
            post_prompt=post_prompt,
            pre_frames=pre_frames,
            post_frames=post_frames,
            ref_images=ref_images,
            ref_videos=ref_videos,
            ref_audios=ref_audios,
            continue_from_prev=continue_from_prev,
            ref_image_size=ref_image_size,
            upscale_factor=upscale_factor,
            turbo=turbo,
            sampler=sampler,
            scheduler=scheduler,
            lora_strength=lora_strength,
            shift_video=shift_video,
            shift_audio=shift_audio,
        )

        # File existence check if workspace is provided
        if check_files and workspace is not None:
            for field_name, relpath in job.all_input_relpaths():
                full = resolve_workspace_path(workspace, relpath)
                if not full.is_file():
                    errors.append(
                        f"{ctx}.{field_name}: file not found under workspace: {relpath} ({full})"
                    )

        parsed_jobs.append(job)

    if errors:
        raise ManifestValidationError(errors)

    return Manifest(
        schema=schema,
        stage=stage,
        defaults=defaults,
        jobs=parsed_jobs,
        snap_notes=snap_notes,
    )
