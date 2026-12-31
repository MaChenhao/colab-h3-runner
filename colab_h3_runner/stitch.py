"""FFmpeg stitching for mid_peak videos (drop duplicate frame 0 + 40ms audio acrossfade)
and 22-frame tail extraction for continue_from_prev."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .constants import CONTINUE_GUIDE_FRAMES, MID_PEAK_AUDIO_CROSSFADE_SEC, REQUIRED_FPS


class StitchError(RuntimeError):
    """Raised when ffmpeg video stitching or clip extraction fails."""


def build_mid_peak_ffmpeg_cmd(
    part1_path: Path,
    part2_path: Path,
    output_path: Path,
    *,
    audio_mode: str = "generate",
    crossfade_sec: float = MID_PEAK_AUDIO_CROSSFADE_SEC,
    fps: int = REQUIRED_FPS,
    crf: int = 18,
) -> list[str]:
    """Assemble the ffmpeg command that merges mid_peak Part 1 and Part 2 seamlessly.

    - Video: drops frame 0 of Part 2 (`trim=start_frame=1,setpts=PTS-STARTPTS`) to eliminate
      the duplicated peak_frame stutter, then concatenates `[0:v][v1]`.
    - Audio (`audio_mode='generate'`): trims `1/fps` seconds from Part 2 audio so A/V stays
      phase-locked after dropping frame 0, then applies triangular `acrossfade` (~40ms).
    - Audio (`audio_mode='mute'`): concatenates video only and strips audio (`-an`).
    """
    if audio_mode not in ("generate", "mute"):
        raise ValueError(f"Unsupported audio_mode: {audio_mode!r}")

    frame_dur = 1.0 / float(fps)

    if audio_mode == "generate":
        filter_complex = (
            "[0:v]setpts=PTS-STARTPTS[v0];"
            "[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[v1];"
            "[v0][v1]concat=n=2:v=1:a=0[vout];"
            "[0:a]asetpts=PTS-STARTPTS[a0];"
            f"[1:a]atrim=start={frame_dur:.6f},asetpts=PTS-STARTPTS[a1];"
            f"[a0][a1]acrossfade=d={crossfade_sec:.3f}:c1=tri:c2=tri[aout]"
        )
        return [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(part1_path),
            "-i",
            str(part2_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    # Mute mode: video-only concat
    filter_complex = (
        "[0:v]setpts=PTS-STARTPTS[v0];"
        "[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[v1];"
        "[v0][v1]concat=n=2:v=1:a=0[vout]"
    )
    return [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(part1_path),
        "-i",
        str(part2_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-r",
        str(fps),
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def stitch_mid_peak_videos(
    part1_path: Path,
    part2_path: Path,
    output_path: Path,
    *,
    audio_mode: str = "generate",
    crossfade_sec: float = MID_PEAK_AUDIO_CROSSFADE_SEC,
    fps: int = REQUIRED_FPS,
) -> Path:
    """Run ffmpeg to seamlessly merge mid_peak Part 1 and Part 2 into `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_mid_peak_ffmpeg_cmd(
        part1_path,
        part2_path,
        output_path,
        audio_mode=audio_mode,
        crossfade_sec=crossfade_sec,
        fps=fps,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise StitchError("ffmpeg executable not found in PATH") from exc

    if proc.returncode != 0:
        raise StitchError(
            f"ffmpeg mid_peak stitch failed (code {proc.returncode}): {proc.stderr.strip()}"
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise StitchError(f"ffmpeg produced an empty output file: {output_path}")
    return output_path


def build_extract_tail_clip_cmd(
    prev_video_path: Path,
    out_clip_path: Path,
    *,
    num_frames: int = CONTINUE_GUIDE_FRAMES,
    fps: int = REQUIRED_FPS,
    include_audio: bool = True,
) -> list[str]:
    """Build an ffmpeg command extracting the trailing `num_frames` clip (+ audio) for continuation."""
    duration_sec = num_frames / float(fps)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-sseof",
        f"-{duration_sec:.6f}",
        "-i",
        str(prev_video_path),
        "-frames:v",
        str(num_frames),
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "14",
    ]
    if include_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-ac", "2"])
    else:
        cmd.append("-an")
    cmd.append(str(out_clip_path))
    return cmd


def extract_tail_clip(
    prev_video_path: Path,
    out_clip_path: Path,
    *,
    num_frames: int = CONTINUE_GUIDE_FRAMES,
    fps: int = REQUIRED_FPS,
    include_audio: bool = True,
) -> Path:
    """Extract the last `num_frames` (default 22) + soundtrack from `prev_video_path`."""
    if not prev_video_path.is_file() or prev_video_path.stat().st_size == 0:
        raise StitchError(
            f"continue_from_prev requires previous completed video, not found: {prev_video_path}"
        )
    out_clip_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_extract_tail_clip_cmd(
        prev_video_path,
        out_clip_path,
        num_frames=num_frames,
        fps=fps,
        include_audio=include_audio,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise StitchError("ffmpeg executable not found in PATH") from exc

    if proc.returncode != 0:
        raise StitchError(
            f"ffmpeg tail extraction failed (code {proc.returncode}): {proc.stderr.strip()}"
        )
    if not out_clip_path.is_file() or out_clip_path.stat().st_size == 0:
        raise StitchError(f"Extracted continuation clip is empty: {out_clip_path}")
    return out_clip_path
