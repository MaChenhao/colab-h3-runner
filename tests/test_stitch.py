"""Offline tests for mid_peak ffmpeg stitching and 22-frame tail clip extraction."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from colab_h3_runner.stitch import (
    build_extract_tail_clip_cmd,
    build_mid_peak_ffmpeg_cmd,
    extract_tail_clip,
    stitch_mid_peak_videos,
)


def test_mid_peak_ffmpeg_cmd_with_audio_crossfade() -> None:
    cmd = build_mid_peak_ffmpeg_cmd(
        Path("/tmp/p1.mp4"),
        Path("/tmp/p2.mp4"),
        Path("/tmp/out.mp4"),
        audio_mode="generate",
    )
    joined = " ".join(cmd)
    assert "trim=start_frame=1,setpts=PTS-STARTPTS[v1]" in joined
    assert "[v0][v1]concat=n=2:v=1:a=0[vout]" in joined
    assert "atrim=start=0.041667,asetpts=PTS-STARTPTS[a1]" in joined
    assert "acrossfade=d=0.040:c1=tri:c2=tri[aout]" in joined
    assert "-ar 32000" in joined
    assert "-ac 2" in joined


def test_mid_peak_ffmpeg_cmd_mute_mode() -> None:
    cmd = build_mid_peak_ffmpeg_cmd(
        Path("/tmp/p1.mp4"),
        Path("/tmp/p2.mp4"),
        Path("/tmp/out_mute.mp4"),
        audio_mode="mute",
    )
    joined = " ".join(cmd)
    assert "trim=start_frame=1,setpts=PTS-STARTPTS[v1]" in joined
    assert "-an" in cmd
    assert "acrossfade" not in joined


def test_extract_tail_clip_cmd() -> None:
    cmd = build_extract_tail_clip_cmd(Path("/tmp/prev.mp4"), Path("/tmp/tail22.mp4"))
    joined = " ".join(cmd)
    assert "-sseof -0.916667" in joined
    assert "-frames:v 22" in joined
    assert "-c:a aac" in joined


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe unavailable")
def test_real_ffmpeg_mid_peak_stitch_and_tail_extract(tmp_path: Path) -> None:
    p1 = tmp_path / "p1.mp4"
    p2 = tmp_path / "p2.mp4"
    out = tmp_path / "stitched.mp4"
    tail = tmp_path / "tail22.mp4"

    # Generate two 1-second (24-frame) synthetic MP4 clips with 32kHz stereo audio
    for clip, color, freq in [(p1, "blue", 440), (p2, "red", 554)]:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=160x96:r=24:d=1.0",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:sample_rate=32000:duration=1.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-ar",
                "32000",
                str(clip),
            ],
            check=True,
        )

    stitch_mid_peak_videos(p1, p2, out, audio_mode="generate", fps=24)
    assert out.is_file() and out.stat().st_size > 0

    # Verify stitched video frame count is 24 + 24 - 1 = 47 frames (frame 0 of p2 dropped!)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(probe.stdout.strip()) == 47

    # Verify 22-frame tail extraction
    extract_tail_clip(out, tail, num_frames=22, fps=24, include_audio=True)
    assert tail.is_file() and tail.stat().st_size > 0
    probe_tail = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(tail),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(probe_tail.stdout.strip()) == 22
