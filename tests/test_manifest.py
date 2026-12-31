"""Offline tests for manifest schema validation, 17k+5 grid, and --indices parsing."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from colab_h3_runner.manifest import (
    ManifestValidationError,
    is_valid_frame_count,
    parse_indices_spec,
    snap_frame_count,
    validate_manifest_data,
)


def _base_manifest() -> dict:
    return {
        "schema": "heroine_studio_h3_video_v1",
        "stage": "ballet/stage21_night_spring_shrine",
        "defaults": {
            "mode": "fl2v",
            "width": 1280,
            "height": 704,
            "fps": 24,
            "frames": 124,
            "steps": 25,
            "cfg": 1.0,
            "audio_mode": "generate",
            "frame_fit": "strict_16_9",
            "refine_upscale": False,
            "out_dir": "heroines/ballet/stages/stage21_night_spring_shrine/videos",
        },
        "jobs": [
            {
                "tag": "v01_t2v",
                "mode": "t2v",
                "prompt": "Moonlit shrine courtyard with drifting cherry blossoms and gentle wind.",
                "seed": 1001,
            },
            {
                "tag": "v02_end_only",
                "mode": "fl2v",
                "start_frame": None,
                "end_frame": "frames/v02_end.png",
                "prompt": "Camera rushes forward into a dramatic shrine silhouette.",
                "seed": 1002,
            },
            {
                "tag": "v03_mid_peak",
                "mode": "mid_peak",
                "start_frame": None,
                "peak_frame": "frames/v03_peak.png",
                "end_frame": None,
                "pre_prompt": "Slow build-up toward the leap.",
                "post_prompt": "Graceful landing with ribbon trail.",
                "pre_frames": 73,
                "post_frames": 73,
                "seed": 1003,
            },
            {
                "tag": "v04_r2v",
                "mode": "r2v",
                "prompt": "<Picture 1> dances under lanterns with <Audio 1>.",
                "ref_images": ["refs/char1.png"],
                "ref_videos": ["refs/motion1.mp4"],
                "ref_audios": ["refs/bgm1.wav"],
                "seed": 1004,
            },
        ],
    }


def test_frame_grid_helpers() -> None:
    for valid in (5, 22, 39, 56, 73, 90, 107, 124, 141, 158):
        assert is_valid_frame_count(valid)
        assert snap_frame_count(valid) == valid

    for invalid, expected in [(1, 5), (6, 22), (72, 73), (100, 107), (120, 124), (125, 141)]:
        assert not is_valid_frame_count(invalid)
        assert snap_frame_count(invalid) == expected


def test_valid_manifest_all_modes() -> None:
    manifest = validate_manifest_data(_base_manifest(), check_files=False)
    assert len(manifest.jobs) == 4
    assert manifest.jobs[1].mode == "fl2v"
    assert manifest.jobs[1].start_frame is None
    assert manifest.jobs[1].end_frame == "frames/v02_end.png"
    assert manifest.jobs[2].resolved_pre_frames() == 73
    assert manifest.jobs[2].resolved_post_frames() == 73


def test_rejects_duplicate_and_invalid_tags() -> None:
    data = _base_manifest()
    data["jobs"][1]["tag"] = "v01_t2v"
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False)
    assert "duplicate tag" in str(exc.value)

    data2 = _base_manifest()
    data2["jobs"][0]["tag"] = "bad tag/name"
    with pytest.raises(ManifestValidationError) as exc2:
        validate_manifest_data(data2, check_files=False)
    assert "tag" in str(exc2.value)


def test_rejects_negative_prompt_and_newlines() -> None:
    data = _base_manifest()
    data["jobs"][0]["negative_prompt"] = "blurry"
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False)
    assert "negative_prompt" in str(exc.value)

    data2 = _base_manifest()
    data2["jobs"][0]["prompt"] = "Line one\nLine two"
    with pytest.raises(ManifestValidationError) as exc2:
        validate_manifest_data(data2, check_files=False)
    assert "newlines" in str(exc2.value)


def test_geometry_and_fps_validation() -> None:
    data = _base_manifest()
    data["defaults"]["width"] = 1281  # not multiple of 32
    data["defaults"]["height"] = 720  # 720 % 32 == 16 -> invalid for H3 2x2 patch
    data["defaults"]["fps"] = 30
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False)
    msg = str(exc.value)
    assert "multiple of 32" in msg
    assert "704 or 736" in msg
    assert "fixed 24" in msg

    data2 = _base_manifest()
    data2["defaults"]["width"] = 1344
    data2["defaults"]["height"] = 800  # 1,075,200 > 1,032,192
    with pytest.raises(ManifestValidationError) as exc2:
        validate_manifest_data(data2, check_files=False)
    assert "1032192" in str(exc2.value)


def test_frames_grid_reject_and_snap_frames() -> None:
    data = _base_manifest()
    data["jobs"][0]["frames"] = 120
    data["jobs"][2]["pre_frames"] = 70
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False, snap_frames=False)
    assert "17k+5" in str(exc.value)

    snapped = validate_manifest_data(copy.deepcopy(data), check_files=False, snap_frames=True)
    assert snapped.jobs[0].frames == 124
    assert snapped.jobs[2].pre_frames == 73
    assert len(snapped.snap_notes) == 2


def test_rejects_absolute_and_traversal_paths() -> None:
    data = _base_manifest()
    data["jobs"][1]["end_frame"] = "/abs/path/end.png"
    data["jobs"][2]["peak_frame"] = "../escape.png"
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False)
    msg = str(exc.value)
    assert "relative to --workspace" in msg
    assert "escape --workspace" in msg


def test_rejects_continue_from_prev_on_first_job() -> None:
    data = _base_manifest()
    data["jobs"][0]["continue_from_prev"] = True
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False)
    assert "continue_from_prev" in str(exc.value)


def test_r2v_reference_limits() -> None:
    data = _base_manifest()
    data["jobs"][3]["ref_images"] = []
    data["jobs"][3]["ref_videos"] = ["a.mp4", "b.mp4", "c.mp4", "d.mp4"]
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, check_files=False)
    msg = str(exc.value)
    assert "1 to 9" in msg
    assert "0 to 3" in msg


def test_check_files_missing_raises(tmp_path: Path) -> None:
    data = _base_manifest()
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest_data(data, workspace=tmp_path, check_files=True)
    assert "file not found" in str(exc.value)


def test_parse_indices_spec() -> None:
    assert parse_indices_spec(None, 5) == [1, 2, 3, 4, 5]
    assert parse_indices_spec("1-3,5", 5) == [1, 2, 3, 5]
    assert parse_indices_spec("4,2-3", 5) == [2, 3, 4]
    with pytest.raises(ValueError):
        parse_indices_spec("0-2", 5)
    with pytest.raises(ValueError):
        parse_indices_spec("1-6", 5)
    with pytest.raises(ValueError):
        parse_indices_spec("abc", 5)
