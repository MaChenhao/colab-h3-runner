"""Offline tests for 16:9 strict validation, contain_blur, and crop_center."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from colab_h3_runner.image_fit import FrameFitError, fit_keyframe_image, validate_keyframe_fit


def _make_img(path: Path, width: int, height: int, color: tuple[int, int, int] = (200, 40, 40)) -> Path:
    img = Image.new("RGB", (width, height), color)
    img.save(path, format="PNG")
    return path


def test_strict_16_9_accepts_widescreen(tmp_path: Path) -> None:
    p = _make_img(tmp_path / "ok_16x9.png", 1280, 720)
    w, h, ratio = validate_keyframe_fit(p, "strict_16_9")
    assert (w, h) == (1280, 720)
    assert 1.70 <= ratio <= 1.85

    p2 = _make_img(tmp_path / "ok_1344.png", 1344, 768)
    _, _, ratio2 = validate_keyframe_fit(p2, "strict_16_9")
    assert 1.70 <= ratio2 <= 1.85


def test_strict_16_9_rejects_4_3_and_portrait(tmp_path: Path) -> None:
    p_4_3 = _make_img(tmp_path / "legacy_4_3.png", 1024, 768)
    with pytest.raises(FrameFitError) as exc:
        validate_keyframe_fit(p_4_3, "strict_16_9", label="v01.peak_frame")
    msg = str(exc.value)
    assert "1.333" in msg
    assert "strict_16_9" in msg
    assert "contain_blur" in msg

    p_portrait = _make_img(tmp_path / "portrait.png", 720, 1280)
    with pytest.raises(FrameFitError):
        validate_keyframe_fit(p_portrait, "strict_16_9")


def test_contain_blur_preserves_full_4_3_frame_without_cropping(tmp_path: Path) -> None:
    # Draw a bright green top-to-bottom bar inside a 4:3 image so we verify head/feet aren't cropped
    src = tmp_path / "char_4_3.png"
    img = Image.new("RGB", (800, 600), (20, 20, 20))
    for y in range(600):
        img.putpixel((400, y), (0, 255, 0))
    img.save(src, format="PNG")

    dst = tmp_path / "out_contain.png"
    fit_keyframe_image(src, dst, 1280, 720, "contain_blur")

    with Image.open(dst) as out:
        assert out.size == (1280, 720)
        # Top & bottom pixels along vertical center must still contain green foreground (no head/foot crop)
        top_px = out.getpixel((640, 2))
        bot_px = out.getpixel((640, 717))
        assert top_px[1] > 100
        assert bot_px[1] > 100


def test_crop_center_outputs_exact_target_dimensions(tmp_path: Path) -> None:
    src = _make_img(tmp_path / "char_4_3.png", 1024, 768)
    dst = tmp_path / "out_crop.png"
    fit_keyframe_image(src, dst, 1280, 720, "crop_center")
    with Image.open(dst) as out:
        assert out.size == (1280, 720)
