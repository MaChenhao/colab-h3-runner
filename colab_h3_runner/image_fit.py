"""16:9 keyframe aspect-ratio validation and safe image fitting (anti-crop guard)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from .constants import STRICT_16_9_MAX_RATIO, STRICT_16_9_MIN_RATIO, SUPPORTED_FRAME_FITS


class FrameFitError(ValueError):
    """Raised when an input keyframe violates the configured frame_fit policy."""


def inspect_image_size(image_path: Path) -> tuple[int, int]:
    """Return (width, height) of an image after respecting EXIF orientation."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        return img.size


def validate_keyframe_fit(
    image_path: Path,
    frame_fit: str,
    *,
    label: str | None = None,
) -> tuple[int, int, float]:
    """Validate an image against frame_fit policy without mutating it.

    Returns (width, height, aspect_ratio).
    Raises FrameFitError if strict_16_9 rejects the aspect ratio (e.g. 4:3 image).
    """
    if frame_fit not in SUPPORTED_FRAME_FITS:
        raise FrameFitError(f"Unsupported frame_fit mode: {frame_fit!r}")
    if not image_path.is_file():
        raise FrameFitError(f"Keyframe image not found: {image_path}")

    width, height = inspect_image_size(image_path)
    if width <= 0 or height <= 0:
        raise FrameFitError(f"Invalid image dimensions {width}x{height} for {image_path}")

    ratio = width / height
    name = label or str(image_path)
    if frame_fit == "strict_16_9":
        if not (STRICT_16_9_MIN_RATIO <= ratio <= STRICT_16_9_MAX_RATIO):
            raise FrameFitError(
                f"{name}: aspect ratio {ratio:.3f} ({width}x{height}) is outside strict_16_9 "
                f"allowed range [{STRICT_16_9_MIN_RATIO:.2f}, {STRICT_16_9_MAX_RATIO:.2f}]. "
                "Refusing to silently crop head/feet; supply a 16:9 keyframe or explicitly set "
                "frame_fit='contain_blur' or 'crop_center'."
            )
    return width, height, ratio


def fit_keyframe_image(
    src_path: Path,
    dst_path: Path,
    target_width: int,
    target_height: int,
    frame_fit: str,
    *,
    blur_radius: float = 28.0,
) -> Path:
    """Prepare a keyframe at exact (target_width, target_height) according to frame_fit.

    - strict_16_9: validates ratio in [1.70, 1.85], then high-quality Lanczos resize.
    - contain_blur: preserves full source frame without cropping; fills side/top-bottom
      bars with a cover-scaled, Gaussian-blurred background of the same image.
    - crop_center: explicit center-crop cover resize.
    """
    validate_keyframe_fit(src_path, frame_fit)

    with Image.open(src_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        src_w, src_h = img.size

        if frame_fit == "strict_16_9":
            if (src_w, src_h) == (target_width, target_height):
                out = img.copy()
            else:
                out = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
        elif frame_fit == "contain_blur":
            # Blurred cover background filling target canvas
            bg = ImageOps.fit(
                img,
                (target_width, target_height),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            ).filter(ImageFilter.GaussianBlur(radius=blur_radius))

            # Aspect-preserving foreground containing 100% of original subject
            scale = min(target_width / src_w, target_height / src_h)
            fg_w = max(1, round(src_w * scale))
            fg_h = max(1, round(src_h * scale))
            fg = img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
            offset_x = (target_width - fg_w) // 2
            offset_y = (target_height - fg_h) // 2
            bg.paste(fg, (offset_x, offset_y))
            out = bg
        elif frame_fit == "crop_center":
            out = ImageOps.fit(
                img,
                (target_width, target_height),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
        else:
            raise FrameFitError(f"Unsupported frame_fit mode: {frame_fit!r}")

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst_path, format="PNG")
    return dst_path
