import io
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
from app.core.exceptions import InvalidImageError, PayloadTooLargeError
from app.core.security import sanitize_filename


_FORMAT_TO_EXT = {"JPEG": ".jpg", "PNG": ".png"}
EXIF_ORIENTATION_TAG = 274


def get_exif_orientation(source: Path | Image.Image) -> int:
    """Return EXIF Orientation tag (1..8), defaulting to 1 when absent or invalid."""
    try:
        if isinstance(source, Image.Image):
            val = int(source.getexif().get(EXIF_ORIENTATION_TAG, 1))
        else:
            with Image.open(source) as im:
                val = int(im.getexif().get(EXIF_ORIENTATION_TAG, 1))
        return val if 1 <= val <= 8 else 1
    except Exception:
        return 1


def oriented_size(width: int, height: int, orientation: int) -> tuple[int, int]:
    """Return display (width, height) after applying EXIF orientation without modifying pixels."""
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def orient_pil_image(img: Image.Image, orientation: int) -> Image.Image:
    """Apply the EXIF Orientation transform matching PIL.ImageOps.exif_transpose."""
    ops = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }
    op = ops.get(orientation)
    return img.transpose(op) if op is not None else img


def orient_array(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply the EXIF Orientation transform to a 2D (H, W) or 3D (H, W, C) array."""
    if orientation == 2:
        return np.fliplr(arr)
    if orientation == 3:
        return np.rot90(arr, 2)
    if orientation == 4:
        return np.flipud(arr)
    if orientation == 5:
        return np.fliplr(np.rot90(arr, 3))
    if orientation == 6:
        return np.rot90(arr, 3)  # 90 CW
    if orientation == 7:
        return np.fliplr(np.rot90(arr, 1))
    if orientation == 8:
        return np.rot90(arr, 1)  # 90 CCW
    return arr


def orient_bbox(
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    raw_w: int,
    raw_h: int,
    orientation: int,
) -> tuple[int, int, int, int]:
    """Map a half-open [x_min, y_min, x_max, y_max] box from stored pixels to display orientation."""
    if orientation == 1 or orientation not in range(2, 9):
        return x_min, y_min, x_max, y_max
    xs = [x_min, x_max - 1]
    ys = [y_min, y_max - 1]
    pts: list[tuple[int, int]] = []
    for x in xs:
        for y in ys:
            if orientation == 2:
                pts.append((raw_w - 1 - x, y))
            elif orientation == 3:
                pts.append((raw_w - 1 - x, raw_h - 1 - y))
            elif orientation == 4:
                pts.append((x, raw_h - 1 - y))
            elif orientation == 5:
                pts.append((y, x))
            elif orientation == 6:
                pts.append((raw_h - 1 - y, x))
            elif orientation == 7:
                pts.append((raw_h - 1 - y, raw_w - 1 - x))
            elif orientation == 8:
                pts.append((y, raw_w - 1 - x))
    nx1 = min(p[0] for p in pts)
    ny1 = min(p[1] for p in pts)
    nx2 = max(p[0] for p in pts) + 1
    ny2 = max(p[1] for p in pts) + 1
    return nx1, ny1, nx2, ny2


@dataclass(frozen=True)
class ValidatedImage:
    safe_filename: str
    image_format: str
    extension: str
    width: int
    height: int
    size_bytes: int


def validate_image_bytes(
    data: bytes,
    filename: str | None,
    max_bytes: int,
    allowed_formats: set[str],
    max_pixels: int = 25_000_000,
) -> ValidatedImage:
    size_bytes = len(data)
    if size_bytes == 0:
        raise InvalidImageError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise PayloadTooLargeError(f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width * height > max_pixels or width <= 0 or height <= 0:
                raise InvalidImageError(
                    f"Image dimensions ({width}x{height}) exceed safe pixel limit ({max_pixels} pixels)."
                )
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
            img.load()
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("Image exceeds decompression bomb pixel safety limit.") from exc
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is corrupted or not a valid image.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels

    if fmt not in allowed_formats:
        raise InvalidImageError(f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG.")

    return ValidatedImage(
        safe_filename=sanitize_filename(filename),
        image_format=fmt,
        extension=_FORMAT_TO_EXT[fmt],
        width=width,
        height=height,
        size_bytes=size_bytes,
    )
