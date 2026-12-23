import io
from pathlib import Path
import numpy as np
from PIL import Image
from app.models.schemas import ForensicFinding, SeverityLevel
from app.utils.image_validation import get_exif_orientation, orient_pil_image


def analyze_ela(
    image_path: Path,
    analysis_id: str,
    outputs_dir: Path,
    quality: int = 90,
    scale: float = 15.0,
) -> ForensicFinding:
    """Compute Error Level Analysis (ELA) residual map and summary statistics."""
    out_dir = outputs_dir / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ela_file = out_dir / "ela.png"
    rel_path = f"{analysis_id}/ela.png"

    with Image.open(image_path) as img:
        orig_fmt = (img.format or "UNKNOWN").upper()
        orientation = get_exif_orientation(img)
        # Analyze untouched stored pixels so the JPEG 8x8 grid is not disturbed.
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as resaved:
            orig_arr = np.asarray(rgb, dtype=np.float32)
            resaved_arr = np.asarray(resaved.convert("RGB"), dtype=np.float32)

    diff = np.abs(orig_arr - resaved_arr)
    gray_diff = diff.mean(axis=2)
    mean_err = float(gray_diff.mean())
    std_err = float(gray_diff.std())
    max_err = float(diff.max())
    high_ratio = float((gray_diff > (mean_err + 3.0 * max(std_err, 1e-3))).mean())

    # Amplify residual for human inspection, then rotate output map to display orientation.
    vis = np.clip(diff * scale, 0, 255).astype(np.uint8)
    orient_pil_image(Image.fromarray(vis), orientation).save(ela_file, format="PNG")

    if high_ratio > 0.03 and std_err > 4.0 and orig_fmt == "JPEG":
        severity = SeverityLevel.medium
        interp = (
            "Localized regions exhibit elevated re-compression error variance relative to the rest of the image, "
            "which can indicate differing compression histories."
        )
    else:
        severity = SeverityLevel.info
        interp = "Error level distribution is relatively uniform or consistent with single-pass compression/edges."

    return ForensicFinding(
        module="ela",
        indicator_name="Error Level Analysis (ELA)",
        observed_result=f"mean_error={mean_err:.2f}, std={std_err:.2f}, max={max_err:.1f}, high_outlier_ratio={high_ratio:.4f}",
        interpretation=interp,
        severity=severity,
        limitations=(
            "ELA is sensitive to edge complexity, resizing, and multiple JPEG saves; lossless PNGs re-saved as JPEG "
            "naturally show edge-correlated residuals that do not imply tampering."
        ),
        artifact_path=rel_path,
        details={
            "quality": quality,
            "scale": scale,
            "source_format": orig_fmt,
            "mean_error": round(mean_err, 4),
            "std_error": round(std_err, 4),
            "max_error": round(max_err, 4),
            "high_outlier_ratio": round(high_ratio, 6),
        },
    )
