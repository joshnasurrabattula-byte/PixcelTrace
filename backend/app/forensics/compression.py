from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from app.models.schemas import ForensicFinding, SeverityLevel


def analyze_compression(image_path: Path) -> ForensicFinding:
    """Inspect JPEG quantization tables and 8x8 DCT block-boundary discontinuity."""
    with Image.open(image_path) as img:
        fmt = (img.format or "UNKNOWN").upper()
        quant_tables = getattr(img, "quantization", None) or {}
        subsampling = img.info.get("subsampling")

    # Ignore EXIF orientation so 8x8 block boundaries are measured on stored JPEG pixels.
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None:
        raise ValueError("OpenCV failed to decode image for compression analysis.")

    gray_f = gray.astype(np.float32)
    h, w = gray_f.shape

    # Measure 8x8 block boundary vs interior horizontal gradient ratio
    block_energy = 0.0
    interior_energy = 0.0
    if w >= 16:
        diffs = np.abs(gray_f[:, 1:] - gray_f[:, :-1])
        cols = np.arange(1, w)
        is_block_edge = (cols % 8) == 0
        if np.any(is_block_edge):
            block_energy = float(diffs[:, is_block_edge].mean())
        if np.any(~is_block_edge):
            interior_energy = float(diffs[:, ~is_block_edge].mean())

    blockiness_ratio = round(block_energy / max(interior_energy, 1e-6), 4) if interior_energy > 0 else 1.0

    q_summary = "N/A (non-JPEG container)"
    mean_q = None
    if fmt == "JPEG" and quant_tables:
        first_table = next(iter(quant_tables.values()))
        mean_q = round(float(np.mean(first_table)), 2)
        q_summary = f"{len(quant_tables)} quantization table(s), mean_q={mean_q}"

    if blockiness_ratio > 1.25:
        severity = SeverityLevel.low
        interp = "Elevated 8x8 block-boundary discontinuity detected, consistent with heavy or repeated JPEG compression."
    else:
        severity = SeverityLevel.info
        interp = "Compression blockiness is within normal bounds for the container format."

    return ForensicFinding(
        module="compression",
        indicator_name="Compression & Block-Artifact Analysis",
        observed_result=f"format={fmt}, {q_summary}, blockiness_ratio={blockiness_ratio}",
        interpretation=interp,
        severity=severity,
        limitations=(
            "Re-saving images through web services or messaging apps alters quantization tables and introduces "
            "legitimate 8x8 block boundaries; lossless PNGs may still retain prior JPEG blockiness if converted."
        ),
        details={
            "format": fmt,
            "quantization_tables_count": len(quant_tables),
            "mean_quantization": mean_q,
            "subsampling": subsampling,
            "blockiness_ratio": blockiness_ratio,
        },
    )
