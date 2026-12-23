from pathlib import Path
from typing import Any
import cv2
import numpy as np
from app.models.schemas import ForensicFinding, SeverityLevel
from app.utils.image_validation import get_exif_orientation, orient_array, orient_bbox

# Immerkaer (1996) 3x3 high-pass noise estimation kernel, scaled by 1/6 for unit white-noise gain.
_IMMERKAER_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
    dtype=np.float32,
) / 6.0

_MIN_WINDOW = 9
_MAX_WINDOW = 33
_FFT_MAX_SIDE = 1024
_HF_RADIUS_FRAC = 0.35
_ROBUST_Z_WARN = 3.5
_ROBUST_Z_MED = 4.0
_MIN_NOISE_COVERAGE = 0.10
_MAX_UNUSUAL_AREA_FOR_LOCAL_EDIT = 0.45
_MIN_REGION_AREA_LOW = 0.005
_MIN_REGION_AREA_MED = 0.01


def _odd_window_size(h: int, w: int) -> int:
    raw = max(_MIN_WINDOW, min(_MAX_WINDOW, min(h, w) // 24))
    return raw if raw % 2 == 1 else raw + 1


def _write_gray_vis(path: Path, data: np.ndarray, scale_max: float, orientation: int = 1) -> None:
    denom = max(float(scale_max), 1e-6)
    norm = np.clip((data / denom) * 255.0, 0.0, 255.0).astype(np.uint8)
    cv2.imwrite(str(path), orient_array(norm, orientation))


def _write_color_vis(path: Path, data: np.ndarray, scale_max: float, colormap: int, orientation: int = 1) -> None:
    denom = max(float(scale_max), 1e-6)
    norm = np.clip((data / denom) * 255.0, 0.0, 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, colormap)
    cv2.imwrite(str(path), orient_array(colored, orientation))


def _fft_high_freq_ratio(patch: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (high_frequency_energy_ratio, log_magnitude_spectrum) using a 2D Hann window."""
    ph, pw = patch.shape
    if ph < 8 or pw < 8:
        return 0.0, np.zeros((max(ph, 1), max(pw, 1)), dtype=np.float32)

    centered = patch - float(patch.mean())
    if float(centered.std()) < 1e-5:
        return 0.0, np.zeros((ph, pw), dtype=np.float32)

    wy = np.hanning(ph).astype(np.float32)
    wx = np.hanning(pw).astype(np.float32)
    windowed = centered * (wy[:, None] * wx[None, :])

    spectrum = np.fft.fftshift(np.fft.fft2(windowed))
    mag = np.abs(spectrum).astype(np.float32)
    power = mag * mag

    cy, cx = ph / 2.0, pw / 2.0
    yy, xx = np.ogrid[:ph, :pw]
    dist = np.sqrt(((yy - cy) / max(cy, 1.0)) ** 2 + ((xx - cx) / max(cx, 1.0)) ** 2)

    non_dc = dist >= (2.0 / max(min(ph, pw), 2))
    hf_mask = dist >= _HF_RADIUS_FRAC
    total_power = float(power[non_dc].sum()) if np.any(non_dc) else 0.0
    hf_ratio = float(power[hf_mask].sum() / total_power) if total_power > 1e-9 else 0.0

    log_mag = np.log1p(mag)
    return hf_ratio, log_mag


def _extract_unusual_regions(
    z_map: np.ndarray,
    local_std: np.ndarray,
    median_std: float,
    mask: np.ndarray,
    h: int,
    w: int,
    min_area_ratio: float,
) -> list[dict[str, Any]]:
    min_px = max(32, int(round(min_area_ratio * h * w)))
    mask_u8 = (mask.astype(np.uint8)) * 255
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

    regions: list[dict[str, Any]] = []
    total_px = float(max(h * w, 1))
    for lid in range(1, num_lbl):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        x1 = int(stats[lid, cv2.CC_STAT_LEFT])
        y1 = int(stats[lid, cv2.CC_STAT_TOP])
        x2 = x1 + int(stats[lid, cv2.CC_STAT_WIDTH])
        y2 = y1 + int(stats[lid, cv2.CC_STAT_HEIGHT])
        comp = labels == lid
        mean_z = float(np.abs(z_map[comp]).mean())
        mean_std = float(local_std[comp].mean())
        delta_std = mean_std - median_std
        ratio = mean_std / max(median_std, 0.25)
        regions.append(
            {
                "x_min": x1,
                "y_min": y1,
                "x_max": x2,
                "y_max": y2,
                "area_pixels": area,
                "area_ratio": round(area / total_px, 6),
                "mean_abs_z": round(mean_z, 3),
                "mean_local_std": round(mean_std, 4),
                "delta_std": round(delta_std, 4),
                "noise_ratio": round(ratio, 3),
            }
        )

    regions.sort(key=lambda r: (r["mean_abs_z"], r["area_ratio"]), reverse=True)
    return regions[:5]


def analyze_noise(image_path: Path, analysis_id: str, outputs_dir: Path) -> ForensicFinding:
    """Analyze high-frequency noise residuals, edge-masked local noise variance, and FFT traits.

    Independent traditional signal-processing module (not PRNU and not TruFor Noiseprint++).
    Never classifies an image as manipulated on its own.
    """
    out_dir = outputs_dir / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)

    noise_rel = f"{analysis_id}/noise.png"
    residual_rel = f"{analysis_id}/noise_residual.png"
    variance_rel = f"{analysis_id}/local_noise_variance.png"
    inconsistency_rel = f"{analysis_id}/noise_inconsistency_map.png"
    frequency_rel = f"{analysis_id}/frequency_analysis.png"

    orientation = get_exif_orientation(image_path)
    # Decode stored pixels without auto-rotation so the JPEG 8x8 grid is not disturbed.
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("OpenCV failed to decode image for noise analysis.")

    gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)
    h, w = gray.shape

    # 1. High-frequency noise residual extraction (stored HxW, then oriented for display)
    residual = cv2.filter2D(gray, cv2.CV_32F, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REFLECT_101)
    abs_residual = np.abs(residual)

    # Visualization normalized separately from raw measurements; floor avoids blowing up flat images.
    res_vis_scale = max(float(np.percentile(abs_residual, 99.0)), 2.0)
    _write_gray_vis(outputs_dir / residual_rel, abs_residual, res_vis_scale, orientation)
    _write_gray_vis(outputs_dir / noise_rel, abs_residual, res_vis_scale, orientation)

    # 2. Edge- & saturation-masked sliding-window local noise variance
    # Compute Sobel gradients on a smoothed image so high-variance noise patches are NOT
    # misclassified as structural edges, then dilate by 1 px to suppress 3x3 filter edge skirts.
    gray_smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(gray_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    del gray_smooth, gx, gy
    edge_thresh = max(float(np.percentile(grad, 85.0)), 18.0)
    edge_mask_u8 = (grad > edge_thresh).astype(np.uint8)
    del grad
    edge_mask_u8 = cv2.dilate(edge_mask_u8, np.ones((3, 3), dtype=np.uint8), iterations=1)
    edge_mask = edge_mask_u8 > 0
    del edge_mask_u8
    sat_mask = (gray_u8 <= 2) | (gray_u8 >= 253)
    valid_mask = (~edge_mask) & (~sat_mask)
    edge_excluded_ratio = float(edge_mask.mean())
    del edge_mask, sat_mask

    win = _odd_window_size(h, w)
    valid_f = valid_mask.astype(np.float32)
    ksize = (win, win)
    w_sum = cv2.boxFilter(valid_f, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_REFLECT_101)
    r_sum = cv2.boxFilter(residual * valid_f, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_REFLECT_101)
    r2_sum = cv2.boxFilter(
        (residual * residual) * valid_f, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_REFLECT_101
    )
    del valid_f, residual

    min_valid = np.float32(max(16.0, 0.25 * float(win * win)))
    win_valid = w_sum >= min_valid
    safe_w = np.maximum(w_sum, np.float32(1.0))
    del w_sum
    local_mean = r_sum / safe_w
    del r_sum
    local_var = (r2_sum / safe_w) - (local_mean * local_mean)
    del r2_sum, safe_w, local_mean
    np.maximum(local_var, np.float32(0.0), out=local_var)
    local_var[~win_valid] = np.float32(0.0)
    local_std = np.sqrt(local_var, out=local_var)

    valid_coverage = float(win_valid.mean())
    if np.any(valid_mask):
        global_sigma = float(1.4826 * np.median(abs_residual[valid_mask]))
    else:
        global_sigma = float(1.4826 * np.median(abs_residual))
    del valid_mask

    # 3. Noise inconsistency mapping using robust median / IQR scaling (separately normalized visual)
    if np.any(win_valid):
        valid_stds = local_std[win_valid]
        median_local_std = float(np.median(valid_stds))
        q25, q75 = np.percentile(valid_stds, [25.0, 75.0])
        iqr_std = float(q75 - q25)
        # Floor at 0.35 grey levels so ultra-clean/flat images do not explode z-scores on quantization noise.
        scale_iqr = np.float32(max(0.7413 * iqr_std, 0.35))
        med_f32 = np.float32(median_local_std)
        z_map = np.zeros_like(local_std, dtype=np.float32)
        z_map[win_valid] = (local_std[win_valid] - med_f32) / scale_iqr
        abs_z = np.abs(z_map)
        inconsistency_p95 = float(np.percentile(abs_z[win_valid], 95.0))
        inconsistency_max = float(abs_z[win_valid].max())
        var_vis_scale = max(float(np.percentile(valid_stds, 98.0)), 2.0)
        del valid_stds
    else:
        median_local_std = 0.0
        iqr_std = 0.0
        z_map = np.zeros_like(local_std, dtype=np.float32)
        abs_z = z_map
        inconsistency_p95 = 0.0
        inconsistency_max = 0.0
        var_vis_scale = 2.0

    # Fill invalid/edge visual cells with baseline median so masked boundaries don't render as fake holes.
    vis_std = np.where(win_valid, local_std, np.float32(median_local_std))
    _write_color_vis(outputs_dir / variance_rel, vis_std, var_vis_scale, cv2.COLORMAP_VIRIDIS, orientation)
    del vis_std
    # Fixed z=6.0 ceiling keeps uniform photos genuinely dark instead of auto-stretching small noise.
    _write_color_vis(outputs_dir / inconsistency_rel, abs_z, 6.0, cv2.COLORMAP_MAGMA, orientation)

    # Identify statistically unusual non-edge regions with practical grey-level separation
    abs_delta = np.abs(local_std - median_local_std)
    low_mask = win_valid & (abs_z >= _ROBUST_Z_WARN) & (abs_delta >= max(1.0, 0.45 * max(median_local_std, 1.0)))
    med_mask = win_valid & (abs_z >= _ROBUST_Z_MED) & (abs_delta >= max(1.5, 0.60 * max(median_local_std, 1.0)))
    unusual_area_ratio = float(low_mask.mean()) if np.any(win_valid) else 0.0

    med_regions = _extract_unusual_regions(z_map, local_std, median_local_std, med_mask, h, w, _MIN_REGION_AREA_MED)
    low_regions = _extract_unusual_regions(z_map, local_std, median_local_std, low_mask, h, w, _MIN_REGION_AREA_LOW)

    # 4. Frequency-domain analysis (Hann-windowed 2D FFT global + 4x4 textured-block consistency)
    fft_scale = min(1.0, _FFT_MAX_SIDE / float(max(h, w)))
    if fft_scale < 1.0:
        fw, fh = max(16, int(round(w * fft_scale))), max(16, int(round(h * fft_scale)))
        fft_gray = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)
    else:
        fft_gray = gray

    hf_energy_ratio, log_mag = _fft_high_freq_ratio(fft_gray)
    spec_vis = cv2.resize(log_mag, (w, h), interpolation=cv2.INTER_LINEAR) if log_mag.shape != (h, w) else log_mag
    spec_max = max(float(np.percentile(spec_vis, 99.9)), 1.0)
    _write_color_vis(outputs_dir / frequency_rel, spec_vis, spec_max, cv2.COLORMAP_INFERNO, orientation)

    # 4x4 regional HF ratios (skip near-flat blocks so sky/walls don't skew variation)
    regional_hf_ratios: list[float] = []
    bh_f, bw_f = max(h // 4, 1), max(w // 4, 1)
    for r in range(4):
        for c in range(4):
            y0, y1 = r * bh_f, h if r == 3 else (r + 1) * bh_f
            x0, x1 = c * bw_f, w if c == 3 else (c + 1) * bw_f
            patch = gray[y0:y1, x0:x1]
            if patch.size >= 64 and float(patch.std()) >= 3.0:
                ratio_b, _ = _fft_high_freq_ratio(patch)
                if ratio_b > 0.0:
                    regional_hf_ratios.append(ratio_b)

    regional_hf_cv = (
        float(np.std(regional_hf_ratios) / max(float(np.mean(regional_hf_ratios)), 1e-6))
        if len(regional_hf_ratios) >= 4
        else 0.0
    )

    # Backward-compatible legacy 4x4 residual metrics
    block_stds: list[float] = []
    for r in range(4):
        for c in range(4):
            y0, y1 = r * bh_f, h if r == 3 else (r + 1) * bh_f
            x0, x1 = c * bw_f, w if c == 3 else (c + 1) * bw_f
            patch = abs_residual[y0:y1, x0:x1]
            if patch.size > 0:
                block_stds.append(float(patch.std()))
    mean_block_std = float(np.mean(block_stds)) if block_stds else 0.0
    cv_blocks = float(np.std(block_stds) / max(mean_block_std, 1e-6)) if block_stds else 0.0
    laplacian_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())

    # 5. Texture- and flatness-aware severity classification (never a standalone manipulation verdict)
    is_low_power = valid_coverage < _MIN_NOISE_COVERAGE or global_sigma < 0.25
    is_bimodal_scene = unusual_area_ratio > _MAX_UNUSUAL_AREA_FOR_LOCAL_EDIT
    flagged_regions: list[dict[str, Any]] = []

    if is_low_power:
        severity = SeverityLevel.info
        interp = (
            "Image is predominantly flat, saturated, or heavily smoothed; local noise comparison has low statistical power."
        )
    elif med_regions and not is_bimodal_scene:
        severity = SeverityLevel.medium
        flagged_regions = med_regions
        top = med_regions[0]
        interp = (
            f"Edge-masked sliding-window analysis identified {len(med_regions)} localized region(s) with distinct "
            f"noise level (largest mean |z|={top['mean_abs_z']:.2f}, local_std={top['mean_local_std']:.2f} vs "
            f"baseline {median_local_std:.2f}). This may reflect localized editing, heavy smoothing, denoising, "
            "or texture/depth-of-field variation and is not standalone proof of manipulation."
        )
    elif low_regions and not is_bimodal_scene:
        severity = SeverityLevel.low
        flagged_regions = low_regions
        top = low_regions[0]
        interp = (
            f"Mild localized noise variation observed in {len(low_regions)} non-edge region(s) "
            f"(mean |z|={top['mean_abs_z']:.2f}, area={top['area_ratio'] * 100:.2f}%); "
            "often caused by scene texture, bokeh, or compression."
        )
    elif is_bimodal_scene:
        severity = SeverityLevel.info
        interp = (
            f"Broad noise-variance spread covers {unusual_area_ratio * 100:.1f}% of valid pixels, consistent with "
            "mixed natural scene textures, background blur, or heavy global compression rather than a localized patch."
        )
    else:
        severity = SeverityLevel.info
        interp = "Edge-masked local noise variance and high-frequency distribution appear broadly consistent."

    # Rotate extracted region boxes into display orientation so they match saved maps.
    if orientation != 1:
        for reg in flagged_regions:
            nx1, ny1, nx2, ny2 = orient_bbox(
                int(reg["x_min"]),
                int(reg["y_min"]),
                int(reg["x_max"]),
                int(reg["y_max"]),
                w,
                h,
                orientation,
            )
            reg["x_min"], reg["y_min"], reg["x_max"], reg["y_max"] = nx1, ny1, nx2, ny2

    noise_artifacts = {
        "noise": noise_rel,
        "noise_residual": residual_rel,
        "local_noise_variance": variance_rel,
        "noise_inconsistency_map": inconsistency_rel,
        "frequency_analysis": frequency_rel,
    }

    return ForensicFinding(
        module="noise",
        indicator_name="Spatial Noise Residual & Frequency Analysis",
        observed_result=(
            f"global_sigma={global_sigma:.2f}, median_local_std={median_local_std:.2f}, "
            f"unusual_area={unusual_area_ratio * 100:.2f}%, regions={len(flagged_regions)}, "
            f"hf_ratio={hf_energy_ratio:.3f}, regional_hf_cv={regional_hf_cv:.2f}, "
            f"mean_block_std={mean_block_std:.2f}, block_cv={cv_blocks:.2f}"
        ),
        interpretation=interp,
        severity=severity,
        limitations=(
            "Traditional signal-processing noise analysis (not PRNU camera fingerprint verification and independent "
            "of TruFor's learned Noiseprint++ stream). Natural textures, portrait depth-of-field, denoising/beauty "
            "filters, resizing, and JPEG recompression can legitimately change local noise variance; noise "
            "inconsistency alone never proves manipulation."
        ),
        artifact_path=noise_rel,
        details={
            "method": "immerkaer_3x3_edge_masked_sliding_window_and_hann_fft",
            "window_size": win,
            "global_noise_sigma": round(global_sigma, 4),
            "median_local_std": round(median_local_std, 4),
            "iqr_local_std": round(iqr_std, 4),
            "inconsistency_p95_abs_z": round(inconsistency_p95, 3),
            "inconsistency_max_abs_z": round(inconsistency_max, 3),
            "unusual_area_ratio": round(unusual_area_ratio, 6),
            "edge_excluded_ratio": round(edge_excluded_ratio, 4),
            "valid_coverage_ratio": round(valid_coverage, 4),
            "low_statistical_power": is_low_power,
            "bimodal_scene_detected": is_bimodal_scene,
            "unusual_regions": flagged_regions,
            "hf_energy_ratio": round(hf_energy_ratio, 4),
            "regional_hf_cv": round(regional_hf_cv, 4),
            "active_fft_blocks": len(regional_hf_ratios),
            "mean_block_std": round(mean_block_std, 4),
            "block_coefficient_of_variation": round(cv_blocks, 4),
            "laplacian_variance": round(laplacian_var, 2),
            "artifacts": noise_artifacts,
        },
    )
