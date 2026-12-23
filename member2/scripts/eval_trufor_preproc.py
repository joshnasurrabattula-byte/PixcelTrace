"""Standalone TruFor preprocessing comparison & evaluation script.

Compares three inference preprocessing modes WITHOUT modifying production code:
  (a) current:            EXIF-transposed RGB, bilinear max_side (768 CPU / 1024 CUDA) + floor-to-16, / 255.0
  (b) div256_reflect_pad: EXIF-transposed RGB, bilinear max_side (no floor-to-16), reflect-pad bottom/right to 16, / 256.0
  (c) native_div256:      Official data_core.py style — Image.open().convert("RGB"), no resize/pad/EXIF, / 256.0
                          (guarded by --max-native-pixels and SegFormer-B2 attention-RAM estimate + OOM catch)

Reports image-level ROC-AUC (tie-aware Mann-Whitney U, no sklearn needed), FPR, FNR,
pixel F1/IoU (and official TruFor border-ignored F1 when GT masks are provided), runtime,
and peak memory (OS PeakWorkingSetSize, tracemalloc peak, and CUDA peak when applicable).
Use --isolate-variants to run each mode in a fresh subprocess for isolated peak RSS.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.evaluation import compute_binary_confusion_matrix, compute_localization_metrics_single
from member2.src.inference import TruForDetector
from member2.src.preprocessing import (
    align_map_to_size,
    image_to_tensor,
    load_and_validate_image,
    load_ground_truth_mask,
    resize_for_inference,
)

VARIANTS = ("current", "div256_reflect_pad", "native_div256")
DEFAULT_OFFICIAL_DIR = REPO_ROOT / "member2" / "model" / "TruFor_repo" / "test_docker" / "images"


# ---------- Memory helpers (stdlib + OS API, zero extra dependencies) ----------

class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_rss_and_peak_mb() -> Tuple[Optional[float], Optional[float]]:
    """Return (current_rss_mb, process_peak_rss_mb)."""
    if sys.platform == "win32":
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024.0 ** 2), counters.PeakWorkingSetSize / (1024.0 ** 2)
        return None, None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / (1024.0 ** 2) if sys.platform == "darwin" else peak / 1024.0
        return None, peak_mb
    except Exception:
        return None, None


def get_available_ram_mb() -> Optional[float]:
    if sys.platform == "win32":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullAvailPhys / (1024.0 ** 2)
        return None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def estimate_stage1_attn_mb(height: int, width: int) -> float:
    """Estimate float32 RAM (MB) for TruFor stage-1 attention + softmax (sr_ratio=8, head=1)."""
    # PatchEmbed1: k=7,s=4,p=3 -> floor((n-1)/4)+1; Attention.sr: k=8,s=8,p=0 -> floor(h1/8)
    h1 = (height - 1) // 4 + 1
    w1 = (width - 1) // 4 + 1
    n_tok = h1 * w1
    n_sr = max(1, h1 // 8) * max(1, w1 // 8)
    # 2 tensors of float32 (attn + softmax output)
    return (8.0 * n_tok * n_sr) / (1024.0 ** 2)


# ---------- Metrics (exact without sklearn) ----------

def compute_roc_auc(y_true: Sequence[int], y_scores: Sequence[float]) -> Optional[float]:
    """Exact tie-aware Mann-Whitney U ROC-AUC. Returns None if <2 classes present."""
    pairs = [(float(s), int(y)) for s, y in zip(y_scores, y_true) if math.isfinite(float(s))]
    pos = sum(1 for _, y in pairs if y == 1)
    neg = sum(1 for _, y in pairs if y == 0)
    if pos == 0 or neg == 0:
        return None
    pairs.sort(key=lambda t: t[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank for ties
        pos_in_tie = sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        rank_sum_pos += avg_rank * pos_in_tie
        i = j + 1
    auc = (rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)
    return round(float(auc), 6)


def compute_official_border_ignored_f1(prob_map: np.ndarray, gt_mask: np.ndarray, th: float = 0.5) -> Optional[float]:
    """Match official TruFor metrics.py (erode=15, dilate=11 border exclusion, max(F1, F1_inv))."""
    try:
        from scipy.ndimage import maximum_filter, minimum_filter
    except ImportError:
        return None
    gt = (np.asarray(gt_mask) > 0).astype(np.uint8)
    gt1 = minimum_filter(gt, 15)
    gt0 = np.logical_not(maximum_filter(gt, 11))
    valid = (gt0 + gt1) > 0
    if not np.any(valid):
        return None
    pred = (np.asarray(prob_map) > th).astype(np.uint8)[valid]
    g = gt[valid]
    tp = float(np.sum((g == 1) & (pred == 1)))
    fn = float(np.sum((g == 1) & (pred == 0)))
    fp = float(np.sum((g == 0) & (pred == 1)))
    tn = float(np.sum((g == 0) & (pred == 0)))
    f1 = (2.0 * tp) / max(2.0 * tp + fn + fp, 1e-32)
    f1_inv = (2.0 * tn) / max(2.0 * tn + fp + fn, 1e-32)
    return round(float(max(f1, f1_inv)), 6)


# ---------- Preprocessing variants ----------

def _to_div256_tensor(arr_rgb: np.ndarray, device):
    import torch

    f = np.asarray(arr_rgb, dtype=np.float32) / 256.0
    return torch.from_numpy(f).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def _reflect_pad_to_divisor(arr_rgb: np.ndarray, divisor: int = 16) -> Tuple[np.ndarray, int, int]:
    h, w = arr_rgb.shape[:2]
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    if pad_h == 0 and pad_w == 0:
        return arr_rgb, 0, 0
    mode = "reflect" if (h > pad_h and w > pad_w) else "edge"
    padded = np.pad(arr_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    return padded, pad_h, pad_w


def _forward_tensor(detector: TruForDetector, tensor) -> Tuple[float, np.ndarray]:
    import torch
    from torch.nn import functional as F

    with torch.no_grad():
        pred, _conf, det, _npp = detector._model(tensor)
        prob_map = F.softmax(torch.squeeze(pred, 0), dim=0)[1].detach().cpu().numpy().astype(np.float32)
        if det is not None:
            score = float(torch.sigmoid(det).item())
        else:
            score = float(np.percentile(prob_map, 99.5))
    return float(np.clip(score, 0.0, 1.0)), prob_map


def run_one_image(
    detector: TruForDetector,
    sample: Dict[str, Any],
    variant: str,
    max_native_pixels: int,
    max_native_attn_mb: float,
    avail_ram_budget_mb: Optional[float],
    mask_threshold: float,
) -> Dict[str, Any]:
    path = Path(sample["path"])
    label = int(sample["label"])
    rec: Dict[str, Any] = {
        "name": path.name,
        "path": str(path),
        "label": label,
        "status": "ok",
        "variant": variant,
    }
    device = detector._device
    assert device is not None
    side_limit = detector.max_inference_side if device.type == "cuda" else detector.cpu_max_inference_side

    t0 = time.perf_counter()
    try:
        if variant == "current":
            loaded = load_and_validate_image(path)
            orig_w, orig_h = loaded.original_width, loaded.original_height
            proc_img, was_resized = resize_for_inference(loaded.image, max_side=side_limit, divisor=16)
            tensor = image_to_tensor(proc_img).to(device)
            inf_w, inf_h = proc_img.size
            pad_h = pad_w = 0
            score, pred_map = _forward_tensor(detector, tensor)
            aligned = align_map_to_size(pred_map, target_width=orig_w, target_height=orig_h)

        elif variant == "div256_reflect_pad":
            loaded = load_and_validate_image(path)
            orig_w, orig_h = loaded.original_width, loaded.original_height
            proc_img, was_resized = resize_for_inference(loaded.image, max_side=side_limit, divisor=1)
            arr = np.asarray(proc_img, dtype=np.uint8)
            h_res, w_res = arr.shape[:2]
            padded, pad_h, pad_w = _reflect_pad_to_divisor(arr, divisor=16)
            inf_h, inf_w = padded.shape[:2]
            tensor = _to_div256_tensor(padded, device)
            score, pred_map = _forward_tensor(detector, tensor)
            cropped = pred_map[:h_res, :w_res]
            aligned = align_map_to_size(cropped, target_width=orig_w, target_height=orig_h)

        elif variant == "native_div256":
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                orig_w, orig_h = rgb.size
                pixels = orig_w * orig_h
                est_attn_mb = estimate_stage1_attn_mb(orig_h, orig_w)
                rec["orig_size"] = [orig_w, orig_h]
                rec["est_stage1_attn_mb"] = round(est_attn_mb, 1)
                if pixels > max_native_pixels:
                    rec["status"] = "skipped_size_limit"
                    rec["reason"] = f"pixels={pixels} > max_native_pixels={max_native_pixels}"
                    return rec
                ram_limit = max_native_attn_mb
                if device.type == "cpu" and avail_ram_budget_mb is not None:
                    ram_limit = min(ram_limit, avail_ram_budget_mb)
                if device.type == "cpu" and est_attn_mb > ram_limit:
                    rec["status"] = "skipped_size_limit"
                    rec["reason"] = f"est_stage1_attn_mb={est_attn_mb:.1f} > limit={ram_limit:.1f}"
                    return rec
                arr = np.asarray(rgb, dtype=np.uint8)
            was_resized = False
            inf_w, inf_h = orig_w, orig_h
            pad_h = pad_w = 0
            tensor = _to_div256_tensor(arr, device)
            score, pred_map = _forward_tensor(detector, tensor)
            aligned = align_map_to_size(pred_map, target_width=orig_w, target_height=orig_h)
        else:
            raise ValueError(f"Unknown variant: {variant}")
    except (MemoryError, RuntimeError) as exc:
        if isinstance(exc, MemoryError) or "memory" in str(exc).lower() or "alloc" in str(exc).lower():
            rec["status"] = "skipped_oom"
            rec["reason"] = str(exc)
            return rec
        raise

    infer_ms = (time.perf_counter() - t0) * 1000.0
    rss_now, peak_rss = get_rss_and_peak_mb()
    rec.update(
        {
            "orig_size": [orig_w, orig_h],
            "inference_size": [inf_w, inf_h],
            "pad_hw": [pad_h, pad_w],
            "was_resized": bool(was_resized),
            "score": round(score, 6),
            "prob_min": round(float(aligned.min()), 6),
            "prob_max": round(float(aligned.max()), 6),
            "prob_mean": round(float(aligned.mean()), 6),
            "infer_ms": round(infer_ms, 1),
            "rss_after_mb": round(rss_now, 1) if rss_now is not None else None,
            "process_peak_rss_mb": round(peak_rss, 1) if peak_rss is not None else None,
        }
    )

    mask_path = sample.get("mask_path")
    if label == 1 and mask_path:
        gt = load_ground_truth_mask(mask_path, target_width=orig_w, target_height=orig_h)
        if sample.get("inverted_mask"):
            gt = (1 - gt).astype(np.uint8)
        pred_mask = (aligned >= mask_threshold).astype(np.uint8)
        loc = compute_localization_metrics_single(gt, pred_mask)
        rec["pixel_f1"] = loc["dice"]
        rec["pixel_iou"] = loc["iou"]
        rec["official_f1_border_ignored"] = compute_official_border_ignored_f1(aligned, gt, th=mask_threshold)
    return rec


# ---------- Sample loading ----------

def load_samples(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.manifest:
        p = Path(args.manifest)
        if p.suffix.lower() == ".json":
            rows = json.loads(p.read_text(encoding="utf-8"))
            return [
                {
                    "path": str(r["path"] if "path" in r else r["image_path"]),
                    "label": int(r["label"]),
                    "mask_path": r.get("mask_path"),
                    "inverted_mask": bool(r.get("inverted_mask", False)),
                }
                for r in rows
            ]
        samples: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                samples.append(
                    {
                        "path": row.get("path") or row["image_path"],
                        "label": int(row["label"]),
                        "mask_path": row.get("mask_path") or None,
                        "inverted_mask": str(row.get("inverted_mask", "")).lower() in {"1", "true", "yes"},
                    }
                )
        return samples

    # Default: the 4 official GRIP-UNINA samples shipped with TruFor (no GT masks included)
    return [
        {"path": str(DEFAULT_OFFICIAL_DIR / "pristine1.jpg"), "label": 0, "mask_path": None},
        {"path": str(DEFAULT_OFFICIAL_DIR / "pristine2.jpg"), "label": 0, "mask_path": None},
        {"path": str(DEFAULT_OFFICIAL_DIR / "tampered1.png"), "label": 1, "mask_path": None},
        {"path": str(DEFAULT_OFFICIAL_DIR / "tampered2.png"), "label": 1, "mask_path": None},
    ]


# ---------- Variant evaluation ----------

def evaluate_variant(variant: str, samples: List[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    tracemalloc.start()
    detector = TruForDetector(device=args.device)
    t_load = time.perf_counter()
    detector.load()
    load_ms = (time.perf_counter() - t_load) * 1000.0
    device = detector._device
    assert device is not None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    avail_mb = get_available_ram_mb()
    # Keep at least half of currently free physical RAM untouched on CPU
    avail_budget_mb = (avail_mb * 0.5) if avail_mb is not None else None

    results: List[Dict[str, Any]] = []
    for s in samples:
        results.append(
            run_one_image(
                detector=detector,
                sample=s,
                variant=variant,
                max_native_pixels=args.max_native_pixels,
                max_native_attn_mb=args.max_native_attn_mb,
                avail_ram_budget_mb=avail_budget_mb,
                mask_threshold=args.mask_threshold,
            )
        )

    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_end, peak_rss = get_rss_and_peak_mb()
    cuda_peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
        if device.type == "cuda"
        else None
    )

    ok_rows = [r for r in results if r["status"] == "ok"]
    skipped = [r for r in results if r["status"] != "ok"]
    y_true = [r["label"] for r in ok_rows]
    y_scores = [r["score"] for r in ok_rows]
    y_pred = [1 if s >= args.threshold else 0 for s in y_scores]
    cm = compute_binary_confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    fpr = round(fp / (fp + tn), 6) if (fp + tn) > 0 else None
    fnr = round(fn / (fn + tp), 6) if (fn + tp) > 0 else None
    auc = compute_roc_auc(y_true, y_scores)

    f1s = [r["pixel_f1"] for r in ok_rows if "pixel_f1" in r]
    ious = [r["pixel_iou"] for r in ok_rows if "pixel_iou" in r]
    off_f1s = [r["official_f1_border_ignored"] for r in ok_rows if r.get("official_f1_border_ignored") is not None]
    times = [r["infer_ms"] for r in ok_rows]

    return {
        "variant": variant,
        "device": str(device),
        "weights_path": str(detector.weights_path),
        "load_ms": round(load_ms, 1),
        "evaluated": len(ok_rows),
        "skipped": len(skipped),
        "threshold": args.threshold,
        "mask_threshold": args.mask_threshold,
        "auc": auc,
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "pixel_f1_mean": round(float(np.mean(f1s)), 6) if f1s else None,
        "pixel_iou_mean": round(float(np.mean(ious)), 6) if ious else None,
        "official_f1_border_ignored_mean": round(float(np.mean(off_f1s)), 6) if off_f1s else None,
        "masked_samples": len(f1s),
        "total_infer_ms": round(float(sum(times)), 1),
        "mean_infer_ms": round(float(np.mean(times)), 1) if times else None,
        "process_peak_rss_mb": round(peak_rss, 1) if peak_rss is not None else None,
        "rss_end_mb": round(rss_end, 1) if rss_end is not None else None,
        "tracemalloc_peak_mb": round(tm_peak / (1024.0 ** 2), 2),
        "cuda_peak_mb": cuda_peak_mb,
        "avail_ram_start_mb": round(avail_mb, 1) if avail_mb is not None else None,
        "samples": results,
    }


def _print_summary(reports: List[Dict[str, Any]]) -> None:
    header = (
        f"{'Variant':<20} | {'Eval/Skip':>9} | {'AUC':>6} | {'FPR':>6} | {'FNR':>6} | "
        f"{'PxF1':>6} | {'PxIoU':>6} | {'MeanMs':>8} | {'PeakRSS':>9} | {'TmPeak':>8}"
    )
    print(header)
    print("-" * len(header))
    for rep in reports:
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "N/A"
        rss = f"{rep['process_peak_rss_mb']:.1f}MB" if rep["process_peak_rss_mb"] is not None else "N/A"
        mean_ms = f"{rep['mean_infer_ms']:.1f}" if rep["mean_infer_ms"] is not None else "N/A"
        print(
            f"{rep['variant']:<20} | {rep['evaluated']}/{rep['skipped']:>7} | {fmt(rep['auc']):>6} | "
            f"{fmt(rep['fpr']):>6} | {fmt(rep['fnr']):>6} | {fmt(rep['pixel_f1_mean']):>6} | "
            f"{fmt(rep['pixel_iou_mean']):>6} | {mean_ms:>8} | {rss:>9} | {rep['tracemalloc_peak_mb']:>6.2f}MB"
        )
    print("\nPer-image details:")
    for rep in reports:
        print(f"  [{rep['variant']}] load={rep['load_ms']}ms avail_ram_start={rep['avail_ram_start_mb']}MB")
        for s in rep["samples"]:
            if s["status"] != "ok":
                print(
                    f"    - {s['name']:<16} label={s['label']} {s['status']} ({s.get('reason','')}) "
                    f"orig={s.get('orig_size')}"
                )
            else:
                print(
                    f"    - {s['name']:<16} label={s['label']} score={s['score']:.6f} "
                    f"orig={s['orig_size']} inf={s['inference_size']} pad={s['pad_hw']} "
                    f"t={s['infer_ms']:.1f}ms"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate TruFor preprocessing variants without modifying production.")
    parser.add_argument("--manifest", type=str, default=None, help="JSON or CSV manifest (path,label[,mask_path]).")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda:0).")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-native-pixels", type=int, default=1_048_576, help="Safe pixel cap for native_div256.")
    parser.add_argument(
        "--max-native-attn-mb",
        type=float,
        default=512.0,
        help="Safe estimated stage-1 attention tensor cap (MB) for native_div256 on CPU.",
    )
    parser.add_argument(
        "--isolate-variants",
        action="store_true",
        help="Run each variant in its own subprocess so process PeakRSS is isolated per variant.",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to write full JSON results.")
    args = parser.parse_args()

    if args.isolate_variants and len(args.variants) > 1:
        reports: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for v in args.variants:
                tmp_out = Path(tmp_dir) / f"{v}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--variants",
                    v,
                    "--device",
                    args.device,
                    "--threshold",
                    str(args.threshold),
                    "--mask-threshold",
                    str(args.mask_threshold),
                    "--max-native-pixels",
                    str(args.max_native_pixels),
                    "--max-native-attn-mb",
                    str(args.max_native_attn_mb),
                    "--output-json",
                    str(tmp_out),
                ]
                if args.manifest:
                    cmd.extend(["--manifest", args.manifest])
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(f"Variant {v} failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
                data = json.loads(tmp_out.read_text(encoding="utf-8"))
                reports.extend(data["variants"])
        _print_summary(reports)
        if args.output_json:
            Path(args.output_json).write_text(json.dumps({"variants": reports}, indent=2), encoding="utf-8")
        return 0

    samples = load_samples(args)
    reports = [evaluate_variant(v, samples, args) for v in args.variants]
    _print_summary(reports)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps({"variants": reports}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
