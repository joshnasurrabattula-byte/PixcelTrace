from pathlib import Path
import sys
from typing import Any, Optional
from app.core.config import REPO_ROOT
from app.core.logging import get_logger
from app.core.security import resolve_safe_path
from app.detectors.base import BaseDetector
from app.models.schemas import ModelOutput

logger = get_logger(__name__)


def _ensure_repo_root() -> None:
    root_str = str(REPO_ROOT.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


class ManipulationDetector(BaseDetector):
    """Adapter for Member 2's image manipulation detection & localization model (TruFor / custom)."""

    task = "manipulation"
    model_name = "pixeltrace_manipulation_detector"
    model_version = "trufor-1.0.0"
    expected_files = ["trufor.pth.tar", "model.pt", "model.pth", "manipulation.pth", "model.onnx"]

    def __init__(self, weights_dir: Path, outputs_dir: Path, device: str = "auto") -> None:
        super().__init__(weights_dir=weights_dir, outputs_dir=outputs_dir, device=device)
        self._member2_adapter: Optional[Any] = None
        self._member2_checked = False

    def _get_member2_adapter(self) -> Optional[Any]:
        if self._member2_checked:
            return self._member2_adapter
        with self._lock:
            if self._member2_checked:
                return self._member2_adapter
            try:
                _ensure_repo_root()
                from member2.src.inference import ManipulationDetectorAdapter, get_detector

                detector = get_detector(device=self.device)
                self._member2_adapter = ManipulationDetectorAdapter(
                    outputs_dir=self.outputs_dir,
                    detector=detector,
                )
                self.model_name = getattr(self._member2_adapter, "model_name", self.model_name)
                self.model_version = getattr(self._member2_adapter, "model_version", self.model_version)
            except Exception:
                self._member2_adapter = None
            finally:
                self._member2_checked = True
            return self._member2_adapter

    def is_available(self) -> bool:
        if super().is_available():
            return True
        adapter = self._get_member2_adapter()
        if adapter is None:
            return False
        try:
            return bool(adapter.is_available())
        except Exception:
            return False

    def _to_relative_output(self, raw_path: Optional[str]) -> Optional[str]:
        if not raw_path:
            return None
        base = self.outputs_dir.resolve()
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = (base / candidate).resolve()
        else:
            candidate = candidate.resolve()
        rel = candidate.relative_to(base).as_posix()
        resolve_safe_path(self.outputs_dir, rel)
        return rel

    def _recover_prob_from_jet(self, heatmap_bgr) -> Any:
        """Invert OpenCV COLORMAP_JET BGR image back to a [0.0, 1.0] float32 probability map."""
        import cv2
        import numpy as np

        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, :].astype(np.int32)
        h, w = heatmap_bgr.shape[:2]
        # Downsample LUT lookup slightly only if image is very large (>1.5 MP) for speed.
        scale = 1.0
        work = heatmap_bgr
        if h * w > 1_500_000:
            scale = (1_500_000 / float(h * w)) ** 0.5
            work = cv2.resize(heatmap_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        flat = work.reshape(-1, 3).astype(np.int32)
        # Nearest-neighbor LUT match in chunks to keep peak memory small.
        out = np.empty(flat.shape[0], dtype=np.uint8)
        chunk = 50_000
        for s in range(0, flat.shape[0], chunk):
            e = min(s + chunk, flat.shape[0])
            diffs = flat[s:e, None, :] - lut[None, :, :]
            out[s:e] = np.argmin(np.sum(diffs * diffs, axis=2), axis=1).astype(np.uint8)

        prob = (out.reshape(work.shape[:2]).astype(np.float32)) / 255.0
        if scale < 1.0:
            prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(prob, 0.0, 1.0)

    def _render_highlight_image(
        self,
        image_path: Path,
        mask_rel: Optional[str],
        heatmap_rel: Optional[str],
        regions: list[dict[str, Any]],
        analysis_id: str,
        raw_prob_map: Optional[Any] = None,
    ) -> Optional[str]:
        """Render multi-tier probability contours, peak hotspots, and legend strictly from real TruFor outputs."""
        if not mask_rel:
            return None
        try:
            import cv2
            import numpy as np
            from PIL import Image, ImageOps

            mask_path = resolve_safe_path(self.outputs_dir, mask_rel)
            if not mask_path.is_file():
                return None

            with Image.open(image_path) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return None
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # Prefer the exact float32 probability map from TruFor; only fall back to JET inversion
            # if a legacy adapter did not return raw maps.
            prob_map = None
            if raw_prob_map is not None:
                arr = np.asarray(raw_prob_map, dtype=np.float32)
                if arr.ndim == 2:
                    if arr.shape[:2] != (h, w):
                        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
                    prob_map = np.clip(arr, 0.0, 1.0)
            if prob_map is None and heatmap_rel:
                hm_path = resolve_safe_path(self.outputs_dir, heatmap_rel)
                if hm_path.is_file():
                    hm_bgr = cv2.imread(str(hm_path), cv2.IMREAD_COLOR)
                    if hm_bgr is not None:
                        if hm_bgr.shape[:2] != (h, w):
                            hm_bgr = cv2.resize(hm_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                        prob_map = self._recover_prob_from_jet(hm_bgr)
            if prob_map is None:
                prob_map = (mask > 0).astype(np.float32) * 0.6

            # Keep non-suspicious background subtly dimmed only when significant anomalies exist.
            out = bgr.copy()
            min_sig_area = max(64, int(0.002 * h * w))  # Filter out <0.2% edge specks
            total_fg = int((mask > 0).sum())
            has_sig = total_fg >= min_sig_area

            if has_sig:
                out = (out.astype(np.float32) * 0.80).astype(np.uint8)

                # Three probability tiers: 50-75% (amber), 75-90% (orange-red), >=90% (crimson core)
                tiers = [
                    ((prob_map >= 0.50) & (prob_map < 0.75), (0, 165, 255), 0.28, (0, 180, 255)),
                    ((prob_map >= 0.75) & (prob_map < 0.90), (0, 85, 255), 0.42, (0, 100, 255)),
                    (prob_map >= 0.90, (30, 0, 225), 0.54, (255, 255, 255)),
                ]
                contour_thick = max(1, min(h, w) // 260)
                for tier_mask, fill_bgr, alpha, edge_bgr in tiers:
                    if not np.any(tier_mask):
                        continue
                    # Restore base brightness before applying tier tint so colors stay crisp.
                    base_pixels = bgr[tier_mask].astype(np.float32)
                    fill = np.array(fill_bgr, dtype=np.float32)
                    out[tier_mask] = np.clip(base_pixels * (1.0 - alpha) + fill * alpha, 0, 255).astype(np.uint8)
                    t_u8 = (tier_mask.astype(np.uint8)) * 255
                    contours, _ = cv2.findContours(t_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(out, contours, -1, edge_bgr, contour_thick)

                # Extract specific high-confidence hotspots (>=0.90) if base mask is very broad (>35%),
                # otherwise use regions from >=0.50 filtered by min_sig_area.
                draw_regions: list[tuple[int, int, int, int, float, float]] = []
                if total_fg / float(h * w) > 0.35 and np.any(prob_map >= 0.90):
                    core_u8 = ((prob_map >= 0.90).astype(np.uint8)) * 255
                    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(core_u8, connectivity=8)
                    for lid in range(1, num_lbl):
                        area = int(stats[lid, cv2.CC_STAT_AREA])
                        if area < min_sig_area:
                            continue
                        x1 = int(stats[lid, cv2.CC_STAT_LEFT])
                        y1 = int(stats[lid, cv2.CC_STAT_TOP])
                        x2 = x1 + int(stats[lid, cv2.CC_STAT_WIDTH])
                        y2 = y1 + int(stats[lid, cv2.CC_STAT_HEIGHT])
                        comp_probs = prob_map[labels == lid]
                        draw_regions.append((x1, y1, x2, y2, float(comp_probs.mean()), float(comp_probs.max())))
                    draw_regions.sort(key=lambda t: (t[5], t[4]), reverse=True)
                else:
                    for r in regions:
                        if int(r.get("area_pixels", 0)) < min_sig_area:
                            continue
                        x1, y1, x2, y2 = int(r["x_min"]), int(r["y_min"]), int(r["x_max"]), int(r["y_max"])
                        crop_p = prob_map[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                        peak = float(crop_p.max()) if crop_p.size else float(r.get("mean_score", 0.0))
                        draw_regions.append((x1, y1, x2, y2, float(r.get("mean_score", 0.0)), peak))

                # Mark peak pixel + compact badge for top 8 significant regions (no coarse full-image clutter).
                font_scale = max(0.38, min(h, w) / 950.0)
                box_thick = max(1, min(h, w) // 250)
                cross_r = max(5, min(h, w) // 48)
                for idx, (x1, y1, x2, y2, mean_s, peak_s) in enumerate(draw_regions[:8], start=1):
                    # Draw subtle corner brackets rather than heavy full rectangles
                    c_len = max(8, min(x2 - x1, y2 - y1) // 5)
                    col = (255, 255, 255) if peak_s >= 0.90 else (0, 200, 255)
                    for (px, py, dx, dy) in (
                        (x1, y1, c_len, c_len),
                        (x2 - 1, y1, -c_len, c_len),
                        (x1, y2 - 1, c_len, -c_len),
                        (x2 - 1, y2 - 1, -c_len, -c_len),
                    ):
                        cv2.line(out, (px, py), (px + dx, py), col, box_thick)
                        cv2.line(out, (px, py), (px, py + dy), col, box_thick)

                    # Crosshair at exact peak-probability pixel inside this region
                    sub = prob_map[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                    if sub.size > 0:
                        py_loc, px_loc = np.unravel_index(int(np.argmax(sub)), sub.shape)
                        cx, cy = x1 + int(px_loc), y1 + int(py_loc)
                        cv2.circle(out, (cx, cy), cross_r, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.line(out, (cx - cross_r - 2, cy), (cx + cross_r + 2, cy), (0, 0, 255), 1)
                        cv2.line(out, (cx, cy - cross_r - 2), (cx, cy + cross_r + 2), (0, 0, 255), 1)

                    label = f"#{idx} peak {peak_s * 100:.0f}% | avg {mean_s * 100:.0f}%"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    lx = min(max(2, x1), max(2, w - tw - 10))
                    ly = max(th + 8, min(h - 6, y1 + th + 6)) if y1 < th + 8 else y1 - 2
                    cv2.rectangle(out, (lx, ly - th - 5), (lx + tw + 8, ly + 2), (42, 23, 15), -1)
                    cv2.rectangle(out, (lx, ly - th - 5), (lx + tw + 8, ly + 2), col, 1)
                    cv2.putText(
                        out,
                        label,
                        (lx + 4, ly - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            # Compact footer legend strip for instant readability
            bar_h = max(24, min(36, h // 10))
            canvas = np.full((h + bar_h, w, 3), (42, 23, 15), dtype=np.uint8)
            canvas[:h, :] = out
            leg_scale = max(0.32, min(0.45, w / 900.0))
            items = [
                ((0, 165, 255), "50-75%"),
                ((0, 85, 255), "75-90%"),
                ((30, 0, 225), ">=90% Core"),
            ] if has_sig else [((148, 163, 184), "No region >=0.2% area above 50% threshold")]
            lx = 8
            cy = h + bar_h // 2
            for swatch, text in items:
                cv2.rectangle(canvas, (lx, cy - 5), (lx + 12, cy + 5), swatch, -1)
                cv2.putText(
                    canvas,
                    text,
                    (lx + 16, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    leg_scale,
                    (226, 232, 240),
                    1,
                    cv2.LINE_AA,
                )
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, leg_scale, 1)
                lx += tw + 26

            out_rel = f"{analysis_id}/manipulation_highlight.png"
            out_path = resolve_safe_path(self.outputs_dir, out_rel)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), canvas)
            return out_rel
        except Exception as exc:
            logger.warning("Failed to render manipulation highlight for %s: %s", analysis_id, exc)
            return None

    def predict(self, image_path: Path, analysis_id: str) -> ModelOutput:
        # 1. Prefer explicit predictor.py + weights in models/manipulation_detector/
        if super().is_available():
            return self._run_predictor(
                image_path=image_path,
                analysis_id=analysis_id,
                missing_error="Manipulation detector unavailable.",
                include_outputs_dir=True,
            )

        # 2. Fall back to Member 2's TruFor adapter (`member2/src/inference.py`)
        adapter = self._get_member2_adapter()
        if adapter is not None and self.is_available():
            try:
                raw_prob_map = None
                if hasattr(adapter, "predict_with_maps"):
                    payload, raw_prob_map = adapter.predict_with_maps(image_path=image_path, analysis_id=analysis_id)
                    raw = dict(payload)
                else:
                    raw = dict(adapter.predict(image_path=image_path, analysis_id=analysis_id))
                # TruFor returns P(manipulated) as `confidence`; convert to predicted-class confidence
                # when `prediction == "authentic"` so EvidenceFusionEngine thresholds work accurately.
                if raw.get("status") == "success" and raw.get("prediction") == "authentic" and raw.get("confidence") is not None:
                    raw["confidence"] = round(max(0.0, min(1.0, 1.0 - float(raw["confidence"]))), 6)
                raw["mask_path"] = self._to_relative_output(raw.get("mask_path"))
                raw["heatmap_path"] = self._to_relative_output(raw.get("heatmap_path"))
                overlay_rel = f"{analysis_id}/manipulation_overlay.png"
                if raw.get("overlay_path"):
                    raw["overlay_path"] = self._to_relative_output(raw.get("overlay_path"))
                elif raw.get("localization_available") and (self.outputs_dir / overlay_rel).is_file():
                    raw["overlay_path"] = overlay_rel
                if raw.get("localization_available"):
                    self._render_highlight_image(
                        image_path=image_path,
                        mask_rel=raw.get("mask_path"),
                        heatmap_rel=raw.get("heatmap_path"),
                        regions=raw.get("modification_regions") or [],
                        analysis_id=analysis_id,
                        raw_prob_map=raw_prob_map,
                    )
                return ModelOutput.model_validate(raw)
            except Exception as exc:
                return ModelOutput(
                    model_name=self.model_name,
                    model_version=self.model_version,
                    task=self.task,
                    status="failed",
                    localization_available=False,
                    error=f"TruFor manipulation inference failed ({type(exc).__name__}): {exc}",
                )

        return ModelOutput(
            model_name=self.model_name,
            model_version="unloaded",
            task=self.task,
            status="unavailable",
            localization_available=False,
            error=(
                "Member 2 TruFor weights/repo not found (expected trufor.pth.tar + TruFor_repo in member2/model/ "
                "or models/manipulation_detector/)."
            ),
        )
