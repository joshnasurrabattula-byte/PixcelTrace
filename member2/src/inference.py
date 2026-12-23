"""PIXELTRACE Member 2 — TruFor Image Manipulation Detection & Localization Inference.

Provides:
- `TruForDetector`: thread-safe lazy-loading wrapper around the official GRIP-UNINA TruFor model.
- `detect_manipulation(image_path, ...)`: independent FastAPI-ready inference function returning
  a JSON-compatible dictionary matching both the Member 2 specification and the PIXELTRACE
  Shared Model Integration Contract (`docs/integration_contract.md`).
- `ManipulationDetectorAdapter`: drop-in adapter matching `backend/app/services/manipulation_detector.py`
  (`is_available() -> bool`, `predict(image_path: Path, analysis_id: str) -> dict`).

License notice: TruFor code and weights are copyright GRIP-UNINA and licensed strictly for
non-profit informational/academic research use.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .localization import sanitize_identifier, save_localization_outputs
from .preprocessing import (
    ImageValidationError,
    LoadedImage,
    align_map_to_size,
    image_to_tensor,
    load_and_validate_image,
    resize_for_inference,
)

logger = logging.getLogger(__name__)

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
DEFAULT_TRUFOR_SRC = MEMBER2_ROOT / "model" / "TruFor_repo" / "test_docker" / "src"
DEFAULT_WEIGHTS_CANDIDATES = (
    MEMBER2_ROOT / "model" / "weights" / "trufor.pth.tar",
    MEMBER2_ROOT / "model" / "trufor.pth.tar",
    MEMBER2_ROOT / "model" / "TruFor_weights" / "weights" / "trufor.pth.tar",
    REPO_ROOT / "models" / "manipulation_detector" / "trufor.pth.tar",
)
DEFAULT_FINETUNED_CANDIDATES = (
    MEMBER2_ROOT / "model" / "checkpoints" / "best_model.pth",
    REPO_ROOT / "models" / "manipulation_detector" / "best_model.pth",
)
DEFAULT_OUTPUTS_DIR = MEMBER2_ROOT / "outputs"

MODEL_NAME = "pixeltrace_manipulation_detector"
MODEL_VERSION = "trufor-1.0.0"
TASK_NAME = "manipulation"


def _resolve_weights_path(
    explicit_path: Optional[Union[str, Path]] = None,
    model_mode: Optional[str] = None,
) -> Optional[Path]:
    """Return the first existing TruFor checkpoint path for the requested mode.

    Supports selecting `"pretrained"` (default) or `"finetuned"` via `model_mode` or
    `PIXELTRACE_TRUFOR_MODE`. Always falls back to the original pretrained checkpoint
    if the fine-tuned checkpoint is absent.
    """
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None

    mode = (model_mode or os.getenv("PIXELTRACE_TRUFOR_MODE") or os.getenv("VERITAS_TRUFOR_MODE", "pretrained")).strip().lower()
    if mode == "finetuned":
        for candidate in DEFAULT_FINETUNED_CANDIDATES:
            if candidate.is_file():
                return candidate
        logger.warning(
            "PIXELTRACE_TRUFOR_MODE=finetuned requested but no fine-tuned checkpoint found; "
            "falling back to original pretrained TruFor weights."
        )

    for candidate in DEFAULT_WEIGHTS_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def _build_trufor_config(trufor_src: Path, weights_path: Path):
    """Build YACS config node from the official TruFor YAML file."""
    from yacs.config import CfgNode as CN

    yaml_path = trufor_src / "trufor.yaml"
    cfg = CN()
    cfg.OUTPUT_DIR = ""
    cfg.LOG_DIR = ""
    cfg.GPUS = (0,)
    cfg.WORKERS = 0

    cfg.CUDNN = CN()
    cfg.CUDNN.BENCHMARK = False
    cfg.CUDNN.DETERMINISTIC = False
    cfg.CUDNN.ENABLED = False

    cfg.MODEL = CN()
    cfg.MODEL.NAME = "detconfcmx"
    cfg.MODEL.PRETRAINED = ""
    cfg.MODEL.MODS = ("RGB", "NP++")
    cfg.MODEL.EXTRA = CN(new_allowed=True)
    cfg.MODEL.EXTRA.DETECTION = None
    cfg.MODEL.EXTRA.CONF = False

    cfg.DATASET = CN()
    cfg.DATASET.ROOT = ""
    cfg.DATASET.TRAIN = []
    cfg.DATASET.VALID = []
    cfg.DATASET.NUM_CLASSES = 2

    cfg.TEST = CN()
    cfg.TEST.MODEL_FILE = str(weights_path)

    if yaml_path.is_file():
        cfg.merge_from_file(str(yaml_path))
    cfg.TEST.MODEL_FILE = str(weights_path)
    cfg.freeze()
    return cfg


class TruForDetector:
    """Lazy-loading, thread-safe wrapper for the official TruFor detector."""

    model_name: str = MODEL_NAME
    model_version: str = MODEL_VERSION

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        trufor_src_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        max_inference_side: int = 1024,
        cpu_max_inference_side: int = 768,
    ) -> None:
        self._explicit_weights = Path(weights_path) if weights_path is not None else None
        self.weights_path: Optional[Path] = _resolve_weights_path(weights_path)
        self.trufor_src_dir: Path = Path(trufor_src_dir) if trufor_src_dir is not None else DEFAULT_TRUFOR_SRC
        self._requested_device = device
        self.max_inference_side = max_inference_side
        self.cpu_max_inference_side = cpu_max_inference_side

        self._model = None
        self._device = None
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def device_name(self) -> str:
        if self._device is not None:
            return str(self._device)
        if self._requested_device:
            return self._requested_device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "unavailable"

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def is_available(self) -> bool:
        """Check whether the TruFor source code and pretrained weights exist locally."""
        if self._explicit_weights is not None:
            weights_ok = self._explicit_weights.is_file()
        else:
            self.weights_path = _resolve_weights_path(None)
            weights_ok = self.weights_path is not None and self.weights_path.is_file()
        src_ok = (self.trufor_src_dir / "models" / "cmx" / "builder_np_conf.py").is_file()
        return bool(weights_ok and src_ok)

    def load(self) -> None:
        """Load the TruFor model weights into memory exactly once."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            weights = _resolve_weights_path(self._explicit_weights)
            if weights is None:
                self._load_error = (
                    "TruFor pretrained weights (trufor.pth.tar) not found. "
                    "Download from https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip "
                    f"and place at {DEFAULT_WEIGHTS_CANDIDATES[0]}."
                )
                raise FileNotFoundError(self._load_error)

            builder_file = self.trufor_src_dir / "models" / "cmx" / "builder_np_conf.py"
            if not builder_file.is_file():
                self._load_error = f"Official TruFor source code not found at {self.trufor_src_dir}."
                raise FileNotFoundError(self._load_error)

            try:
                import torch

                if self._requested_device:
                    target_device = self._requested_device
                else:
                    target_device = "cuda:0" if torch.cuda.is_available() else "cpu"

                # Ensure TruFor's test_docker/src is importable
                src_str = str(self.trufor_src_dir.resolve())
                if src_str not in sys.path:
                    sys.path.insert(0, src_str)

                from models.cmx.builder_np_conf import myEncoderDecoder as ConfCMX

                cfg = _build_trufor_config(self.trufor_src_dir, weights)
                model = ConfCMX(cfg=cfg)

                checkpoint = torch.load(
                    str(weights),
                    map_location=torch.device(target_device),
                    weights_only=False,
                )
                state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
                model.load_state_dict(state_dict, strict=True)
                model = model.to(target_device)
                model.eval()

                self._model = model
                self._device = torch.device(target_device)
                self.weights_path = weights
                self._load_error = None
                logger.info("Loaded TruFor model from %s on device %s", weights, self._device)
            except Exception as exc:
                self._load_error = f"Failed to load TruFor model: {exc}"
                logger.exception(self._load_error)
                raise RuntimeError(self._load_error) from exc

    def _forward_single(self, image_pil, device) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        """Execute one forward pass on the specified device."""
        import torch
        from torch.nn import functional as F

        tensor = image_to_tensor(image_pil).to(device)
        with torch.no_grad():
            pred, conf, det, _npp = self._model(tensor)

            pred_map = F.softmax(torch.squeeze(pred, 0), dim=0)[1].detach().cpu().numpy().astype(np.float32)

            conf_map: Optional[np.ndarray] = None
            if conf is not None:
                conf_map = torch.sigmoid(torch.squeeze(conf, 0))[0].detach().cpu().numpy().astype(np.float32)

            if det is not None:
                score = float(torch.sigmoid(det).item())
            else:
                # Fallback only if checkpoint lacks detection head (official trufor.pth.tar has it)
                score = float(np.percentile(pred_map, 99.5))

        return float(np.clip(score, 0.0, 1.0)), pred_map, conf_map

    def run_raw(self, loaded: LoadedImage) -> Dict[str, Any]:
        """Run TruFor inference on a LoadedImage and return raw maps and timing.

        Automatically resizes oversized images for 4 GB VRAM compatibility and falls back
        to CPU on CUDA out-of-memory errors. Always aligns output maps back to original (W, H).
        """
        t0 = time.perf_counter()
        self.load()

        import torch

        assert self._model is not None and self._device is not None

        is_cuda = self._device.type == "cuda"
        side_limit = self.max_inference_side if is_cuda else self.cpu_max_inference_side
        proc_img, was_resized = resize_for_inference(loaded.image, max_side=side_limit, divisor=16)

        try:
            score, pred_map, conf_map = self._forward_single(proc_img, self._device)
        except RuntimeError as exc:
            if is_cuda and "out of memory" in str(exc).lower():
                logger.warning("CUDA OOM during TruFor inference; retrying on CPU with resized input.")
                torch.cuda.empty_cache()
                cpu_device = torch.device("cpu")
                cpu_img, was_resized = resize_for_inference(
                    loaded.image, max_side=self.cpu_max_inference_side, divisor=16
                )
                with self._lock:
                    self._model = self._model.to(cpu_device)
                    score, pred_map, conf_map = self._forward_single(cpu_img, cpu_device)
                    self._model = self._model.to(self._device)
            else:
                raise

        aligned_prob = align_map_to_size(
            pred_map, target_width=loaded.original_width, target_height=loaded.original_height
        )
        aligned_conf = (
            align_map_to_size(conf_map, target_width=loaded.original_width, target_height=loaded.original_height)
            if conf_map is not None
            else None
        )

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        return {
            "score": score,
            "prob_map": aligned_prob,
            "conf_map": aligned_conf,
            "was_resized": was_resized,
            "inference_size": proc_img.size,
            "processing_time_ms": max(0, elapsed_ms),
            "device": str(self._device),
        }


# Singleton detector instance so weights are loaded once per process
_DETECTOR_LOCK = threading.Lock()
_GLOBAL_DETECTOR: Optional[TruForDetector] = None


def get_detector(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
) -> TruForDetector:
    """Return a shared singleton TruForDetector (or a dedicated instance if custom args given)."""
    global _GLOBAL_DETECTOR
    if weights_path is not None or device is not None:
        return TruForDetector(weights_path=weights_path, device=device)

    with _DETECTOR_LOCK:
        if _GLOBAL_DETECTOR is None:
            _GLOBAL_DETECTOR = TruForDetector()
        return _GLOBAL_DETECTOR


def detect_manipulation(
    image_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    analysis_id: Optional[str] = None,
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
    save_visualizations: bool = True,
    detector: Optional[TruForDetector] = None,
    _raw_map_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run image manipulation detection and localization on `image_path`.

    Returns a JSON-serializable dictionary compatible with both the Member 2 specification
    and PIXELTRACE `docs/integration_contract.md` (`ModelOutput`).
    """
    t_start = time.perf_counter()
    det = detector or get_detector()

    base_response: Dict[str, Any] = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "task": TASK_NAME,
        "status": "failed",
        "prediction": None,
        "confidence": None,
        "localization_available": False,
        "mask_path": None,
        "heatmap_path": None,
        "overlay_path": None,
        "confidence_map_path": None,
        "processing_time_ms": 0,
        "error": None,
    }

    # 1. Validate input image
    try:
        loaded = load_and_validate_image(image_path)
    except ImageValidationError as exc:
        base_response["status"] = "failed"
        base_response["error"] = f"invalid_image: {exc}"
        base_response["processing_time_ms"] = int(round((time.perf_counter() - t_start) * 1000.0))
        return base_response

    # 2. Verify model availability (never fabricate scores)
    if not det.is_available():
        base_response["status"] = "unavailable"
        base_response["error"] = (
            "model_unavailable: TruFor pretrained weights or source files are missing."
        )
        base_response["processing_time_ms"] = int(round((time.perf_counter() - t_start) * 1000.0))
        return base_response

    # 3. Run inference
    try:
        raw = det.run_raw(loaded)
    except Exception as exc:
        logger.exception("Inference failed for %s", image_path)
        base_response["status"] = "failed"
        base_response["error"] = f"inference_error: {exc}"
        base_response["processing_time_ms"] = int(round((time.perf_counter() - t_start) * 1000.0))
        return base_response

    score = float(raw["score"])
    prediction = "manipulated" if score >= threshold else "authentic"

    # 4. Generate localization outputs
    loc_available = False
    mask_path_str: Optional[str] = None
    heatmap_path_str: Optional[str] = None
    overlay_path_str: Optional[str] = None
    conf_path_str: Optional[str] = None
    regions = []

    prob_map = raw.get("prob_map")
    if _raw_map_out is not None and prob_map is not None:
        _raw_map_out["prob_map"] = prob_map
    if save_visualizations and prob_map is not None:
        target_root = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUTS_DIR
        safe_id = sanitize_identifier(analysis_id or loaded.path.stem or uuid.uuid4().hex[:12])
        run_dir = target_root / safe_id
        try:
            artifacts = save_localization_outputs(
                original_rgb=loaded.to_numpy(),
                prob_map=prob_map,
                output_dir=run_dir,
                file_prefix="manipulation",
                confidence_map=raw.get("conf_map"),
                threshold=mask_threshold,
            )
            loc_available = True
            regions = artifacts.regions
            mask_path_str = artifacts.mask_path.as_posix()
            heatmap_path_str = artifacts.heatmap_path.as_posix()
            overlay_path_str = artifacts.overlay_path.as_posix()
            conf_path_str = artifacts.confidence_map_path.as_posix() if artifacts.confidence_map_path else None
        except Exception as exc:
            logger.exception("Localization output generation failed for %s", image_path)
            base_response["error"] = f"localization_error: {exc}"
            loc_available = False

    elapsed_ms = int(round((time.perf_counter() - t_start) * 1000.0))
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "task": TASK_NAME,
        "status": "success",
        "prediction": prediction,
        "confidence": round(score, 6),
        "localization_available": loc_available,
        "modification_regions": regions,
        "mask_path": mask_path_str,
        "heatmap_path": heatmap_path_str,
        "overlay_path": overlay_path_str,
        "confidence_map_path": conf_path_str,
        "processing_time_ms": max(0, elapsed_ms),
        "error": base_response["error"],
        "metadata": {
            "original_width": loaded.original_width,
            "original_height": loaded.original_height,
            "original_format": loaded.original_format,
            "device": raw["device"],
            "was_resized_for_inference": raw["was_resized"],
            "decision_threshold": threshold,
            "mask_threshold": mask_threshold,
            "region_coordinate_format": "half_open_xyxy_pixels",
        },
    }


class ManipulationDetectorAdapter:
    """Drop-in adapter conforming to PIXELTRACE `docs/integration_contract.md`."""

    model_name = MODEL_NAME
    model_version = MODEL_VERSION

    def __init__(
        self,
        outputs_dir: Optional[Union[str, Path]] = None,
        detector: Optional[TruForDetector] = None,
        threshold: float = 0.5,
    ) -> None:
        self.outputs_dir = Path(outputs_dir) if outputs_dir is not None else REPO_ROOT / "outputs"
        self.detector = detector or get_detector()
        self.threshold = threshold

    def is_available(self) -> bool:
        return self.detector.is_available()

    def predict_with_maps(
        self, image_path: Union[str, Path], analysis_id: str
    ) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        """Run manipulation inference and also return the exact float32 aligned prob_map."""
        raw_holder: Dict[str, Any] = {}
        res = detect_manipulation(
            image_path=image_path,
            output_dir=self.outputs_dir,
            analysis_id=analysis_id,
            threshold=self.threshold,
            detector=self.detector,
            _raw_map_out=raw_holder,
        )
        payload = {
            "model_name": res["model_name"],
            "model_version": res["model_version"],
            "task": res["task"],
            "status": res["status"],
            "prediction": res["prediction"],
            "confidence": res["confidence"],
            "processing_time_ms": res["processing_time_ms"],
            "localization_available": res["localization_available"],
            "modification_regions": res.get("modification_regions", []),
            "mask_path": res["mask_path"],
            "heatmap_path": res["heatmap_path"],
            "overlay_path": res.get("overlay_path"),
            "error": res["error"],
        }
        return payload, raw_holder.get("prob_map")

    def predict(self, image_path: Union[str, Path], analysis_id: str) -> Dict[str, Any]:
        """Return a contract-compliant dict ready to construct `app.schemas.models.ModelOutput`."""
        payload, _ = self.predict_with_maps(image_path=image_path, analysis_id=analysis_id)
        return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PIXELTRACE Member 2 manipulation detection on an image.")
    parser.add_argument("image_path", type=str, help="Path to the input image.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUTS_DIR))
    parser.add_argument("--analysis-id", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = detect_manipulation(
        image_path=args.image_path,
        output_dir=args.output_dir,
        analysis_id=args.analysis_id,
        threshold=args.threshold,
        mask_threshold=args.mask_threshold,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
