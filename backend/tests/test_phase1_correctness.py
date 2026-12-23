"""Phase 1 correctness regression tests (written to fail before fixes and pass after)."""

import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import pytest

from app.core.config import Settings
from app.detectors.manipulation_detector import ManipulationDetector
from app.forensics.compression import analyze_compression
from app.forensics.ela import analyze_ela
from app.forensics.metadata import extract_metadata
from app.forensics.noise import analyze_noise
from app.models.schemas import (
    AnalysisResponse,
    AnalysisStatus,
    AssessmentCategory,
    EvidenceFusionSummary,
    ImageInfo,
    ModelOutput,
    UncertaintyLevel,
)
from app.services.evidence_fusion import EvidenceFusionEngine
from app.services.image_service import ImageService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore


def _make_exif6_jpeg(path: Path) -> tuple[bytes, int, int]:
    """Create a 64x32 JPEG with EXIF Orientation=6 (Rotate 90 CW -> display 32x64)."""
    rng = np.random.default_rng(123)
    arr = rng.integers(20, 235, size=(32, 64, 3), dtype=np.uint8)
    # Bright vertical stripe near stored x=0..8 so orientation is unmistakable
    arr[:, :8, :] = 250
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw, 32, 64  # expected display (width, height)


def test_exif_orientation_consistent_across_all_modules(tmp_path: Path) -> None:
    jpg = tmp_path / "rotated.jpg"
    raw_bytes, exp_w, exp_h = _make_exif6_jpeg(jpg)
    out_dir = tmp_path / "outputs"

    # Stored original & hash must never be modified
    s = Settings(DATA_DIR=tmp_path / "data", OUTPUTS_DIR=out_dir, REPORTS_DIR=tmp_path / "reports", MODELS_DIR=tmp_path / "models")
    prepared = ImageService(s, FileStore(s.DATA_DIR)).ingest("exifcase01", "rotated.jpg", raw_bytes)
    assert prepared.paths.original_path.read_bytes() == raw_bytes
    assert (prepared.info.width, prepared.info.height) == (exp_w, exp_h)

    meta, _ = extract_metadata(jpg)
    assert (meta["width"], meta["height"]) == (exp_w, exp_h)

    ela_f = analyze_ela(jpg, "exifcase01", out_dir)
    with Image.open(out_dir / ela_f.artifact_path) as im:
        assert im.size == (exp_w, exp_h)

    noise_f = analyze_noise(jpg, "exifcase01", out_dir)
    for key in ("noise", "noise_residual", "local_noise_variance", "noise_inconsistency_map", "frequency_analysis"):
        with Image.open(out_dir / noise_f.details["artifacts"][key]) as im:
            assert im.size == (exp_w, exp_h), f"{key} has wrong orientation: {im.size}"

    # Compression must still run cleanly on stored pixels without failing
    comp_f = analyze_compression(jpg)
    assert comp_f.module == "compression"


def test_trufor_conflict_regions_count_zero_when_global_manipulated() -> None:
    engine = EvidenceFusionEngine()
    ai_ok = ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="success", prediction="real", confidence=0.80)
    manip_pos = ModelOutput(
        model_name="trufor",
        model_version="1",
        task="manipulation",
        status="success",
        prediction="manipulated",
        confidence=0.99,
        localization_available=True,
        mask_path="a/mask.png",
        heatmap_path="a/heatmap.png",
        modification_regions=[
            {"x_min": 0, "y_min": 0, "x_max": 100, "y_max": 100, "area_pixels": 10000, "area_ratio": 0.50, "mean_score": 0.95}
        ],
    )
    fusion = engine.fuse(ai_ok, manip_pos, [])
    assert fusion.evidence_summary["localized_forensic_evidence"]["trufor_conflict_regions_count"] == 0


def test_highlight_uses_raw_float32_prob_map_without_jet_inversion(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "outputs"
    w_dir = tmp_path / "weights"
    w_dir.mkdir()
    run_dir = out_dir / "rawmap01"
    run_dir.mkdir(parents=True)

    img_path = tmp_path / "src.png"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(img_path)
    # Create mask (all active) and a deliberately misleading JET heatmap PNG
    mask_path = run_dir / "manipulation_mask.png"
    heat_path = run_dir / "manipulation_heatmap.png"
    Image.new("L", (64, 64), 255).save(mask_path)
    Image.new("RGB", (64, 64), (0, 0, 128)).save(heat_path)  # dark blue (~0.0 in JET)

    raw_prob = np.full((64, 64), 0.95, dtype=np.float32)  # exact crimson core >= 0.90

    class _AdapterWithRawMap:
        model_name = "pixeltrace_manipulation_detector"
        model_version = "trufor-1.0.0"

        def is_available(self) -> bool:
            return True

        def predict_with_maps(self, image_path: Path, analysis_id: str):
            return (
                {
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "task": "manipulation",
                    "status": "success",
                    "prediction": "manipulated",
                    "confidence": 0.95,
                    "processing_time_ms": 5,
                    "localization_available": True,
                    "modification_regions": [
                        {"x_min": 0, "y_min": 0, "x_max": 64, "y_max": 64, "area_pixels": 4096, "area_ratio": 1.0, "mean_score": 0.95}
                    ],
                    "mask_path": mask_path.as_posix(),
                    "heatmap_path": heat_path.as_posix(),
                    "error": None,
                },
                raw_prob,
            )

        def predict(self, image_path: Path, analysis_id: str):
            return self.predict_with_maps(image_path, analysis_id)[0]

    det = ManipulationDetector(w_dir, out_dir, device="cpu")
    det._member2_adapter = _AdapterWithRawMap()
    det._member2_checked = True

    def _forbid_jet(*args, **kwargs):
        raise AssertionError("_recover_prob_from_jet must not be called when raw prob_map is provided")

    monkeypatch.setattr(det, "_recover_prob_from_jet", _forbid_jet)
    out = det.predict(img_path, "rawmap01")
    assert out.status == "success"
    hl_path = out_dir / "rawmap01" / "manipulation_highlight.png"
    assert hl_path.is_file()
    # Confirm crimson core tier (R high, G/B lower than base tint) was drawn from raw_prob=0.95, not blue heatmap
    hl_arr = np.asarray(Image.open(hl_path))[:64, :64, :]
    assert float(hl_arr[:, :, 0].mean()) > float(hl_arr[:, :, 2].mean()) + 30.0


def test_analysis_store_only_advertises_existing_artifacts_on_disk(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "pixeltrace.db"
    out_dir = tmp_path / "outputs"
    run_dir = out_dir / "diskchk01"
    run_dir.mkdir(parents=True)
    # Write heatmap + mask ONLY; do NOT create manipulation_overlay.png or manipulation_highlight.png
    (run_dir / "manipulation_heatmap.png").write_bytes(b"png")
    (run_dir / "manipulation_mask.png").write_bytes(b"png")

    store = AnalysisStore(db_path, outputs_dir=out_dir) if "outputs_dir" in AnalysisStore.__init__.__code__.co_varnames else AnalysisStore(db_path)
    res = AnalysisResponse(
        analysis_id="diskchk01",
        status=AnalysisStatus.completed,
        overall_assessment=AssessmentCategory.likely_manipulated,
        ai_assessment=AssessmentCategory.inconclusive,
        manipulation_assessment=AssessmentCategory.likely_manipulated,
        uncertainty_level=UncertaintyLevel.moderate,
        image_info=ImageInfo(
            original_filename="a.png",
            stored_format="PNG",
            size_bytes=10,
            width=16,
            height=16,
            color_mode="RGB",
            sha256="a" * 64,
        ),
        ai_detection=ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="unavailable"),
        manipulation_detection=ModelOutput(
            model_name="m",
            model_version="1",
            task="manipulation",
            status="success",
            prediction="manipulated",
            confidence=0.9,
            localization_available=True,
            mask_path="diskchk01/manipulation_mask.png",
            heatmap_path="diskchk01/manipulation_heatmap.png",
        ),
        evidence_fusion=EvidenceFusionSummary(
            overall_assessment=AssessmentCategory.likely_manipulated,
            ai_assessment=AssessmentCategory.inconclusive,
            manipulation_assessment=AssessmentCategory.likely_manipulated,
            uncertainty_level=UncertaintyLevel.moderate,
        ),
        created_at="2026-12-23T00:00:00+00:00",
    )
    store.save(res)
    reloaded = store.get("diskchk01")
    assert reloaded is not None
    assert "manipulation_heatmap" in reloaded.artifacts
    assert "manipulation_mask" in reloaded.artifacts
    assert "manipulation_overlay" not in reloaded.artifacts
    assert "manipulation_highlight" not in reloaded.artifacts
