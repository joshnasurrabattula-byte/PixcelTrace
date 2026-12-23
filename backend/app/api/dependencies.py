from functools import lru_cache
from app.core.config import Settings, settings
from app.detectors.ai_detector import AIDetector
from app.detectors.manipulation_detector import ManipulationDetector
from app.services.evidence_fusion import EvidenceFusionEngine
from app.services.forensic_service import ForensicService
from app.services.image_service import ImageService
from app.services.model_service import ModelService
from app.services.report_service import ReportService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore


def get_settings() -> Settings:
    return settings


@lru_cache
def get_file_store() -> FileStore:
    return FileStore(settings.DATA_DIR)


@lru_cache
def get_analysis_store() -> AnalysisStore:
    return AnalysisStore(settings.db_path, outputs_dir=settings.OUTPUTS_DIR)


@lru_cache
def get_image_service() -> ImageService:
    return ImageService(settings=settings, file_store=get_file_store())


@lru_cache
def get_ai_detector() -> AIDetector:
    return AIDetector(
        weights_dir=settings.MODELS_DIR / "ai_detector",
        outputs_dir=settings.OUTPUTS_DIR,
        device=settings.MODEL_DEVICE,
    )


@lru_cache
def get_manipulation_detector() -> ManipulationDetector:
    return ManipulationDetector(
        weights_dir=settings.MODELS_DIR / "manipulation_detector",
        outputs_dir=settings.OUTPUTS_DIR,
        device=settings.MODEL_DEVICE,
    )


@lru_cache
def get_model_service() -> ModelService:
    return ModelService(
        ai_detector=get_ai_detector(),
        manipulation_detector=get_manipulation_detector(),
    )


@lru_cache
def get_forensic_service() -> ForensicService:
    return ForensicService(settings=settings)


@lru_cache
def get_fusion_engine() -> EvidenceFusionEngine:
    return EvidenceFusionEngine()


@lru_cache
def get_report_service() -> ReportService:
    return ReportService(settings=settings)
