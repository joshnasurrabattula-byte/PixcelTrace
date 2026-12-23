from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload, sessionmaker

from app.core.security import resolve_safe_path
from app.models.database import (
    EvidenceFusionRecord,
    ForensicFindingRecord,
    ImageMetadataRecord,
    InvestigationRecord,
    ModelPredictionRecord,
    ReportRecord,
    create_db_engine,
    create_session_factory,
)
from app.models.schemas import (
    AnalysisListResponse,
    AnalysisResponse,
    AnalysisStatus,
    AnalysisSummaryItem,
    AssessmentCategory,
    EvidenceFusionSummary,
    ForensicFinding,
    ImageInfo,
    ModelOutput,
    SeverityLevel,
    UncertaintyLevel,
)


class AnalysisStore:
    """SQLAlchemy-backed persistence for PIXELTRACE investigations."""

    def __init__(self, db_path: Path, outputs_dir: Optional[Path] = None) -> None:
        self.db_path = db_path
        self.outputs_dir = outputs_dir if outputs_dir is not None else db_path.parent.parent / "outputs"
        self.engine = create_db_engine(db_path)
        self.SessionLocal: sessionmaker[Session] = create_session_factory(self.engine)

    def _artifact_exists(self, rel_path: Optional[str]) -> bool:
        if not rel_path:
            return False
        try:
            return resolve_safe_path(self.outputs_dir, rel_path).is_file()
        except Exception:
            return False

    def ping(self) -> bool:
        with self.SessionLocal() as session:
            session.execute(select(1))
        return True

    def save(self, result: AnalysisResponse) -> None:
        created_dt = datetime.fromisoformat(result.created_at)
        completed_dt = datetime.fromisoformat(result.completed_at) if result.completed_at else None

        with self.SessionLocal() as session:
            existing = session.get(InvestigationRecord, result.analysis_id)
            if existing is not None:
                session.delete(existing)
                session.flush()

            inv = InvestigationRecord(
                analysis_id=result.analysis_id,
                status=result.status.value,
                overall_assessment=result.overall_assessment.value,
                ai_assessment=result.ai_assessment.value,
                manipulation_assessment=result.manipulation_assessment.value,
                uncertainty_level=result.uncertainty_level.value,
                progress_percent=result.progress_percent,
                created_at=created_dt,
                completed_at=completed_dt,
                error_message=result.error_message,
            )

            if result.image_info is not None:
                inv.image_metadata = ImageMetadataRecord(
                    original_filename=result.image_info.original_filename,
                    stored_format=result.image_info.stored_format,
                    size_bytes=result.image_info.size_bytes,
                    width=result.image_info.width,
                    height=result.image_info.height,
                    color_mode=result.image_info.color_mode,
                    color_profile=result.image_info.color_profile,
                    sha256=result.image_info.sha256,
                    exif_json=json.dumps(result.metadata),
                )

            for model_out in (result.ai_detection, result.manipulation_detection):
                inv.model_predictions.append(
                    ModelPredictionRecord(
                        task=model_out.task,
                        model_name=model_out.model_name,
                        model_version=model_out.model_version,
                        status=model_out.status,
                        prediction=model_out.prediction,
                        confidence=model_out.confidence,
                        processing_time_ms=model_out.processing_time_ms,
                        localization_available=model_out.localization_available,
                        mask_path=model_out.mask_path,
                        heatmap_path=model_out.heatmap_path,
                        modification_regions_json=json.dumps(model_out.modification_regions),
                        error=model_out.error,
                    )
                )

            for finding in result.forensic_findings:
                inv.forensic_findings.append(
                    ForensicFindingRecord(
                        module=finding.module,
                        indicator_name=finding.indicator_name,
                        observed_result=finding.observed_result,
                        interpretation=finding.interpretation,
                        severity=finding.severity.value,
                        limitations=finding.limitations,
                        artifact_path=finding.artifact_path,
                        details_json=json.dumps(finding.details),
                    )
                )

            fusion = result.evidence_fusion
            inv.fusion_result = EvidenceFusionRecord(
                overall_assessment=fusion.overall_assessment.value,
                ai_assessment=fusion.ai_assessment.value,
                manipulation_assessment=fusion.manipulation_assessment.value,
                uncertainty_level=fusion.uncertainty_level.value,
                evidence_summary_json=json.dumps(fusion.evidence_summary),
                supporting_indicators_json=json.dumps(fusion.supporting_indicators),
                contradictory_indicators_json=json.dumps(fusion.contradictory_indicators),
                limitations_json=json.dumps(fusion.investigation_limitations),
                reasoning_json=json.dumps(fusion.reasoning),
            )

            session.add(inv)
            session.commit()

    def get(self, analysis_id: str) -> Optional[AnalysisResponse]:
        with self.SessionLocal() as session:
            stmt = (
                select(InvestigationRecord)
                .options(
                    joinedload(InvestigationRecord.image_metadata),
                    joinedload(InvestigationRecord.model_predictions),
                    joinedload(InvestigationRecord.forensic_findings),
                    joinedload(InvestigationRecord.fusion_result),
                )
                .where(InvestigationRecord.analysis_id == analysis_id)
            )
            inv = session.execute(stmt).unique().scalar_one_or_none()
            if inv is None:
                return None

            image_info: Optional[ImageInfo] = None
            metadata_dict: dict = {}
            if inv.image_metadata is not None:
                im = inv.image_metadata
                image_info = ImageInfo(
                    original_filename=im.original_filename,
                    stored_format=im.stored_format,
                    size_bytes=im.size_bytes,
                    width=im.width,
                    height=im.height,
                    color_mode=im.color_mode,
                    color_profile=im.color_profile,
                    sha256=im.sha256,
                )
                metadata_dict = json.loads(im.exif_json or "{}")

            preds = {p.task: p for p in inv.model_predictions}
            ai_out = self._to_model_output(preds.get("ai_generation"), "ai_generation", "ai-generation-detector")
            manip_out = self._to_model_output(
                preds.get("manipulation"), "manipulation", "manipulation-localization-detector"
            )

            findings: list[ForensicFinding] = []
            artifacts: dict[str, str] = {}
            for f in inv.forensic_findings:
                details = json.loads(f.details_json or "{}")
                findings.append(
                    ForensicFinding(
                        module=f.module,
                        indicator_name=f.indicator_name,
                        observed_result=f.observed_result,
                        interpretation=f.interpretation,
                        severity=SeverityLevel(f.severity),
                        limitations=f.limitations,
                        artifact_path=f.artifact_path,
                        details=details,
                    )
                )
                if self._artifact_exists(f.artifact_path):
                    artifacts[f.module] = f.artifact_path  # type: ignore[assignment]
                extra_artifacts = details.get("artifacts")
                if isinstance(extra_artifacts, dict):
                    for key, rel in extra_artifacts.items():
                        if isinstance(key, str) and isinstance(rel, str) and self._artifact_exists(rel):
                            artifacts[key] = rel

            if manip_out.localization_available and self._artifact_exists(manip_out.heatmap_path):
                artifacts["manipulation_heatmap"] = manip_out.heatmap_path  # type: ignore[assignment]
            if manip_out.localization_available and self._artifact_exists(manip_out.mask_path):
                artifacts["manipulation_mask"] = manip_out.mask_path  # type: ignore[assignment]
            if manip_out.localization_available:
                overlay_rel = f"{inv.analysis_id}/manipulation_overlay.png"
                highlight_rel = f"{inv.analysis_id}/manipulation_highlight.png"
                if self._artifact_exists(overlay_rel):
                    artifacts["manipulation_overlay"] = overlay_rel
                if self._artifact_exists(highlight_rel):
                    artifacts["manipulation_highlight"] = highlight_rel

            fusion_rec = inv.fusion_result
            if fusion_rec is not None:
                fusion = EvidenceFusionSummary(
                    overall_assessment=AssessmentCategory(fusion_rec.overall_assessment),
                    ai_assessment=AssessmentCategory(fusion_rec.ai_assessment),
                    manipulation_assessment=AssessmentCategory(fusion_rec.manipulation_assessment),
                    uncertainty_level=UncertaintyLevel(fusion_rec.uncertainty_level),
                    supporting_indicators=json.loads(fusion_rec.supporting_indicators_json or "[]"),
                    contradictory_indicators=json.loads(fusion_rec.contradictory_indicators_json or "[]"),
                    investigation_limitations=json.loads(fusion_rec.limitations_json or "[]"),
                    reasoning=json.loads(fusion_rec.reasoning_json or "[]"),
                    evidence_summary=json.loads(fusion_rec.evidence_summary_json or "{}"),
                )
            else:
                fusion = EvidenceFusionSummary(
                    overall_assessment=AssessmentCategory(inv.overall_assessment),
                    ai_assessment=AssessmentCategory(inv.ai_assessment),
                    manipulation_assessment=AssessmentCategory(inv.manipulation_assessment),
                    uncertainty_level=UncertaintyLevel(inv.uncertainty_level),
                )

            return AnalysisResponse(
                analysis_id=inv.analysis_id,
                status=AnalysisStatus(inv.status),
                progress_percent=inv.progress_percent,
                overall_assessment=AssessmentCategory(inv.overall_assessment),
                ai_assessment=AssessmentCategory(inv.ai_assessment),
                manipulation_assessment=AssessmentCategory(inv.manipulation_assessment),
                uncertainty_level=UncertaintyLevel(inv.uncertainty_level),
                image_info=image_info,
                ai_detection=ai_out,
                manipulation_detection=manip_out,
                metadata=metadata_dict,
                forensic_findings=findings,
                artifacts=artifacts,
                evidence_fusion=fusion,
                created_at=inv.created_at.isoformat(),
                completed_at=inv.completed_at.isoformat() if inv.completed_at else None,
                error_message=inv.error_message,
            )

    def list_analyses(self, limit: int = 20, offset: int = 0) -> AnalysisListResponse:
        with self.SessionLocal() as session:
            total = session.execute(select(func.count(InvestigationRecord.analysis_id))).scalar_one()
            stmt = (
                select(InvestigationRecord)
                .options(joinedload(InvestigationRecord.image_metadata))
                .order_by(desc(InvestigationRecord.created_at))
                .limit(limit)
                .offset(offset)
            )
            rows = session.execute(stmt).unique().scalars().all()
            items = [
                AnalysisSummaryItem(
                    analysis_id=r.analysis_id,
                    status=AnalysisStatus(r.status),
                    overall_assessment=AssessmentCategory(r.overall_assessment),
                    uncertainty_level=UncertaintyLevel(r.uncertainty_level),
                    original_filename=r.image_metadata.original_filename if r.image_metadata else None,
                    sha256=r.image_metadata.sha256 if r.image_metadata else None,
                    created_at=r.created_at.isoformat(),
                )
                for r in rows
            ]
            return AnalysisListResponse(items=items, total=total, limit=limit, offset=offset)

    def record_report(self, analysis_id: str, report_path: str, file_size_bytes: int) -> None:
        with self.SessionLocal() as session:
            rec = ReportRecord(
                analysis_id=analysis_id,
                report_path=report_path,
                generated_at=datetime.now(timezone.utc),
                file_size_bytes=file_size_bytes,
            )
            session.add(rec)
            session.commit()

    @staticmethod
    def _to_model_output(rec: Optional[ModelPredictionRecord], task: str, default_name: str) -> ModelOutput:
        if rec is None:
            return ModelOutput(
                model_name=default_name,
                model_version="unloaded",
                task=task,
                status="unavailable",
                error="No prediction record stored.",
            )
        return ModelOutput(
            model_name=rec.model_name,
            model_version=rec.model_version,
            task=rec.task,
            status=rec.status,  # type: ignore[arg-type]
            prediction=rec.prediction,
            confidence=rec.confidence,
            processing_time_ms=rec.processing_time_ms,
            localization_available=rec.localization_available,
            modification_regions=json.loads(rec.modification_regions_json or "[]"),
            mask_path=rec.mask_path,
            heatmap_path=rec.heatmap_path,
            error=rec.error,
        )
