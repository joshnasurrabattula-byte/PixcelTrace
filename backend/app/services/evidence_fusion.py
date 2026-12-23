import math
from typing import Any
from app.models.schemas import (
    AssessmentCategory,
    EvidenceFusionSummary,
    ForensicFinding,
    ModelOutput,
    SeverityLevel,
    UncertaintyLevel,
)


_AI_POSITIVE_LABELS = {"ai_generated", "ai", "synthetic", "fake"}
_REAL_LABELS = {"real", "authentic", "natural"}
_MANIP_POSITIVE_LABELS = {"manipulated", "tampered", "spliced", "forged", "fake"}
_LOCALIZED_CONFLICT_MIN_AREA_RATIO = 0.005
_LOCALIZED_CONFLICT_MIN_MEAN_SCORE = 0.70
_COMPOSITE_CORROBORATION_MIN_AREA_RATIO = 0.005
_COMPOSITE_CORROBORATION_MIN_MEAN_SCORE = 0.55

_C2PA_SOURCE_TYPE_LABELS = {
    "trainedalgorithmicmedia": "AI-Generated",
    "compositewithtrainedalgorithmicmedia": "AI-Edited / Composite",
    "digitalcapture": "Camera Captured",
}


def _normalize_label(label: str | None) -> str:
    return (label or "").strip().lower()


class EvidenceFusionEngine:
    """Central PIXELTRACE evidence fusion engine.

    Combines independent ML detector outputs with traditional forensic indicators
    without blindly averaging scores or double-counting correlated evidence.
    """

    def fuse(
        self,
        ai_result: ModelOutput,
        manipulation_result: ModelOutput,
        forensic_findings: list[ForensicFinding],
    ) -> EvidenceFusionSummary:
        supporting: list[str] = []
        contradictory: list[str] = []
        limitations: list[str] = []
        reasoning: list[str] = []

        # 1. Evaluate AI-generation detector independently
        ai_assessment = self._assess_ai(ai_result, supporting, contradictory, limitations, reasoning)

        # 2. Evaluate manipulation detector independently
        manip_assessment = self._assess_manipulation(
            manipulation_result, supporting, contradictory, limitations, reasoning
        )
        has_localized_conflict = (
            manipulation_result.status == "success"
            and _normalize_label(manipulation_result.prediction) in _REAL_LABELS
            and bool(self._find_localized_conflict_regions(manipulation_result))
        )

        # 3. Group traditional forensic indicators (avoiding double-counting correlated signals)
        compression_group_flagged = False
        forensic_anomaly_groups: set[str] = set()
        low_severity_findings: list[ForensicFinding] = []
        metadata_claims: list[str] = []
        c2pa_context = self._extract_c2pa_context(forensic_findings)
        noise_medium_or_high = False

        for finding in forensic_findings:
            if finding.module == "metadata" and finding.indicator_name in (
                "Software Signature in Metadata",
                "XMP & Container Metadata Provenance",
            ):
                metadata_claims.append(f"{finding.indicator_name}: {finding.observed_result}")
            if finding.severity in (SeverityLevel.medium, SeverityLevel.high):
                if finding.module in ("ela", "compression"):
                    if not compression_group_flagged:
                        compression_group_flagged = True
                        forensic_anomaly_groups.add("compression_history")
                        supporting.append(
                            f"[Forensics:compression_history] {finding.indicator_name}: {finding.observed_result}"
                        )
                    else:
                        reasoning.append(
                            f"Correlated indicator '{finding.indicator_name}' grouped under compression_history "
                            "to avoid double-counting."
                        )
                else:
                    forensic_anomaly_groups.add(finding.module)
                    if finding.module == "noise":
                        noise_medium_or_high = True
                        supporting.append(
                            f"[Forensics:noise_residual] {finding.indicator_name}: {finding.observed_result}"
                        )
                        reasoning.append(
                            "Traditional spatial noise residual evidence is kept separate from TruFor's learned "
                            "Noiseprint++ output and is treated as supporting forensic context only."
                        )
                    elif finding.indicator_name == "C2PA Content Credentials":
                        supporting.append(
                            f"[Forensics:c2pa] {finding.indicator_name}: {finding.observed_result}"
                        )
                        reasoning.append(
                            "C2PA provenance metadata flagged AI-declared content or validation failure; "
                            "metadata evidence is kept separate from pixel-level ML detectors and checked against "
                            "certificate trust status."
                        )
                    else:
                        supporting.append(
                            f"[Forensics:{finding.module}] {finding.indicator_name}: {finding.observed_result}"
                        )
            elif finding.severity == SeverityLevel.low:
                low_severity_findings.append(finding)

        # 3b. Evaluate C2PA provenance distinctly for AI-generated vs AI-edited/composite content.
        trufor_corroboration_regions = self._find_localized_regions_above(
            manipulation_result,
            min_area_ratio=_COMPOSITE_CORROBORATION_MIN_AREA_RATIO,
            min_mean_score=_COMPOSITE_CORROBORATION_MIN_MEAN_SCORE,
        )
        has_pixel_corroboration = bool(trufor_corroboration_regions) or noise_medium_or_high
        composite_uncertainty_override = False
        has_composite_provenance_conflict = False

        if c2pa_context is not None:
            v_state = c2pa_context["validation_state"]
            is_valid_manifest = v_state in ("Valid", "Trusted")
            is_trusted_cert = bool(c2pa_context["signature_trusted"])
            has_trained = bool(c2pa_context["has_ai_trained_media"])
            has_composite = bool(c2pa_context["has_ai_composite"])
            has_capture = bool(c2pa_context["has_digital_capture"])
            trust_desc = (
                "trusted signing certificate"
                if is_trusted_cert
                else "untrusted signing certificate (no local CA trust list configured)"
            )

            if v_state == "Invalid":
                contradictory.append(
                    "[Forensics:c2pa] C2PA manifest validation is Invalid; provenance claims cannot be "
                    "relied upon as verified evidence and may indicate alteration after signing."
                )
                limitations.append(
                    "C2PA Content Credentials failed validation and were not treated as verified proof."
                )
            elif has_composite:
                has_composite_provenance_conflict = True
                if not is_trusted_cert:
                    limitations.append(
                        "C2PA compositeWithTrainedAlgorithmicMedia certificate is untrusted locally; "
                        "provenance claim is not treated as independently verified proof on its own."
                    )

                if manip_assessment != AssessmentCategory.likely_manipulated:
                    if is_valid_manifest and has_pixel_corroboration:
                        manip_assessment = AssessmentCategory.likely_manipulated
                        composite_uncertainty_override = True
                        corrob_parts: list[str] = []
                        if trufor_corroboration_regions:
                            top_r = max(trufor_corroboration_regions, key=lambda r: float(r.get("area_ratio", 0.0)))
                            corrob_parts.append(
                                f"{len(trufor_corroboration_regions)} localized TruFor region(s) "
                                f"(largest {float(top_r.get('area_ratio', 0.0)) * 100:.2f}%, "
                                f"mean={float(top_r.get('mean_score', 0.0)):.3f})"
                            )
                        if noise_medium_or_high:
                            corrob_parts.append("elevated traditional spatial noise inconsistency")
                        corrob_str = " and ".join(corrob_parts)
                        contradictory.append(
                            f"[Forensics:c2pa] C2PA provenance contains a compositeWithTrainedAlgorithmicMedia "
                            f"assertion ({v_state}; {trust_desc}), indicating AI-assisted compositing. "
                            f"TruFor's global assessment is {manipulation_result.prediction or 'unavailable'}, "
                            f"but corroborating localized forensic evidence ({corrob_str}) was observed."
                        )
                        reasoning.append(
                            "C2PA compositeWithTrainedAlgorithmicMedia provenance is corroborated by independent "
                            f"localized forensic evidence ({corrob_str}); manipulation assessment set to "
                            "likely_manipulated with moderate uncertainty while preserving the original TruFor "
                            "global prediction and thresholds."
                        )
                    elif is_valid_manifest:
                        manip_assessment = AssessmentCategory.inconclusive
                        composite_uncertainty_override = True
                        contradictory.append(
                            f"[Forensics:c2pa] C2PA provenance contains a compositeWithTrainedAlgorithmicMedia "
                            f"assertion ({v_state}; {trust_desc}), but no independent pixel-level forensic "
                            "corroboration met threshold."
                        )
                        reasoning.append(
                            "Valid C2PA composite provenance without independent pixel-level corroboration sets "
                            "manipulation_assessment to inconclusive rather than likely_manipulated or likely_authentic."
                        )
            elif has_trained and not has_composite:
                reasoning.append(
                    "C2PA trainedAlgorithmicMedia assertion relates to AI-generated origin only and is not "
                    "automatically mapped to manipulation_assessment."
                )
            elif has_capture and not has_trained and not has_composite:
                reasoning.append(
                    f"C2PA digitalCapture assertion recorded ({v_state}; {trust_desc}); camera provenance "
                    "does not preclude subsequent editing."
                )

        if "noise" in forensic_anomaly_groups and "compression_history" in forensic_anomaly_groups:
            reasoning.append(
                "Both compression-history and spatial noise anomalies were flagged; JPEG recompression and resizing "
                "can induce correlated noise-variance differences, so these findings should be weighed cautiously."
            )

        if forensic_anomaly_groups and ai_assessment == AssessmentCategory.inconclusive and manip_assessment == AssessmentCategory.inconclusive:
            reasoning.append(
                "Traditional forensic anomalies were observed, but single or non-ML forensic indicators alone "
                "cannot definitively classify an image as manipulated or AI-generated."
            )

        # 4. Combine into overall assessment & uncertainty
        ai_ok = ai_result.status == "success" and ai_assessment != AssessmentCategory.inconclusive
        manip_ok = (
            (manipulation_result.status == "success" and manip_assessment != AssessmentCategory.inconclusive)
            or (manip_assessment == AssessmentCategory.likely_manipulated and has_composite_provenance_conflict)
        )

        if not ai_ok and not manip_ok:
            overall = AssessmentCategory.inconclusive
            if has_localized_conflict or has_composite_provenance_conflict:
                uncertainty = UncertaintyLevel.moderate
                limitations.append(
                    "Global and localized/provenance manipulation signals conflict; manual forensic review is recommended."
                )
                reasoning.append(
                    "Overall assessment set to INCONCLUSIVE (moderate uncertainty) due to conflicting "
                    "manipulation evidence."
                )
            else:
                uncertainty = UncertaintyLevel.high
                limitations.append("Neither ML detector produced a conclusive prediction.")
                reasoning.append("Overall assessment set to INCONCLUSIVE because ML detection evidence is unavailable or inconclusive.")
        elif ai_assessment == AssessmentCategory.likely_ai_generated and manip_assessment == AssessmentCategory.likely_manipulated:
            overall = AssessmentCategory.likely_ai_generated
            uncertainty = UncertaintyLevel.moderate
            contradictory.append(
                "Both AI-generation and localized manipulation detectors flagged the image; "
                "fully synthetic images may trigger manipulation artifacts."
            )
            reasoning.append("Both detectors flagged anomalies; AI-generation prioritized with moderate uncertainty due to overlap.")
        elif ai_assessment == AssessmentCategory.likely_ai_generated:
            overall = AssessmentCategory.likely_ai_generated
            uncertainty = self._confidence_to_uncertainty(ai_result.confidence, has_conflict=bool(contradictory))
            reasoning.append("AI-generation detector indicates synthetic origin.")
        elif manip_assessment == AssessmentCategory.likely_manipulated:
            overall = AssessmentCategory.likely_manipulated
            if composite_uncertainty_override:
                uncertainty = UncertaintyLevel.moderate
                reasoning.append(
                    "Composite C2PA provenance combined with corroborating localized forensic evidence "
                    "indicates likely AI-assisted manipulation (moderate uncertainty)."
                )
            else:
                uncertainty = self._confidence_to_uncertainty(
                    manipulation_result.confidence, has_conflict=bool(contradictory)
                )
                reasoning.append("Manipulation detector indicates localized tampering.")
        elif ai_assessment == AssessmentCategory.likely_authentic and manip_assessment == AssessmentCategory.likely_authentic:
            if forensic_anomaly_groups:
                overall = AssessmentCategory.inconclusive
                uncertainty = UncertaintyLevel.moderate
                contradictory.append(
                    "ML detectors predict authentic, but traditional forensic modules flagged anomalies."
                )
                reasoning.append("Conflict between authentic ML predictions and forensic anomalies yields INCONCLUSIVE.")
            else:
                overall = AssessmentCategory.likely_authentic
                uncertainty = UncertaintyLevel.low
                reasoning.append("Both ML detectors and traditional forensic checks align with an authentic image.")
        else:
            # One model returned authentic while the other was unavailable/inconclusive
            overall = AssessmentCategory.inconclusive
            uncertainty = UncertaintyLevel.moderate
            if has_localized_conflict or has_composite_provenance_conflict:
                limitations.append(
                    "Global ML classification conflicts with localized or provenance manipulation evidence; "
                    "manual forensic review is recommended."
                )
                reasoning.append(
                    "Conflicting manipulation evidence prevents a likely_authentic assessment."
                )
            else:
                limitations.append("Only one of the two detection pipelines produced a definitive result.")
                reasoning.append("Single-pipeline authentic result without the complementary detector yields INCONCLUSIVE.")

        # Categorize low-severity forensic warnings relative to the assessment so missing EXIF
        # or mild compression artifacts are never presented as evidence supporting authenticity.
        for finding in low_severity_findings:
            msg = f"[Forensics:{finding.module}] {finding.indicator_name}: {finding.observed_result}"
            if overall == AssessmentCategory.likely_authentic:
                contradictory.append(f"{msg} (low-severity warning; not evidence supporting authenticity)")
            elif overall in (AssessmentCategory.likely_ai_generated, AssessmentCategory.likely_manipulated):
                supporting.append(msg)
            elif (
                ai_assessment == AssessmentCategory.likely_authentic
                or manip_assessment == AssessmentCategory.likely_authentic
            ):
                contradictory.append(f"{msg} (low-severity warning; does not support an authentic assessment)")
            else:
                limitations.append(f"{msg} (low-severity caveat; insufficient alone to classify)")

        limitations.append(
            "PIXELTRACE assessments are probabilistic forensic indicators and do not constitute definitive legal proof."
        )

        noise_finding = next((f for f in forensic_findings if f.module == "noise"), None)
        is_manip_global_real = (
            manipulation_result.status == "success"
            and _normalize_label(manipulation_result.prediction) in _REAL_LABELS
        )
        localized_forensic_evidence: dict[str, Any] = {
            "trufor_global_prediction": manipulation_result.prediction,
            "trufor_global_confidence": manipulation_result.confidence,
            "trufor_conflict_regions_count": (
                len(self._find_localized_conflict_regions(manipulation_result)) if is_manip_global_real else 0
            ),
            "trufor_corroboration_regions_count": len(trufor_corroboration_regions),
            "noise_severity": noise_finding.severity.value if noise_finding else None,
            "noise_unusual_regions_count": len((noise_finding.details.get("unusual_regions") or []))
            if noise_finding
            else 0,
        }

        evidence_summary: dict[str, Any] = {
            "ai_detector_status": ai_result.status,
            "manipulation_detector_status": manipulation_result.status,
            "forensic_modules_executed": sorted({f.module for f in forensic_findings}),
            "independent_forensic_anomaly_groups": sorted(forensic_anomaly_groups),
            "ml_predictions": {
                "ai_generation": {
                    "status": ai_result.status,
                    "prediction": ai_result.prediction,
                    "confidence": ai_result.confidence,
                },
                "manipulation": {
                    "status": manipulation_result.status,
                    "prediction": manipulation_result.prediction,
                    "confidence": manipulation_result.confidence,
                },
            },
            "c2pa_provenance": c2pa_context,
            "metadata_claims": metadata_claims,
            "localized_forensic_evidence": localized_forensic_evidence,
            "final_assessment": {
                "overall": overall.value,
                "ai": ai_assessment.value,
                "manipulation": manip_assessment.value,
                "uncertainty": uncertainty.value,
            },
        }

        return EvidenceFusionSummary(
            overall_assessment=overall,
            ai_assessment=ai_assessment,
            manipulation_assessment=manip_assessment,
            uncertainty_level=uncertainty,
            supporting_indicators=supporting,
            contradictory_indicators=contradictory,
            investigation_limitations=limitations,
            reasoning=reasoning,
            evidence_summary=evidence_summary,
        )

    @staticmethod
    def _assess_ai(
        res: ModelOutput,
        supporting: list[str],
        contradictory: list[str],
        limitations: list[str],
        reasoning: list[str],
    ) -> AssessmentCategory:
        if res.status != "success":
            limitations.append(f"AI-generation detector unavailable ({res.error or res.status}).")
            return AssessmentCategory.inconclusive
        label = _normalize_label(res.prediction)
        conf_str = f" (confidence={res.confidence:.2f})" if res.confidence is not None else ""
        if label in _AI_POSITIVE_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(f"AI detector score{conf_str} is below decision threshold; marked inconclusive.")
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:ai_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_ai_generated
        if label in _REAL_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(f"AI detector authentic score{conf_str} is below decision threshold; marked inconclusive.")
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:ai_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_authentic
        contradictory.append(f"[ML:ai_detector] Unrecognized or inconclusive prediction '{res.prediction}'.")
        return AssessmentCategory.inconclusive

    @staticmethod
    def _assess_manipulation(
        res: ModelOutput,
        supporting: list[str],
        contradictory: list[str],
        limitations: list[str],
        reasoning: list[str],
    ) -> AssessmentCategory:
        if res.status != "success":
            limitations.append(f"Manipulation detector unavailable ({res.error or res.status}).")
            return AssessmentCategory.inconclusive
        label = _normalize_label(res.prediction)
        conf_str = f" (confidence={res.confidence:.2f})" if res.confidence is not None else ""
        if label in _MANIP_POSITIVE_LABELS:
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(f"Manipulation detector score{conf_str} is below decision threshold; marked inconclusive.")
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:manipulation_detector] Predicted {res.prediction}{conf_str}")
            return AssessmentCategory.likely_manipulated
        if label in _REAL_LABELS:
            conflict_regions = EvidenceFusionEngine._find_localized_conflict_regions(res)
            if conflict_regions:
                top_region = max(conflict_regions, key=lambda r: float(r.get("area_ratio", 0.0)))
                area_pct = float(top_region.get("area_ratio", 0.0)) * 100.0
                mean_score = float(top_region.get("mean_score", 0.0))
                contradictory.append(
                    f"[ML:manipulation_detector] Global prediction is '{res.prediction}'{conf_str}, "
                    f"but localized analysis flagged {len(conflict_regions)} significant region(s) "
                    f"(largest area={area_pct:.2f}%, mean_score={mean_score:.4f})."
                )
            if res.confidence is not None and res.confidence < 0.55:
                reasoning.append(
                    f"Manipulation detector authentic score{conf_str} is below decision threshold; marked inconclusive."
                )
                return AssessmentCategory.inconclusive
            supporting.append(f"[ML:manipulation_detector] Predicted {res.prediction}{conf_str}")
            if conflict_regions:
                reasoning.append(
                    "Localized manipulation evidence conflicts with global authentic classification; "
                    "manipulation assessment set to inconclusive."
                )
                return AssessmentCategory.inconclusive
            return AssessmentCategory.likely_authentic
        contradictory.append(f"[ML:manipulation_detector] Unrecognized or inconclusive prediction '{res.prediction}'.")
        return AssessmentCategory.inconclusive

    @staticmethod
    def _extract_c2pa_context(forensic_findings: list[ForensicFinding]) -> dict[str, Any] | None:
        for finding in forensic_findings:
            if finding.module == "metadata" and finding.indicator_name == "C2PA Content Credentials":
                d = finding.details or {}
                if not d.get("present"):
                    continue
                raw_types = [str(st) for st in (d.get("digital_source_types") or []) if st]
                lower_types = {st.lower() for st in raw_types}
                return {
                    "present": True,
                    "validation_state": str(d.get("validation_state") or "Unknown"),
                    "signature_trusted": bool(d.get("signature_trusted")),
                    "issuer": d.get("issuer"),
                    "claim_generator": d.get("claim_generator"),
                    "software_agents": list(d.get("software_agents") or []),
                    "manifest_count": int(d.get("manifest_count") or 0),
                    "digital_source_types": raw_types,
                    "digital_source_labels": [
                        _C2PA_SOURCE_TYPE_LABELS.get(st.lower(), st) for st in raw_types
                    ],
                    "has_ai_trained_media": bool(
                        d.get("has_ai_trained_media") or "trainedalgorithmicmedia" in lower_types
                    ),
                    "has_ai_composite": bool(
                        d.get("has_ai_composite") or "compositewithtrainedalgorithmicmedia" in lower_types
                    ),
                    "has_digital_capture": "digitalcapture" in lower_types,
                }
        return None

    @staticmethod
    def _find_localized_regions_above(
        res: ModelOutput,
        min_area_ratio: float,
        min_mean_score: float,
    ) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for region in res.modification_regions or []:
            try:
                area_ratio = float(region.get("area_ratio", 0.0))
                mean_score = float(region.get("mean_score", 0.0))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(area_ratio) and math.isfinite(mean_score)):
                continue
            if area_ratio >= min_area_ratio and mean_score >= min_mean_score:
                matches.append(region)
        return matches

    @staticmethod
    def _find_localized_conflict_regions(res: ModelOutput) -> list[dict[str, Any]]:
        return EvidenceFusionEngine._find_localized_regions_above(
            res,
            min_area_ratio=_LOCALIZED_CONFLICT_MIN_AREA_RATIO,
            min_mean_score=_LOCALIZED_CONFLICT_MIN_MEAN_SCORE,
        )

    @staticmethod
    def _confidence_to_uncertainty(confidence: float | None, has_conflict: bool) -> UncertaintyLevel:
        if has_conflict or confidence is None:
            return UncertaintyLevel.moderate
        if confidence >= 0.80:
            return UncertaintyLevel.low
        return UncertaintyLevel.moderate
