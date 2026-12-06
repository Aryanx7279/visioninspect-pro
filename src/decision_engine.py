"""Centralized decision engine for presence, condition, heuristic confidence, and assembly verdict."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any

from config.settings import DetectionConfig
from src.component_detector import ComponentDetectionResult
from src.image_registration import RegistrationResult


@dataclass
class AssemblySummary:
    """Overall inspection quality metrics and final assembly verdict."""

    assembly_id: str
    total_expected: int
    present_count: int
    absent_count: int
    uncertain_count: int
    not_observable_count: int
    damaged_count: int
    misaligned_count: int
    observable_count: int
    inspection_coverage_pct: float
    completeness_pct: float
    overall_status: str  # PASS, FAIL, REVIEW REQUIRED
    status_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "assembly_id": self.assembly_id,
            "total_expected": self.total_expected,
            "present_count": self.present_count,
            "absent_count": self.absent_count,
            "uncertain_count": self.uncertain_count,
            "not_observable_count": self.not_observable_count,
            "damaged_count": self.damaged_count,
            "misaligned_count": self.misaligned_count,
            "observable_count": self.observable_count,
            "inspection_coverage_pct": round(self.inspection_coverage_pct, 2),
            "completeness_pct": round(self.completeness_pct, 2),
            "overall_status": self.overall_status,
            "status_reason": self.status_reason,
        }


def classify_components(
    detections: List[ComponentDetectionResult],
    reg: RegistrationResult,
    config: DetectionConfig,
) -> List[ComponentDetectionResult]:
    """Assign PRESENT, ABSENT, UNCERTAIN, or NOT_OBSERVABLE plus separate condition_status."""
    reg_penalty = 0.0 if reg.status == "GOOD" else (0.12 if reg.status == "ACCEPTABLE" else 1.0)

    for det in detections:
        if det.status == "NOT_OBSERVABLE" or not det.is_observable:
            if det.status != "NOT_OBSERVABLE":
                det.status = "UNCERTAIN"
            det.condition_status = "NOT_APPLICABLE"
            det.heuristic_confidence = 0.0
            continue

        if reg.status not in {"GOOD", "ACCEPTABLE"}:
            det.status = "UNCERTAIN"
            det.condition_status = "CONDITION_UNCERTAIN"
            det.heuristic_confidence = 0.0
            continue

        s = det.combined_score
        ctype = det.component_type

        if ctype == "washer":
            rim_iou = det.scores.get("washer_rim_iou", 0.0)
            ann_grad = det.scores.get("annular_grad", 0.0)
            if rim_iou >= 0.48 and s >= 0.55:
                det.status = "PRESENT"
                det.condition_status = "NORMAL"
                det.heuristic_confidence = round(max(0.0, min(0.95, 0.50 + (s - 0.55) * 0.9 - reg_penalty)), 3)
            elif rim_iou < 0.25 and ann_grad < 0.28:
                det.status = "ABSENT"
                det.condition_status = "NOT_APPLICABLE"
                det.heuristic_confidence = round(max(0.0, min(0.95, 0.55 + (0.25 - rim_iou) * 1.2 - reg_penalty)), 3)
            else:
                det.status = "UNCERTAIN"
                det.condition_status = "CONDITION_UNCERTAIN"
                det.heuristic_confidence = round(max(0.15, 0.45 - abs(rim_iou - 0.36)), 3)

        elif ctype == "fastener":
            e_iou = det.scores.get("edge_iou", 0.0)
            int_sc = det.scores.get("fastener_interior", 0.0)
            chroma = det.scores.get("interior_chroma_anomaly", 0.0)
            dark_f = det.scores.get("interior_dark_fraction", 0.0)

            # Empty mounting hole check: low interior structure & weak edge correspondence
            if (int_sc < 0.35 and e_iou < 0.48) or (s < 0.52 and e_iou < 0.46 and int_sc < 0.65):
                det.status = "ABSENT"
                det.condition_status = "NOT_APPLICABLE"
                det.heuristic_confidence = round(max(0.0, min(0.95, 0.55 + (0.52 - s) * 1.1 - reg_penalty)), 3)
            elif s >= 0.56 and e_iou >= 0.48:
                det.status = "PRESENT"
                # Separate physical condition check (e.g. defaced / scribbled bolt head)
                if dark_f >= 0.65 and chroma >= 12.0:
                    det.condition_status = "DAMAGED_OR_DEFACED"
                else:
                    det.condition_status = "NORMAL"
                det.heuristic_confidence = round(max(0.0, min(0.95, 0.50 + max(0.0, s - 0.56) * 0.9 - reg_penalty)), 3)
            else:
                det.status = "UNCERTAIN"
                det.condition_status = "CONDITION_UNCERTAIN"
                det.heuristic_confidence = round(max(0.15, 0.45 - abs(s - 0.45)), 3)

        else:
            e_iou = det.scores.get("edge_iou", 0.0)
            g_corr = det.scores.get("gradient_corr", 0.0)
            if s >= config.present_threshold or (e_iou >= 0.55 and det.scores.get("ssim", 0.0) >= 0.55):
                det.status = "PRESENT"
                det.condition_status = "NORMAL"
                det.heuristic_confidence = round(max(0.0, min(0.95, 0.50 + max(0.0, s - config.present_threshold) * 0.9 - reg_penalty)), 3)
            elif s < config.absent_threshold and e_iou < 0.35 and g_corr < 0.30:
                det.status = "ABSENT"
                det.condition_status = "NOT_APPLICABLE"
                det.heuristic_confidence = round(max(0.0, min(0.95, 0.50 + (config.absent_threshold - s) * 1.1 - reg_penalty)), 3)
            else:
                det.status = "UNCERTAIN"
                det.condition_status = "CONDITION_UNCERTAIN"
                det.heuristic_confidence = round(max(0.15, 0.45 - abs(s - 0.40)), 3)

    return detections


def compute_assembly_summary(
    assembly_id: str,
    detections: List[ComponentDetectionResult],
    reg: RegistrationResult,
    misaligned_count: int = 0,
) -> AssemblySummary:
    """Single central decision engine for PASS / FAIL / REVIEW REQUIRED."""
    total = len(detections)
    present = sum(1 for d in detections if d.status == "PRESENT")
    absent = sum(1 for d in detections if d.status == "ABSENT")
    uncertain = sum(1 for d in detections if d.status == "UNCERTAIN")
    not_obs = sum(1 for d in detections if d.status == "NOT_OBSERVABLE")
    damaged = sum(1 for d in detections if d.condition_status == "DAMAGED_OR_DEFACED")
    observable = sum(1 for d in detections if d.is_observable)

    completeness = (100.0 * present / total) if total > 0 else 0.0
    coverage = (100.0 * (present + absent) / total) if total > 0 else 0.0

    if reg.status in {"POOR", "FAILED"}:
        overall = "REVIEW REQUIRED"
        reason = f"Image registration status is {reg.status}; automated verification is unreliable."
    elif absent > 0:
        overall = "FAIL"
        reason = f"{absent} observable component(s) reliably confirmed ABSENT."
    elif damaged > 0:
        overall = "FAIL"
        reason = f"{damaged} physically present component(s) flagged as DAMAGED_OR_DEFACED."
    elif uncertain > 0 or not_obs > 0:
        overall = "REVIEW REQUIRED"
        reason = (
            f"No missing or damaged parts detected among observable items, but "
            f"{uncertain} UNCERTAIN and {not_obs} NOT_OBSERVABLE component(s) prevent automatic PASS."
        )
    else:
        overall = "PASS"
        reason = "All expected components confirmed PRESENT and NORMAL within configured tolerances."

    return AssemblySummary(
        assembly_id=assembly_id,
        total_expected=total,
        present_count=present,
        absent_count=absent,
        uncertain_count=uncertain,
        not_observable_count=not_obs,
        damaged_count=damaged,
        misaligned_count=misaligned_count,
        observable_count=observable,
        inspection_coverage_pct=coverage,
        completeness_pct=completeness,
        overall_status=overall,
        status_reason=reason,
    )
