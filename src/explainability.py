"""Explainable AI engine generating diagnostic-backed rationales and operator actions."""

from __future__ import annotations

from typing import List, Dict, Any

from src.component_detector import ComponentDetectionResult
from src.image_registration import RegistrationResult


def generate_component_explanations(
    detections: List[ComponentDetectionResult],
    reg: RegistrationResult,
) -> List[ComponentDetectionResult]:
    """Populate deterministic, evidence-backed explanations and recommended actions."""
    for det in detections:
        if det.status == "NOT_OBSERVABLE":
            det.explanation = (
                f"Marked NOT_OBSERVABLE: {det.visibility_note} "
                f"(Registration={reg.status})."
            )
            det.recommended_action = "No automated action; inspect via alternate camera angle or 3D view."
            continue

        e_iou = det.scores.get("edge_iou", 0.0)
        ssim_v = det.scores.get("ssim", 0.0)
        rim_v = det.scores.get("washer_rim_iou", 0.0)
        int_v = det.scores.get("fastener_interior", 0.0)

        if det.component_type == "washer":
            ev = f"match_score={det.combined_score:.2f} [washer_rim_iou={rim_v:.2f}, annular_grad={det.scores.get('annular_grad', 0.0):.2f}, ssim={ssim_v:.2f}]"
        elif det.component_type == "fastener":
            ev = f"match_score={det.combined_score:.2f} [edge_iou={e_iou:.2f}, fastener_interior={int_v:.2f}, ssim={ssim_v:.2f}]"
        else:
            ev = f"match_score={det.combined_score:.2f} [edge_iou={e_iou:.2f}, grad_corr={det.scores.get('gradient_corr', 0.0):.2f}, ssim={ssim_v:.2f}]"

        if det.status == "PRESENT" and det.condition_status == "DAMAGED_OR_DEFACED":
            det.explanation = (
                f"Confirmed PRESENT in mounting location, but condition flagged DAMAGED_OR_DEFACED "
                f"(heuristic_conf={det.heuristic_confidence:.2f}; {ev}; "
                f"chroma_anom={det.scores.get('interior_chroma_anomaly', 0.0):.1f}, "
                f"dark_frac={det.scores.get('interior_dark_fraction', 0.0):.2f}; reg={reg.status})."
            )
            det.recommended_action = "Inspect and replace defaced/damaged fastener."
        elif det.status == "PRESENT":
            det.explanation = (
                f"Confirmed PRESENT (heuristic_conf={det.heuristic_confidence:.2f}): "
                f"distinctive structural edges and local evidence detected in expected region ({ev}; reg={reg.status})."
            )
            det.recommended_action = "Accept."
        elif det.status == "ABSENT":
            det.explanation = (
                f"Flagged ABSENT (heuristic_conf={det.heuristic_confidence:.2f}): "
                f"expected region was observable and registration was {reg.status}, "
                f"but component-specific evidence fell below absence criteria ({ev})."
            )
            det.recommended_action = f"Verify and install missing {det.component_type}."
        else:
            det.explanation = (
                f"Marked UNCERTAIN (heuristic_conf={det.heuristic_confidence:.2f}): "
                f"available evidence is borderline or registration/visibility was degraded ({ev}; reg={reg.status})."
            )
            det.recommended_action = "Manual QA operator review required."

    return detections


def build_explainability_records(
    detections: List[ComponentDetectionResult],
    reg: RegistrationResult,
) -> List[Dict[str, Any]]:
    """Serialize full explainability records for UI inspection and JSON/CSV export."""
    records: List[Dict[str, Any]] = []
    for det in detections:
        records.append(
            {
                "component_id": det.component_id,
                "name": det.name,
                "stencil_value": det.stencil_value,
                "component_type": det.component_type,
                "cad_bbox": list(det.cad_bbox),
                "expected_centroid": [round(det.expected_centroid[0], 1), round(det.expected_centroid[1], 1)],
                "search_region": list(det.search_region),
                "observed_bbox": list(det.observed_bbox) if det.observed_bbox else None,
                "observed_centroid": (
                    [round(det.observed_centroid[0], 1), round(det.observed_centroid[1], 1)]
                    if det.observed_centroid
                    else None
                ),
                "scores": det.scores,
                "combined_score": det.combined_score,
                "visibility_assessment": det.visibility_note,
                "is_observable": det.is_observable,
                "registration_quality": reg.status,
                "heuristic_confidence": det.heuristic_confidence,
                "status": det.status,
                "condition_status": det.condition_status,
                "explanation": det.explanation,
                "recommended_action": det.recommended_action,
            }
        )
    return records
