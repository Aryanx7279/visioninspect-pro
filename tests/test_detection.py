"""Regression tests for component detection, visibility, condition, and verdict consistency."""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import DetectionConfig
from src.component_detector import detect_components
from src.decision_engine import classify_components, compute_assembly_summary
from src.explainability import generate_component_explanations
from src.image_registration import RegistrationResult
from src.mask_processor import ComponentGeometry


def _make_comp(cid: int, name: str, sv: int, mask: np.ndarray | None, bbox=(0, 0, 0, 0), is_empty=False) -> ComponentGeometry:
    area = int(cv2.countNonZero(mask)) if mask is not None else 0
    return ComponentGeometry(
        component_id=cid, name=name, stencil_value=sv, is_empty=is_empty,
        pixel_area=area, bbox=bbox,
        centroid=(bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0),
        aspect_ratio=1.0, perimeter=100.0, circularity=0.9, solidity=0.95,
        orientation_deg=0.0, hu_moments=[0.0] * 7, connected_region_count=1 if not is_empty else 0,
        filtered_noise_pixels=0, binary_mask=mask, contours=[],
    )


def test_missing_bolt_and_present_bolt() -> None:
    cad = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(cad, (90, 150), 28, 200, -1)
    cv2.circle(cad, (90, 150), 12, 120, 2)  # interior hex detail
    cv2.circle(cad, (210, 150), 28, 200, -1)
    cad_edges = cv2.Canny(cad, 40, 120)

    real = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.circle(real, (90, 150), 28, (180, 180, 180), -1)
    cv2.circle(real, (90, 150), 12, (80, 80, 80), 2)

    m1 = np.zeros((300, 300), dtype=np.uint8); cv2.circle(m1, (90, 150), 28, 255, -1)
    m2 = np.zeros((300, 300), dtype=np.uint8); cv2.circle(m2, (210, 150), 28, 255, -1)

    comps = [_make_comp(1, "bolt_present", 1, m1, (62, 122, 56, 56)), _make_comp(2, "bolt_absent", 2, m2, (182, 122, 56, 56))]
    reg = RegistrationResult(status="GOOD", method_used="TEST", homography=np.eye(3), inv_homography=np.eye(3), warped_real_to_cad=real, warped_cad_to_real=None, ecc_correlation=0.8)
    cfg = DetectionConfig()
    dets = detect_components(cad, cad_edges, comps, reg, 1.0, cfg)
    classify_components(dets, reg, cfg)
    generate_component_explanations(dets, reg)
    summary = compute_assembly_summary("SYNTH_BOLT", dets, reg)

    assert dets[0].status == "PRESENT"
    assert dets[1].status == "ABSENT"
    assert summary.overall_status == "FAIL"


def test_missing_washer_detection() -> None:
    cad = np.full((240, 240), 110, dtype=np.uint8)
    cv2.circle(cad, (120, 120), 45, 200, -1)
    cv2.circle(cad, (120, 120), 22, 130, -1)
    cad_edges = cv2.Canny(cad, 35, 110)

    # Real has ONLY the inner bolt, outer washer ring is flat plate gray
    real = np.full((240, 240, 3), 110, dtype=np.uint8)
    cv2.circle(real, (120, 120), 22, (150, 150, 150), -1)

    m_washer = np.zeros((240, 240), dtype=np.uint8)
    cv2.circle(m_washer, (120, 120), 45, 255, -1)
    cv2.circle(m_washer, (120, 120), 24, 0, -1)

    comps = [_make_comp(1, "large_washer_test", 1, m_washer, (75, 75, 90, 90))]
    reg = RegistrationResult(status="GOOD", method_used="TEST", homography=np.eye(3), inv_homography=np.eye(3), warped_real_to_cad=real, warped_cad_to_real=None, ecc_correlation=0.8)
    cfg = DetectionConfig()
    dets = detect_components(cad, cad_edges, comps, reg, 1.0, cfg)
    classify_components(dets, reg, cfg)
    assert dets[0].status == "ABSENT"


def test_defaced_bolt_is_present_and_damaged() -> None:
    cad = np.full((240, 240), 100, dtype=np.uint8)
    cv2.circle(cad, (120, 120), 34, 190, -1)
    cad_edges = cv2.Canny(cad, 35, 110)

    # Real has bolt rim + dark brownish scribbled interior (defaced, NOT absent)
    real = np.full((240, 240, 3), 100, dtype=np.uint8)
    cv2.circle(real, (120, 120), 34, (190, 190, 190), -1)
    cv2.circle(real, (120, 120), 26, (35, 55, 75), -1)  # dark brown defacement (|R-B|=40, dark_frac=1.0)
    cv2.line(real, (100, 110), (140, 130), (160, 160, 160), 2)

    m_bolt = np.zeros((240, 240), dtype=np.uint8)
    cv2.circle(m_bolt, (120, 120), 34, 255, -1)
    comps = [_make_comp(1, "hex_bolt_defaced", 1, m_bolt, (86, 86, 68, 68))]
    reg = RegistrationResult(status="GOOD", method_used="TEST", homography=np.eye(3), inv_homography=np.eye(3), warped_real_to_cad=real, warped_cad_to_real=None, ecc_correlation=0.8)
    cfg = DetectionConfig()
    dets = detect_components(cad, cad_edges, comps, reg, 1.0, cfg)
    classify_components(dets, reg, cfg)
    summary = compute_assembly_summary("DEFACED_TEST", dets, reg)

    assert dets[0].status == "PRESENT"
    assert dets[0].condition_status == "DAMAGED_OR_DEFACED"
    assert summary.absent_count == 0
    assert summary.damaged_count == 1
    assert summary.overall_status == "FAIL"


def test_unobservable_empty_and_small_components_never_pass() -> None:
    cad = np.zeros((200, 200), dtype=np.uint8)
    cad_edges = np.zeros((200, 200), dtype=np.uint8)
    real = np.zeros((200, 200, 3), dtype=np.uint8)
    small_m = np.zeros((200, 200), dtype=np.uint8)
    small_m[10:15, 10:15] = 255

    comps = [
        _make_comp(1, "empty_nut", 1, None, (0, 0, 0, 0), is_empty=True),
        _make_comp(2, "tiny_sliver", 2, small_m, (10, 10, 5, 5), is_empty=False),
    ]
    reg = RegistrationResult(status="GOOD", method_used="TEST", homography=np.eye(3), inv_homography=np.eye(3), warped_real_to_cad=real, warped_cad_to_real=None, ecc_correlation=0.8)
    cfg = DetectionConfig()
    dets = detect_components(cad, cad_edges, comps, reg, 1.0, cfg)
    classify_components(dets, reg, cfg)
    summary = compute_assembly_summary("UNOBS_TEST", dets, reg)

    assert dets[0].status == "NOT_OBSERVABLE"
    assert dets[1].status == "NOT_OBSERVABLE"
    assert summary.not_observable_count == 2
    assert summary.overall_status == "REVIEW REQUIRED"


def test_poor_registration_downgrades_to_uncertain() -> None:
    cad = np.zeros((200, 200), dtype=np.uint8)
    cad_edges = np.zeros((200, 200), dtype=np.uint8)
    m = np.zeros((200, 200), dtype=np.uint8)
    m[50:120, 50:120] = 255
    comps = [_make_comp(1, "plate", 1, m, (50, 50, 70, 70))]
    reg = RegistrationResult(status="POOR", method_used="ECC", homography=np.eye(3), inv_homography=np.eye(3), warped_real_to_cad=np.zeros((200, 200, 3), dtype=np.uint8), warped_cad_to_real=None, ecc_correlation=0.25)
    cfg = DetectionConfig()
    dets = detect_components(cad, cad_edges, comps, reg, 1.0, cfg)
    classify_components(dets, reg, cfg)
    summary = compute_assembly_summary("POOR_REG", dets, reg)

    assert dets[0].status == "UNCERTAIN"
    assert summary.overall_status == "REVIEW REQUIRED"
