"""Evaluation framework and algorithm comparison lab utilities."""

from __future__ import annotations

import time
from typing import Dict, List, Any, Optional

import numpy as np

from config.settings import DetectionConfig
from src.component_detector import ComponentDetectionResult
from src.image_registration import RegistrationResult


def evaluate_against_ground_truth(
    detections: List[ComponentDetectionResult],
    ground_truth: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute Precision, Recall, F1, FPR, FNR, and confusion matrix if ground truth exists.

    ground_truth maps component name -> "PRESENT" | "ABSENT".
    """
    if not ground_truth:
        return {
            "has_ground_truth": False,
            "note": (
                "No machine-readable ground-truth component labels exist in the supplied dataset. "
                "Automated Precision/Recall/F1 validation is therefore limited; visual verification "
                "must be used to confirm component-level accuracy."
            ),
        }

    tp = fp = tn = fn = 0
    for det in detections:
        if det.name not in ground_truth or det.status == "UNCERTAIN":
            continue
        gt = ground_truth[det.name]
        pred = det.status
        if gt == "ABSENT" and pred == "ABSENT":
            tp += 1  # Defect (absent part) correctly detected
        elif gt == "PRESENT" and pred == "ABSENT":
            fp += 1
        elif gt == "PRESENT" and pred == "PRESENT":
            tn += 1
        elif gt == "ABSENT" and pred == "PRESENT":
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "has_ground_truth": True,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def compare_matching_methods(
    detections: List[ComponentDetectionResult],
    config: DetectionConfig,
) -> List[Dict[str, Any]]:
    """Compare individual matching methods vs. the combined hybrid model on observable parts."""
    observable = [d for d in detections if d.is_observable]
    methods = [
        ("ORB Local Features", "orb_local", "Fast binary keypoints; fails on smooth/painted metal with CAD-to-Real color shift."),
        ("Edge Template Matching", "template_match", "Captures local spatial edge pattern; sensitive to scale/perspective distortion."),
        ("Masked SSIM", "ssim", "Measures structural luminance correlation; can be fooled by uniform background or empty holes."),
        ("Contour Shape Matching", "contour_sim", "Scale/rotation-invariant Hu moments; sensitive to fragmented Canny contours."),
        ("Edge IoU (Geometric)", "edge_iou", "Domain-invariant geometric boundary recall; strong across color/material changes."),
        ("Combined Hybrid Model", "combined", "Weighted multi-cue fusion with visibility & registration guards."),
    ]

    rows: List[Dict[str, Any]] = []
    for label, key, notes in methods:
        t0 = time.perf_counter()
        if key == "combined":
            vals = [d.combined_score for d in observable]
        else:
            vals = [d.scores.get(key, 0.0) for d in observable]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        present_est = sum(1 for v in vals if v >= config.present_threshold)
        absent_est = sum(1 for v in vals if v < config.absent_threshold)
        uncertain_est = len(vals) - present_est - absent_est

        rows.append(
            {
                "method": label,
                "mean_score": round(float(np.mean(vals)), 4) if vals else 0.0,
                "min_score": round(float(np.min(vals)), 4) if vals else 0.0,
                "max_score": round(float(np.max(vals)), 4) if vals else 0.0,
                "present_count": present_est,
                "absent_count": absent_est,
                "uncertain_count": uncertain_est,
                "eval_time_ms": round(elapsed_ms, 3),
                "strengths_limitations": notes,
            }
        )
    return rows
