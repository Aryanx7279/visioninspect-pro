"""Central configuration for VISIONINSPECT PRO."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR_DEFAULT = PROJECT_ROOT / "dataset"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ANNOTATED_DIR = OUTPUTS_DIR / "annotated"
REPORTS_DIR = OUTPUTS_DIR / "reports"
HEATMAPS_DIR = OUTPUTS_DIR / "heatmaps"
METADATA_DIR = OUTPUTS_DIR / "metadata"


@dataclass
class PreprocessingConfig:
    """Configurable preprocessing pipeline settings."""

    normalize_resolution: bool = True
    max_dimension: int = 1600
    grayscale: bool = True
    gaussian_denoise: bool = True
    gaussian_kernel: int = 5
    clahe_enhance: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    edge_detection: bool = True
    canny_low: int = 40
    canny_high: int = 120
    color_normalization: bool = False
    background_suppression: bool = True


@dataclass
class RegistrationConfig:
    """Configurable CAD-to-Real registration settings."""

    method: str = "AUTO"  # AUTO, ORB_HOMOGRAPHY, ECC, ORB_PLUS_ECC
    orb_n_features: int = 4000
    lowe_ratio: float = 0.75
    ransac_reproj_thresh: float = 5.0
    min_good_matches: int = 12
    min_inliers: int = 10
    min_inlier_ratio_good: float = 0.35
    min_inlier_ratio_acceptable: float = 0.20
    max_reproj_error_good: float = 4.5
    max_reproj_error_acceptable: float = 9.0
    enable_ecc_refinement: bool = True
    ecc_iterations: int = 150
    ecc_eps: float = 1e-5
    mask_cad_foreground: bool = True


@dataclass
class DetectionConfig:
    """Configurable hybrid component presence detection settings."""

    min_inspectable_area_px: int = 450
    min_inspectable_bbox_px: int = 18
    search_margin_ratio: float = 0.20
    search_margin_min_px: int = 16
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "edge_iou": 0.50,
            "ssim": 0.20,
            "template_match": 0.15,
            "gradient_corr": 0.10,
            "contour_sim": 0.05,
        }
    )
    present_threshold: float = 0.46
    absent_threshold: float = 0.32
    min_sharpness_laplacian: float = 15.0
    occlusion_entropy_min: float = 1.2


@dataclass
class DeviationConfig:
    """Configurable 2D image-space deviation thresholds."""

    max_centroid_shift_px: float = 22.0
    max_bbox_size_diff_ratio: float = 0.45
    max_area_diff_ratio: float = 0.50
    max_orientation_diff_deg: float = 20.0


@dataclass
class InspectionConfig:
    """Top-level configuration bundle for a full inspection run."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    deviation: DeviationConfig = field(default_factory=DeviationConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
