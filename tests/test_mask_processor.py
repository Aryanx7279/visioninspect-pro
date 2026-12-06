"""Unit tests for mask processing, empty masks, speck filtering, and preprocessing."""

from __future__ import annotations

import numpy as np

from config.settings import PreprocessingConfig
from src.data_loader import PartMappingEntry
from src.mask_processor import extract_components_from_mask
from src.preprocessing import preprocess_image


def test_extract_components_and_speck_filtering() -> None:
    mask = np.zeros((200, 200, 3), dtype=np.uint8)
    # Main bolt region in Red channel (BGR index 2)
    mask[40:100, 40:100, 2] = 1
    # Stray 2x2 noise speck far away
    mask[5:7, 5:7, 2] = 1

    entries = [
        PartMappingEntry(name="bolt_a", stencil_value=1),
        PartMappingEntry(name="missing_part", stencil_value=2),
    ]
    comps, enc = extract_components_from_mask(mask, entries)
    assert enc == "rgb_red_channel_stencil"
    assert len(comps) == 2

    bolt = comps[0]
    assert not bolt.is_empty
    assert bolt.pixel_area == 3600
    assert bolt.filtered_noise_pixels == 4
    assert bolt.bbox == (40, 40, 60, 60)

    empty = comps[1]
    assert empty.is_empty
    assert empty.pixel_area == 0


def test_preprocessing_preserves_aspect_ratio() -> None:
    img = np.random.randint(0, 255, (1000, 2000, 3), dtype=np.uint8)
    cfg = PreprocessingConfig(normalize_resolution=True, max_dimension=1000)
    out = preprocess_image(img, cfg)
    assert out.bgr.shape[:2] == (500, 1000)
    assert abs(out.scale_factor - 0.5) < 1e-6
    assert out.sharpness_laplacian > 0.0
