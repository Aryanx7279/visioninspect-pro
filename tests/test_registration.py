"""Unit tests for CAD-to-Real registration success and failure handling."""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import RegistrationConfig
from src.image_registration import register_cad_to_real


def test_registration_success_on_synthetic_shifted_scene() -> None:
    cad = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.rectangle(cad, (60, 60), (240, 240), (180, 140, 80), -1)
    cv2.circle(cad, (100, 100), 18, (240, 200, 60), -1)
    cv2.circle(cad, (200, 100), 18, (240, 200, 60), -1)
    cv2.circle(cad, (150, 190), 22, (240, 200, 60), -1)

    M = np.float32([[1, 0, 6], [0, 1, -4]])
    real = cv2.warpAffine(cad, M, (300, 300))

    fg = np.zeros((300, 300), dtype=np.uint8)
    fg[60:240, 60:240] = 255

    cad_g = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY)
    real_g = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    cfg = RegistrationConfig(method="ECC")
    res = register_cad_to_real(cad, real, cad_g, real_g, fg, cfg)
    assert res.status in {"GOOD", "ACCEPTABLE"}
    assert res.warped_real_to_cad is not None


def test_registration_failure_on_blank_image() -> None:
    cad = np.zeros((200, 200, 3), dtype=np.uint8)
    real = np.zeros((200, 200, 3), dtype=np.uint8)
    cad_g = np.zeros((200, 200), dtype=np.uint8)
    real_g = np.zeros((200, 200), dtype=np.uint8)
    cfg = RegistrationConfig(method="ORB_HOMOGRAPHY")
    res = register_cad_to_real(cad, real, cad_g, real_g, None, cfg)
    assert res.status == "FAILED"
    assert res.homography is None
