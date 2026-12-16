import cv2
import numpy as np
import pytest

from backend.vision.geometry import hinh_hoc, ve_hinh_hoc


def test_hinh_hoc_mask_hinh_tron():
    mask = np.zeros((300, 300), dtype=np.uint8)
    r = 80
    cv2.circle(mask, (150, 150), r, 255, -1)

    kq = hinh_hoc(mask)
    assert kq["valid"] is True
    assert kq["status"] == "ok"
    assert kq["ellipse_fitted"] is True
    assert kq["calibrated"] is False
    assert kq["area_cm2"] is None
    assert kq["equivalent_diameter_cm"] is None

    expected_area = np.pi * r * r
    assert np.isclose(kq["area_px"], expected_area, rtol=0.03)
    assert np.isclose(kq["equivalent_diameter_px"], 2 * r, rtol=0.03)
    assert np.isclose(kq["major_axis_px"], 2 * r, rtol=0.03)
    assert np.isclose(kq["minor_axis_px"], 2 * r, rtol=0.03)
    assert kq["circularity"] > 0.85
    assert kq["eccentricity"] < 0.2
    assert kq["solidity"] > 0.95
    assert kq["shape_label"] == "Tròn đều"


def test_hinh_hoc_mask_elip():
    mask = np.zeros((300, 300), dtype=np.uint8)
    a, b = 90, 45
    cv2.ellipse(mask, (150, 150), (a, b), 25, 0, 360, 255, -1)

    kq = hinh_hoc(mask)
    assert kq["valid"] is True
    assert kq["ellipse_fitted"] is True

    expected_ecc = np.sqrt(1.0 - (b / a) ** 2)
    assert np.isclose(kq["major_axis_px"], 2 * a, rtol=0.04)
    assert np.isclose(kq["minor_axis_px"], 2 * b, rtol=0.04)
    assert np.isclose(kq["eccentricity"], expected_ecc, atol=0.05)
    assert np.isclose(kq["aspect_ratio"], a / b, rtol=0.05)


def test_hinh_hoc_quy_doi_cm():
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.circle(mask, (120, 120), 60, 255, -1)

    px_per_cm = 20.0
    kq = hinh_hoc(mask, px_per_cm=px_per_cm)
    assert kq["calibrated"] is True
    assert kq["unit_length"] == "cm"
    assert kq["unit_area"] == "cm^2"
    assert np.isclose(kq["equivalent_diameter_cm"], 6.0, rtol=0.03)
    assert np.isclose(kq["area_cm2"], np.pi * 3.0**2, rtol=0.03)

    with pytest.raises(ValueError):
        hinh_hoc(mask, px_per_cm=0.0)
    with pytest.raises(ValueError):
        hinh_hoc(mask, px_per_cm=-5.0)
    with pytest.raises(ValueError):
        hinh_hoc(mask, px_per_cm=float("nan"))


def test_hinh_hoc_mask_rong_va_qua_nho():
    empty = np.zeros((100, 100), dtype=np.uint8)
    kq_empty = hinh_hoc(empty)
    assert kq_empty["valid"] is False
    assert kq_empty["status"] == "empty_mask"
    assert kq_empty["area_px"] == 0.0

    tiny = np.zeros((100, 100), dtype=np.uint8)
    tiny[50:52, 50:52] = 255
    kq_tiny = hinh_hoc(tiny, min_area_px=16)
    assert kq_tiny["valid"] is False
    assert kq_tiny["status"] == "too_small"


def test_ve_hinh_hoc_overlay():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.ellipse(mask, (100, 100), (60, 40), 15, 0, 360, 255, -1)
    img[mask > 0] = (20, 40, 200)

    kq = hinh_hoc(mask)
    overlay = ve_hinh_hoc(img, mask, kq)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8
    assert not np.array_equal(overlay, img)
