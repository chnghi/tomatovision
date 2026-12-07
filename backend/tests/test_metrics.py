import numpy as np
import pytest

from backend.vision.metrics import tinh_iou, tinh_dice
from backend.vision.metrics import (
    tinh_boundary_f1,
    sai_so_dien_tich
)

def test_mask_giong_nhau():
    a = np.array([[0, 255], [255, 0]])

    assert tinh_iou(a, a) == 1
    assert tinh_dice(a, a) == 1


def test_mask_khong_giao():
    a = np.array([[255, 0]])
    b = np.array([[0, 255]])

    assert tinh_iou(a, b) == 0
    assert tinh_dice(a, b) == 0


def test_mask_giao_mot_phan():
    a = np.array([[255, 255, 0]])
    b = np.array([[0, 255, 255]])

    assert tinh_iou(a, b) == pytest.approx(1 / 3)
    assert tinh_dice(a, b) == pytest.approx(0.5)


def test_mask_rong():
    a = np.zeros((5, 5), dtype=np.uint8)

    assert tinh_iou(a, a) == 1
    assert tinh_dice(a, a) == 1


def test_mask_khac_kich_thuoc():
    a = np.zeros((5, 5))
    b = np.zeros((10, 10))

    with pytest.raises(ValueError):
        tinh_iou(a, b)

    with pytest.raises(ValueError):
        tinh_dice(a, b)


def test_boundary_f1_giong_nhau():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255

    assert tinh_boundary_f1(mask, mask) == pytest.approx(1.0)


def test_boundary_f1_rong():
    a = np.zeros((20, 20), dtype=np.uint8)
    b = np.ones((20, 20), dtype=np.uint8) * 255

    assert tinh_boundary_f1(a, b) == 0.0


def test_sai_so_dien_tich():
    gt = np.zeros((10, 10), dtype=np.uint8)
    pred = np.zeros((10, 10), dtype=np.uint8)

    gt[:2, :2] = 255
    pred[:3, :3] = 255

    assert sai_so_dien_tich(pred, gt) == pytest.approx(1.25)


def test_sai_so_dien_tich_giong_nhau():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:8, 2:8] = 255

    assert sai_so_dien_tich(mask, mask) == 0.0

def test_boundary_f1_full_mask():
    mask = np.full((20, 20), 255, dtype=np.uint8)

    result = tinh_boundary_f1(mask, mask)

    assert result == pytest.approx(1.0)
    assert np.isfinite(result)


def test_boundary_f1_mask_cham_bien():
    gt = np.zeros((20, 20), dtype=np.uint8)
    gt[0:15, 0:15] = 255

    result = tinh_boundary_f1(gt, gt)

    assert result == pytest.approx(1.0)
    assert np.isfinite(result)
