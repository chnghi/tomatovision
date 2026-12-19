import numpy as np

from backend.vision.deep_quality import DEFAULT_DEEP_QUALITY_PATH, tao_gradcam_chat_luong
from backend.vision.quality import (
    DEFAULT_QUALITY_MODEL_PATH,
    QUALITY_FEATURE_COLUMNS,
    du_doan_chat_luong,
    trich_dac_trung_chat_luong,
)


def test_trich_dac_trung_chat_luong_du_cot():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:85, 15:85] = 255
    img[mask > 0] = (20, 30, 190)

    dt = trich_dac_trung_chat_luong(img, mask)
    assert set(dt.keys()) == set(QUALITY_FEATURE_COLUMNS)
    assert all(np.isfinite(v) for v in dt.values())


def test_du_doan_chat_luong_mask_nho():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    mask = np.zeros((50, 50), dtype=np.uint8)
    kq = du_doan_chat_luong(img, mask)
    assert kq["nhan"] == "UNCERTAIN"


def test_du_doan_chat_luong_model_da_luu():
    if not DEFAULT_QUALITY_MODEL_PATH.exists():
        return
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:85, 15:85] = 255
    img[mask > 0] = (20, 30, 190)
    kq = du_doan_chat_luong(img, mask)
    assert kq["nhan"] in ("Fresh", "Rotten", "UNCERTAIN")


def test_gradcam_chat_luong_deep():
    if not DEFAULT_DEEP_QUALITY_PATH.exists():
        return
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:85, 15:85] = 255
    img[mask > 0] = (20, 30, 190)
    cam_img = tao_gradcam_chat_luong(img, mask)
    assert cam_img.shape == img.shape
    assert cam_img.dtype == np.uint8
