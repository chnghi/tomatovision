import numpy as np

from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    du_doan_chat_luong_deep,
)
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


def test_du_doan_chat_luong_deep_thuan():
    if not DEFAULT_DEEP_QUALITY_PATH.exists():
        return
    import cv2
    from pathlib import Path

    mau_tuoi = Path(__file__).resolve().parents[2] / "outputs/demo_samples/ripe_1_test_2_27.png"
    if not mau_tuoi.exists():
        return
    img = cv2.imread(str(mau_tuoi))
    mask = np.full(img.shape[:2], 255, dtype=np.uint8)
    kq = du_doan_chat_luong_deep(img, mask)
    assert kq["nhan"] in ("Fresh", "Rotten")
    assert "p_rotten" in kq
    assert 0.0 <= float(kq["p_rotten"]) <= 1.0
    assert kq["nguon_quyet_dinh"] == "deep_model"
