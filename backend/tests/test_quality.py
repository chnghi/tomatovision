from pathlib import Path

import cv2
import numpy as np

from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    du_doan_chat_luong_deep,
)


def test_du_doan_chat_luong_deep_mask_nho():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    mask = np.zeros((50, 50), dtype=np.uint8)
    kq = du_doan_chat_luong_deep(img, mask)
    assert kq["nhan"] == "UNCERTAIN"
    assert kq["p_rotten"] == 0.0


def test_du_doan_chat_luong_deep_thuan():
    if not DEFAULT_DEEP_QUALITY_PATH.exists():
        return

    mau_tuoi = (
        Path(__file__).resolve().parents[2] / "outputs/demo_samples/ripe_1_test_2_27.png"
    )
    if not mau_tuoi.exists():
        return
    img = cv2.imread(str(mau_tuoi))
    mask = np.full(img.shape[:2], 255, dtype=np.uint8)
    kq = du_doan_chat_luong_deep(img, mask)
    assert kq["nhan"] in ("Fresh", "Rotten")
    assert "p_rotten" in kq
    assert 0.0 <= float(kq["p_rotten"]) <= 1.0
    assert kq["nguon_quyet_dinh"] == "deep_model"
