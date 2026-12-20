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


def test_defect_fusion_ghi_de_rotten():
    if not DEFAULT_DEEP_QUALITY_PATH.exists():
        return
    import cv2
    from pathlib import Path

    mau_tuoi = Path(__file__).resolve().parents[2] / "outputs/demo_samples/ripe_1_test_2_27.png"
    if not mau_tuoi.exists():
        return
    img = cv2.imread(str(mau_tuoi))
    mask = np.full(img.shape[:2], 255, dtype=np.uint8)
    kq_lanh = du_doan_chat_luong_deep(
        img,
        mask,
        kq_khuyet_tat={"ty_le_pct": 6.5, "ty_le_tham_den_pct": 0.0},
    )
    assert kq_lanh["nhan"] == "Fresh"

    import torch

    class _MockNet45(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[0.2, 0.0]], dtype=torch.float32)

    kq_ai_nghi = du_doan_chat_luong_deep(
        img,
        mask,
        model_bundle={
            "net": _MockNet45(),
            "device": torch.device("cpu"),
            "classes": ["Fresh", "Rotten"],
        },
        kq_khuyet_tat={"ty_le_pct": 0.5, "ty_le_tham_den_pct": 0.0},
    )
    assert kq_ai_nghi["nhan"] == "Rotten"
    assert kq_ai_nghi["nguon_quyet_dinh"] == "defect_fusion"

    class _MockNet25(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[1.1, 0.0]], dtype=torch.float32)

    kq_loi = du_doan_chat_luong_deep(
        img,
        mask,
        model_bundle={
            "net": _MockNet25(),
            "device": torch.device("cpu"),
            "classes": ["Fresh", "Rotten"],
        },
        kq_khuyet_tat={"ty_le_pct": 1.0, "ty_le_tham_den_pct": 0.9},
    )
    assert kq_loi["nhan"] == "Rotten"
    assert kq_loi["nguon_quyet_dinh"] == "defect_fusion"
    assert kq_loi["do_tin_cay"] >= 0.65
