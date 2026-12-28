import cv2
import numpy as np
import pytest
from pathlib import Path

from backend.vision.deep_quality import DEFAULT_DEEP_QUALITY_PATH
from backend.vision.deep_seg import DEFAULT_YOLO_SEG_PATH
from backend.vision.ripeness import DEFAULT_MODEL_PATH
from backend.vision.pipeline import (
    _du_doan_do_chin_nhieu_mask,
    nap_cac_mo_hinh,
    phan_tich_toan_dien,
)


def test_du_doan_do_chin_nhieu_mask_rong():
    class _DummyModel:
        classes_ = np.array(["RIPE", "SEMI_RIPE", "UNRIPE"])

        def predict_proba(self, x):
            return np.tile([0.1, 0.2, 0.7], (len(x), 1))

    anh = np.full((64, 64, 3), 100, dtype=np.uint8)
    mask_rong = np.zeros((64, 64), dtype=np.uint8)
    goi = {
        "model": _DummyModel(),
        "feature_columns": ["lab_a_mean"],
        "classes": ["RIPE", "SEMI_RIPE", "UNRIPE"],
    }
    kq = _du_doan_do_chin_nhieu_mask(anh, [mask_rong], goi)
    assert len(kq) == 1
    assert kq[0]["nhan"] == "UNCERTAIN"
    assert kq[0]["is_uncertain"] is True


def test_pipeline_anh_trong_loi():
    with pytest.raises(ValueError):
        phan_tich_toan_dien(np.array([], dtype=np.uint8))


def test_pipeline_end_to_end():
    if not all(p.exists() for p in (DEFAULT_MODEL_PATH, DEFAULT_YOLO_SEG_PATH, DEFAULT_DEEP_QUALITY_PATH)):
        pytest.skip("Thiếu checkpoint cục bộ để kiểm thử end-to-end")
    cac_mh = nap_cac_mo_hinh()

    anh_xam = np.full((120, 120, 3), 128, dtype=np.uint8)
    kq_xam = phan_tich_toan_dien(anh_xam, models=cac_mh)
    assert kq_xam["do_chin"]["nhan"] == "UNCERTAIN"
    assert kq_xam["chat_luong"]["nhan"] == "UNCERTAIN"
    assert kq_xam["tong_ms"] > 0

    mau = Path(__file__).resolve().parents[2] / "outputs/demo_samples/ripe_1_test_2_27.png"
    if mau.exists():
        anh = cv2.imread(str(mau))
        kq = phan_tich_toan_dien(anh, models=cac_mh)
        assert kq["hinh_hoc"]["dien_tich_px2"] > 0
        assert kq["hinh_hoc"]["duong_kinh_px"] > 0
        assert kq["do_chin"]["nhan"] in ("UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN")
        assert kq["chat_luong"]["nhan"] in ("Fresh", "Rotten", "UNCERTAIN")
        assert set(kq["anh_trung_gian"].keys()) == {
            "anh_goc",
            "mask",
            "tach_nen",
        }
