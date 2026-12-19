import numpy as np
import pytest

from backend.vision.pipeline import nap_cac_mo_hinh, phan_tich_toan_dien


def test_pipeline_anh_trong_loi():
    with pytest.raises(ValueError):
        phan_tich_toan_dien(np.array([], dtype=np.uint8))


def test_pipeline_end_to_end_va_khong_phai_ca_chua():
    cac_mh = nap_cac_mo_hinh()

    anh_xam = np.full((120, 120, 3), 128, dtype=np.uint8)
    kq_xam = phan_tich_toan_dien(anh_xam, models=cac_mh)
    assert kq_xam["do_chin"]["nhan"] == "UNCERTAIN"
    assert kq_xam["chat_luong"]["nhan"] == "UNCERTAIN"
    assert kq_xam["tong_ms"] > 0

    anh_do = np.zeros((120, 120, 3), dtype=np.uint8)
    anh_do[:, :] = (25, 25, 25)
    anh_do[20:100, 20:100] = (20, 30, 210)
    kq_do = phan_tich_toan_dien(anh_do, px_cm=30.0, models=cac_mh)
    assert "dien_tich_cm2" in kq_do["hinh_hoc"]
    assert set(kq_do["anh_trung_gian"].keys()) == {
        "anh_goc",
        "mask",
        "tach_nen",
        "overlay_khuyet_tat",
    }

    # Tạo ổ thâm đen lớn (> 5% diện tích trái) để kiểm tra hậu kiểm Rotten
    anh_thoi = anh_do.copy()
    anh_thoi[42:75, 42:75] = (12, 12, 22)
    kq_thoi = phan_tich_toan_dien(anh_thoi, models=cac_mh)
    assert kq_thoi["khuyet_tat"]["ty_le_tham_den_pct"] >= 5.0
    assert kq_thoi["chat_luong"]["nhan"] == "Rotten"

    kq_deep = phan_tich_toan_dien(anh_do, models=cac_mh, mode="deep")
    assert kq_deep["mode"] == "deep"
    assert kq_deep["chat_luong"]["nhan"] in ("Fresh", "Rotten", "UNCERTAIN")
    if "deep_quality" in cac_mh:
        assert str(kq_deep["anh_gradcam_b64"]).startswith("data:image/png;base64,")

    with pytest.raises(ValueError):
        phan_tich_toan_dien(anh_do, models=cac_mh, mode="khong_hop_le")
