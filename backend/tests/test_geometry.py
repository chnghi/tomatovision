import numpy as np

from backend.vision.geometry import phan_tich_hinh_hoc


def test_phan_tich_hinh_hoc_hinh_tron_va_cm():
    mask = np.zeros((200, 200), dtype=np.uint8)
    y, x = np.ogrid[:200, :200]
    mask[(x - 100) ** 2 + (y - 100) ** 2 <= 40 ** 2] = 255

    kq = phan_tich_hinh_hoc(mask, px_cm=20.0, ty_le_resize=0.5)
    assert kq["dien_tich_px2"] > 4500
    assert kq["do_tron"] > 0.85
    assert kq["mo_ta_hinh_dang"] == "Tròn đều"
    assert "dien_tich_cm2" in kq
    assert "duong_kinh_cm" in kq
    assert kq["duong_kinh_cm"] > 7.5


def test_phan_tich_hinh_hoc_mask_rong():
    mask = np.zeros((50, 50), dtype=np.uint8)
    kq = phan_tich_hinh_hoc(mask)
    assert kq["dien_tich_px2"] == 0.0
    assert kq["mo_ta_hinh_dang"] == "Không đồng đều"
