import numpy as np

from backend.vision.defects import khu_choi_inpaint, phat_hien_khuyet_tat


def test_khu_choi_inpaint_phuc_hoi_mau_vo():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:85, 15:85] = 255
    img[mask > 0] = (20, 25, 200)
    img[45:55, 45:55] = (250, 250, 255)

    sach = khu_choi_inpaint(img, mask)
    assert sach[50, 50, 2] > 170
    assert sach[50, 50, 0] < 60


def test_phat_hien_khuyet_tat_tren_vet_den():
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:100, 20:100] = 255
    img[mask > 0] = (20, 25, 200)
    img[45:70, 45:70] = (15, 18, 22)

    kq = phat_hien_khuyet_tat(img, mask, dt_min=15)
    assert kq["so_vung"] >= 1
    assert kq["ty_le_pct"] > 0.0
    assert kq["ty_le_tham_den_pct"] > 5.0
    assert kq["mask_nghi_ngo"].shape == mask.shape
    assert kq["overlay"].shape == img.shape


def test_phat_hien_khuyet_tat_bo_qua_choi_sang_va_vien_mo():
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:100, 20:100] = 255
    img[mask > 0] = (20, 25, 200)
    # Viền mờ quanh đốm chói sáng (S <= 70, V >= 205)
    img[43:62, 43:62] = (165, 175, 220)
    img[46:59, 46:59] = (245, 245, 250)

    kq = phat_hien_khuyet_tat(img, mask, dt_min=15)
    assert kq["so_vung"] == 0
    assert kq["ty_le_pct"] == 0.0
    assert kq["ty_le_tham_den_pct"] == 0.0
