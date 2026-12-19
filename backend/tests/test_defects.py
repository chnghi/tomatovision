import cv2
import numpy as np
import pytest

from backend.vision.defects import (
    phat_hien_vung_choi,
    tinh_do_lech_mau_lab,
    vung_nghi_loi,
)


def _tao_ca_chua_mau(kich_thuoc: int = 160, mau_bgr=(35, 45, 205)):
    """Tạo ảnh tổng hợp một trái cà chua tròn đều trên nền sáng."""
    img = np.full((kich_thuoc, kich_thuoc, 3), (220, 220, 220), dtype=np.uint8)
    mask = np.zeros((kich_thuoc, kich_thuoc), dtype=np.uint8)
    tam = (kich_thuoc // 2, kich_thuoc // 2)
    ban_kinh = kich_thuoc // 3
    cv2.circle(img, tam, ban_kinh, mau_bgr, -1)
    cv2.circle(mask, tam, ban_kinh, 255, -1)
    return img, mask


def test_qua_sach_ty_le_loi_bang_khong():
    img, mask = _tao_ca_chua_mau()
    kq = vung_nghi_loi(img, mask)

    assert kq["hop_le"] is True
    assert kq["ty_le_loi"] == 0.0
    assert kq["so_vung_nghi_ngo"] == 0
    assert kq["dien_tich_loi_px"] == 0
    assert kq["mask_loi"].shape == mask.shape
    assert kq["mask_loi"].dtype == np.uint8
    assert np.all(kq["mask_loi"][mask == 0] == 0)


def test_phat_hien_vet_tham_den_trong_mask():
    img, mask = _tao_ca_chua_mau()
    # Vẽ vết thâm nâu đậm nằm trong quả
    cv2.circle(img, (80, 80), 14, (20, 30, 45), -1)

    kq = vung_nghi_loi(img, mask)

    assert kq["hop_le"] is True
    assert 0.0 < kq["ty_le_loi"] < 40.0
    assert kq["so_vung_nghi_ngo"] >= 1
    assert kq["mask_loi"][80, 80] == 255
    # Mask lỗi tuyệt đối không vượt ra ngoài mask quả
    assert np.all(kq["mask_loi"][mask == 0] == 0)


def test_phat_hien_vet_moc_xam():
    img, mask = _tao_ca_chua_mau()
    # Vẽ vùng mốc xám nhạt (độ bão hòa thấp, độ sáng trung bình - không phải chói)
    cv2.circle(img, (75, 85), 14, (145, 148, 142), -1)

    kq = vung_nghi_loi(img, mask)

    assert kq["hop_le"] is True
    assert kq["ty_le_loi"] > 0.0
    assert kq["mask_loi"][85, 75] == 255
    assert np.all(kq["mask_loi"][mask == 0] == 0)


def test_phat_hien_vung_nhan_nham_be_mat():
    img, mask = _tao_ca_chua_mau()
    # Tạo vùng nhăn/sần bằng các nếp sáng tối rộng 2 px trong phạm vi quả
    for y in range(66, 94):
        for x in range(66, 94):
            img[y, x] = (30, 40, 235) if (x // 2) % 2 == 0 else (20, 30, 120)

    kq = vung_nghi_loi(img, mask)
    assert kq["hop_le"] is True
    assert kq["ty_le_loi"] > 0.0
    assert kq["mask_loi"][80, 80] == 255
    assert np.all(kq["mask_loi"][mask == 0] == 0)


def test_khong_nham_diem_choi_sang_thanh_loi():
    img, mask = _tao_ca_chua_mau()
    # Vẽ điểm chói sáng trắng (S ~ 0, V = 250)
    cv2.circle(img, (65, 65), 10, (250, 250, 250), -1)

    choi = phat_hien_vung_choi(img, mask=mask)
    assert choi[65, 65] == 255

    kq = vung_nghi_loi(img, mask)
    assert kq["hop_le"] is True
    assert kq["mask_loi"][65, 65] == 0
    assert kq["ty_le_loi"] == 0.0


def test_mask_loi_khong_tran_ra_ngoai_khi_nen_toi():
    img, mask = _tao_ca_chua_mau()
    # Đặt nền đen hoàn toàn để kiểm chứng mask lỗi không bám theo nền
    img[mask == 0] = (5, 5, 5)
    cv2.circle(img, (80, 80), 12, (15, 20, 30), -1)

    kq = vung_nghi_loi(img, mask)
    assert kq["hop_le"] is True
    assert np.count_nonzero(kq["mask_loi"][mask == 0]) == 0


def test_mask_rong_tra_trang_thai_khong_tinh_duoc():
    img, _ = _tao_ca_chua_mau()
    mask_rong = np.zeros(img.shape[:2], dtype=np.uint8)

    kq = vung_nghi_loi(img, mask_rong)
    assert kq["hop_le"] is False
    assert kq["ty_le_loi"] is None
    assert kq["dien_tich_qua_px"] == 0
    assert np.count_nonzero(kq["mask_loi"]) == 0


def test_tinh_do_lech_mau_lab_bang_khong_voi_mau_dong_nhat():
    img, mask = _tao_ca_chua_mau()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    delta_e, _ = tinh_do_lech_mau_lab(lab, mask > 0)
    assert np.allclose(delta_e[mask > 0], 0.0, atol=1e-4)


def test_dau_vao_khong_hop_le():
    img, mask = _tao_ca_chua_mau()
    with pytest.raises(ValueError):
        vung_nghi_loi(np.zeros((10, 10), dtype=np.uint8), mask[:10, :10])
    with pytest.raises(ValueError):
        vung_nghi_loi(img, np.zeros((50, 50), dtype=np.uint8))
