"""Module TV-07: Khoanh vùng nghi ngờ khuyết tật trên bề mặt trái cà chua.

Nguyên lý xử lý ảnh số truyền thống:
1. Phát hiện và loại bỏ vùng chói sáng (specular highlight) trong không gian HSV
   để không nhầm điểm phản xạ ánh sáng thành vùng mốc trắng.
2. So sánh từng điểm ảnh bên trong mask quả với màu sắc/độ sáng đại diện
   (trung vị trong không gian CIELAB và HSV) của chính trái cà chua đó.
3. Kết hợp bốn dấu hiệu bất thường trực quan:
   - Vùng tối / thâm / bầm (độ sáng L* giảm sâu so với bề mặt quả hoặc rất tối).
   - Vùng nâu / úng / mất sắc tố (độ bão hòa giảm kèm lệch màu Lab rõ).
   - Vùng mốc trắng / xám bất thường (độ bão hòa rất thấp nhưng không phải chói).
   - Vùng nhăn / nứt / dập bề mặt (biên độ Laplacian cục bộ cao bất thường).
4. Làm sạch bằng phép toán hình thái học (Opening, Closing), loại nhiễu nhỏ
   và cắt gọn tuyệt đối theo mask quả để mask lỗi không bao giờ tràn ra nền.

Lưu ý phạm vi:
- Kết quả chỉ là "vùng nghi ngờ bất thường" quan sát được trên ảnh 2D,
  không phải kết luận bệnh học hay phân loại hư hỏng cấp toàn ảnh.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.vision.segmentation import dong_anh, mo_anh

CANH_BAO_MAC_DINH = (
    "Vùng khoanh chỉ là khu vực nghi ngờ bất thường về màu/độ sáng trên mặt "
    "nhìn thấy, không phải kết luận bệnh học; có thể bị ảnh hưởng bởi cuống, "
    "bóng đổ hoặc vùng chuyển màu tự nhiên."
)


def _kiem_tra_anh_va_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Kiểm tra hợp lệ ảnh BGR uint8 và mask 2D cùng kích thước."""
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải là mảng 3 kênh BGR kiểu uint8")
    if mask is None or mask.size == 0:
        raise ValueError("Mask đầu vào rỗng")
    if mask.ndim != 2:
        raise ValueError("Mask phải là mảng 2D")
    if mask.shape != img.shape[:2]:
        raise ValueError(
            f"Kích thước ảnh {img.shape[:2]} không khớp mask {mask.shape}"
        )
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def phat_hien_vung_choi(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    nguong_s: int = 45,
    nguong_v: int = 225,
    gian_px: int = 3,
) -> np.ndarray:
    """Phát hiện vùng phản xạ chói sáng (độ bão hòa thấp, độ sáng rất cao).

    Trong không gian HSV (OpenCV: S, V thuộc [0, 255]), điểm chói do đèn chiếu
    lên vỏ cà chua bóng thường có S <= nguong_s và V >= nguong_v.
    """
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải là mảng 3 kênh BGR kiểu uint8")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    kenh_s = hsv[:, :, 1]
    kenh_v = hsv[:, :, 2]

    choi = np.where((kenh_s <= nguong_s) & (kenh_v >= nguong_v), 255, 0).astype(
        np.uint8
    )

    mask_qua = _kiem_tra_anh_va_mask(img, mask) if mask is not None else None
    if mask_qua is not None:
        # Cắt theo mask trước khi giãn để nền trắng ngoài quả không tràn vào biên quả
        choi = cv2.bitwise_and(choi, mask_qua)

    if gian_px >= 3 and gian_px % 2 == 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (gian_px, gian_px)
        )
        choi = cv2.dilate(choi, kernel, iterations=1)

    if mask_qua is not None:
        choi = cv2.bitwise_and(choi, mask_qua)

    return choi


def tinh_do_lech_mau_lab(
    lab: np.ndarray, vung_tham_chieu: np.ndarray
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Tính khoảng cách màu Euclidean (Delta E trong CIELAB) so với màu trung vị.

    Dùng trung vị (median) thay vì trung bình để màu đại diện của quả không bị
    kéo lệch khi quả có vết thối hoặc bóng đổ chiếm diện tích đáng kể.
    """
    lab_f = lab.astype(np.float32)
    px_ref = lab_f[vung_tham_chieu]
    med_l = float(np.median(px_ref[:, 0]))
    med_a = float(np.median(px_ref[:, 1]))
    med_b = float(np.median(px_ref[:, 2]))

    dl = lab_f[:, :, 0] - med_l
    da = lab_f[:, :, 1] - med_a
    db = lab_f[:, :, 2] - med_b
    delta_e = np.sqrt(dl * dl + da * da + db * db)
    return delta_e, (med_l, med_a, med_b)


def _loai_thanh_phan_nho(
    mask_nhi_phan: np.ndarray, dien_tich_toi_thieu: int
) -> tuple[np.ndarray, int]:
    """Giữ lại các vùng liên thông có diện tích >= dien_tich_toi_thieu."""
    so_nhan, nhan, thong_ke, _ = cv2.connectedComponentsWithStats(
        mask_nhi_phan, connectivity=8
    )
    sach = np.zeros_like(mask_nhi_phan)
    dem = 0
    for i in range(1, so_nhan):
        if int(thong_ke[i, cv2.CC_STAT_AREA]) >= dien_tich_toi_thieu:
            sach[nhan == i] = 255
            dem += 1
    return sach, dem


def ve_overlay_loi(
    img: np.ndarray,
    mask_qua: np.ndarray,
    mask_loi: np.ndarray,
    mask_choi: np.ndarray | None = None,
) -> np.ndarray:
    """Vẽ ảnh overlay trực quan: biên quả màu xanh lá, vùng nghi ngờ màu vàng-đỏ."""
    overlay = img.copy()

    # Phủ bán trong suốt màu vàng cam lên vùng nghi ngờ khuyết tật
    if np.any(mask_loi > 0):
        lop_phu = overlay.copy()
        lop_phu[mask_loi > 0] = (0, 215, 255)  # BGR vàng đậm dễ quan sát
        overlay = cv2.addWeighted(lop_phu, 0.45, overlay, 0.55, 0.0)

        vien_loi, _ = cv2.findContours(
            mask_loi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, vien_loi, -1, (0, 0, 255), 2)

    # Đánh dấu nhẹ vùng chói bằng đường viền xanh dương nhạt (nếu có)
    if mask_choi is not None and np.any(mask_choi > 0):
        vien_choi, _ = cv2.findContours(
            mask_choi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, vien_choi, -1, (255, 220, 0), 1)

    # Vẽ biên ngoài của mask quả để kiểm chứng vùng nghi ngờ không vượt mask
    vien_qua, _ = cv2.findContours(
        mask_qua, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, vien_qua, -1, (0, 200, 0), 2)

    return overlay


def vung_nghi_loi(
    img: np.ndarray,
    mask: np.ndarray,
    mask_choi: np.ndarray | None = None,
    bo_vien_px: int = 2,
    ty_le_nhieu_nho: float = 0.004,
) -> dict[str, Any]:
    """Khoanh vùng nghi ngờ khuyết tật trên bề mặt trái cà chua.

    Tham số:
        img: Ảnh màu BGR uint8.
        mask: Mask nhị phân 0/255 của trái cà chua (cùng kích thước ảnh).
        mask_choi: Mask vùng chói tùy chọn (nếu None sẽ tự phát hiện).
        bo_vien_px: Số pixel co vào từ mép quả để hạn chế nhiễu viền nền.
        ty_le_nhieu_nho: Tỷ lệ diện tích tối thiểu của một vùng nghi ngờ so với quả.

    Trả về dict gồm:
        hop_le, mask_loi, mask_choi, overlay, ty_le_loi (0..100 hoặc None),
        so_vung_nghi_ngo, dien_tich_loi_px, dien_tich_qua_px,
        delta_e_trung_binh, canh_bao.
    """
    mask_qua = _kiem_tra_anh_va_mask(img, mask)
    dien_tich_qua = int(np.count_nonzero(mask_qua))

    if dien_tich_qua == 0:
        mask_rong = np.zeros(img.shape[:2], dtype=np.uint8)
        return {
            "hop_le": False,
            "mask_loi": mask_rong,
            "mask_choi": mask_rong.copy(),
            "overlay": img.copy(),
            "ty_le_loi": None,
            "so_vung_nghi_ngo": 0,
            "dien_tich_loi_px": 0,
            "dien_tich_qua_px": 0,
            "delta_e_trung_binh": 0.0,
            "canh_bao": "Mask quả rỗng, không thể ước tính vùng nghi ngờ khuyết tật.",
        }

    # Bước 1: Chuẩn bị mask chói sáng nằm trong quả
    if mask_choi is None:
        choi = phat_hien_vung_choi(img, mask=mask_qua)
    else:
        choi = cv2.bitwise_and(_kiem_tra_anh_va_mask(img, mask_choi), mask_qua)

    # Bước 2: Co nhẹ mép mask quả để tránh pixel pha trộn màu nền ở đường biên
    if bo_vien_px > 0 and dien_tich_qua > 100:
        k = 2 * bo_vien_px + 1
        kernel_vien = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask_noi_tai = cv2.erode(mask_qua, kernel_vien, iterations=1)
        if np.count_nonzero(mask_noi_tai) < max(16, int(0.3 * dien_tich_qua)):
            mask_noi_tai = mask_qua
    else:
        mask_noi_tai = mask_qua

    vung_hop_le = (mask_noi_tai > 0) & (choi == 0)
    if not np.any(vung_hop_le):
        vung_hop_le = mask_qua > 0

    # Bước 3: Chuyển sang HSV và CIELAB, làm mờ nhẹ bằng Gaussian để giảm nhiễu hạt
    anh_muot = cv2.GaussianBlur(img, (3, 3), 0)
    hsv = cv2.cvtColor(anh_muot, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(anh_muot, cv2.COLOR_BGR2LAB)

    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    l_chan = lab[:, :, 0].astype(np.float32)
    a_chan = lab[:, :, 1].astype(np.float32)

    # Bước 4: Tính màu đại diện (trung vị), độ lệch màu Lab và độ nhám cục bộ
    delta_e, (med_l, med_a, _) = tinh_do_lech_mau_lab(lab, vung_hop_le)
    med_s = float(np.median(s[vung_hop_le]))

    # Dấu hiệu A: Vùng tối / thâm / dập (giảm sáng mạnh so với mặt quả hoặc tối sâu)
    vung_toi = (
        ((l_chan < med_l - 28.0) & (l_chan < 92.0) & (delta_e > 24.0))
        | ((l_chan < 62.0) & (v < 115.0))
        | ((v < 58.0) & (l_chan < med_l - 18.0))
    )

    # Dấu hiệu B: Vùng nâu / úng / hoại tử (mất sắc đỏ-xanh chuẩn và tối hơn trung vị)
    mat_sac_to = (s < min(95.0, med_s - 35.0)) & (l_chan < med_l - 12.0) & (delta_e > 24.0)
    nau_ung = (
        (h >= 8.0)
        & (h <= 32.0)
        & (v < 130.0)
        & (s < 165.0)
        & (a_chan < med_a - 10.0)
        & (delta_e > 22.0)
    )
    vung_nau = mat_sac_to | nau_ung

    # Dấu hiệu C: Vùng mốc trắng / xám (độ bão hòa rất thấp, không phải chói, lệch màu mạnh)
    vung_moc = (s < 38.0) & (v >= 65.0) & (v < 225.0) & (delta_e > 30.0)

    # Dấu hiệu D: Vùng nhăn / nứt / biến dạng bề mặt (năng lượng Laplacian cục bộ cao)
    # Chỉ tính bên trong vùng hợp lệ để mép quả và điểm chói không tạo biên giả
    xam = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_abs = np.abs(cv2.Laplacian(xam, cv2.CV_32F, ksize=3))
    vung_an_toan = cv2.erode(
        vung_hop_le.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    ) > 0
    lap_noi_tai = np.where(vung_an_toan, lap_abs, 0.0).astype(np.float32)
    nham_cuc_bo = cv2.GaussianBlur(lap_noi_tai, (9, 9), 0)
    vung_nham = vung_an_toan & (nham_cuc_bo > 22.0)

    ung_vien = np.where(
        vung_hop_le & (vung_toi | vung_nau | vung_moc | vung_nham), 255, 0
    ).astype(np.uint8)

    # Bước 5: Làm sạch hình thái học (Opening bỏ nhiễu hạt, Closing nối liền vết)
    sach = mo_anh(ung_vien, n=3)
    sach = dong_anh(sach, n=5)

    # Cắt gọn tuyệt đối theo mask quả và loại vùng chói
    sach = cv2.bitwise_and(sach, mask_qua)
    sach[choi > 0] = 0

    # Bước 6: Loại các đốm nhỏ dưới ngưỡng diện tích
    dt_toi_thieu = max(12, int(round(dien_tich_qua * ty_le_nhieu_nho)))
    mask_loi, so_vung = _loai_thanh_phan_nho(sach, dt_toi_thieu)

    dien_tich_loi = int(np.count_nonzero(mask_loi))
    ty_le_loi = float(np.clip(100.0 * dien_tich_loi / dien_tich_qua, 0.0, 100.0))
    delta_e_tb = (
        float(np.mean(delta_e[mask_loi > 0])) if dien_tich_loi > 0 else 0.0
    )

    overlay = ve_overlay_loi(img, mask_qua, mask_loi, mask_choi=choi)

    return {
        "hop_le": True,
        "mask_loi": mask_loi,
        "mask_choi": choi,
        "overlay": overlay,
        "ty_le_loi": round(ty_le_loi, 2),
        "so_vung_nghi_ngo": so_vung,
        "dien_tich_loi_px": dien_tich_loi,
        "dien_tich_qua_px": dien_tich_qua,
        "delta_e_trung_binh": round(delta_e_tb, 2),
        "canh_bao": CANH_BAO_MAC_DINH,
    }
