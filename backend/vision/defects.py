import cv2
import numpy as np


def khu_choi_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fg = mask > 0
    if not np.any(fg):
        return img.copy()

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    choi = np.where(
        fg & (hsv[:, :, 1] <= 115) & (hsv[:, :, 2] >= 175), 255, 0
    ).astype(np.uint8)
    if not np.any(choi):
        return img.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    choi = cv2.dilate(choi, kernel, iterations=1)
    return cv2.inpaint(img, choi, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def phat_hien_khuyet_tat(
    img: np.ndarray,
    mask: np.ndarray,
    dt_min: int = 15,
) -> dict[str, object]:
    fg = mask > 0
    overlay = img.copy()
    mask_rong = np.zeros(img.shape[:2], dtype=np.uint8)
    if not np.any(fg):
        return {
            "mask_nghi_ngo": mask_rong,
            "overlay": overlay,
            "so_vung": 0,
            "ty_le_pct": 0.0,
            "ty_le_tham_den_pct": 0.0,
        }

    img_sach = khu_choi_inpaint(img, mask)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_sach = cv2.cvtColor(img_sach, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_sach, cv2.COLOR_BGR2LAB).astype(np.float32)
    xam = cv2.cvtColor(img_sach, cv2.COLOR_BGR2GRAY)

    # Cắt phần cuống nhô ra bằng opening 15x15 và co nhẹ mép 7x7
    fg_u8 = np.where(fg, 255, 0).astype(np.uint8)
    k_cuong = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_mo = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_cuong)
    k_co = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_co = cv2.erode(fg_mo if np.any(fg_mo) else fg_u8, k_co, iterations=1) > 0
    vung_xet = fg_co if np.any(fg_co) else fg

    choi_tho = np.where((hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 180), 255, 0).astype(
        np.uint8
    )
    k_choi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    choi = (cv2.dilate(choi_tho, k_choi, iterations=1) > 0) | (lab[:, :, 0] > 200.0)

    # Nếu trái đang/đã chín (a* > 132), bỏ qua vùng xanh lục của cuống
    med_a_tho = float(np.median(lab[:, :, 1][vung_xet]))
    la_cuong = (
        (med_a_tho > 132.0)
        & (hsv_sach[:, :, 0] >= 35)
        & (hsv_sach[:, :, 0] <= 85)
        & (hsv_sach[:, :, 1] >= 30)
    )

    vung_sach = vung_xet & (~choi) & (~la_cuong)
    vung_mau = vung_sach if np.any(vung_sach) else vung_xet

    med_l = float(np.median(lab[:, :, 0][vung_mau]))
    med_a = float(np.median(lab[:, :, 1][vung_mau]))
    med_b = float(np.median(lab[:, :, 2][vung_mau]))

    lech_lab = np.sqrt(
        (lab[:, :, 0] - med_l) ** 2
        + (lab[:, :, 1] - med_a) ** 2
        + (lab[:, :, 2] - med_b) ** 2
    )
    med_lech = float(np.median(lech_lab[vung_mau]))
    mad_lech = float(np.median(np.abs(lech_lab[vung_mau] - med_lech)))
    ng_lech = max(18.0, med_lech + 2.3 * mad_lech)

    do_toi = med_l - lab[:, :, 0]
    mad_l = float(np.median(np.abs(lab[:, :, 0][vung_mau] - med_l)))
    ng_toi = max(15.0, 2.0 * mad_l)

    lap = np.abs(cv2.Laplacian(xam, cv2.CV_32F, ksize=3))
    med_lap = float(np.median(lap[vung_mau]))
    mad_lap = float(np.median(np.abs(lap[vung_mau] - med_lap)))
    ng_lap = max(10.0, med_lap + 2.2 * mad_lap)

    ung_vien = vung_mau & (
        ((lech_lab > ng_lech) & ((do_toi > ng_toi) | (lap > ng_lap)))
        | (lech_lab > ng_lech * 1.45)
    )

    m_nn = np.where(ung_vien, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_nn = cv2.morphologyEx(m_nn, cv2.MORPH_OPEN, kernel)
    m_nn = cv2.morphologyEx(m_nn, cv2.MORPH_CLOSE, kernel)

    sl, nhan, stats, _ = cv2.connectedComponentsWithStats(m_nn, connectivity=8)
    mask_loc = np.zeros_like(m_nn)
    so_vung = 0
    for i in range(1, sl):
        if int(stats[i, cv2.CC_STAT_AREA]) >= dt_min:
            mask_loc[nhan == i] = 255
            so_vung += 1

    cuong_xanh = (
        (hsv_sach[:, :, 0] >= 35)
        & (hsv_sach[:, :, 0] <= 85)
        & (hsv_sach[:, :, 1] >= 40)
    )
    tham_den = (
        (mask_loc > 0)
        & (~cuong_xanh)
        & ((lab[:, :, 0] < 70.0) | (do_toi > 30.0))
        & (hsv_sach[:, :, 1] < 165)
        & (lech_lab > 20.0)
    )
    m_den = np.where(tham_den, 255, 0).astype(np.uint8)
    m_den = cv2.morphologyEx(m_den, cv2.MORPH_OPEN, kernel)

    if so_vung > 0:
        contours, _ = cv2.findContours(
            mask_loc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

    dt_fg = float(np.count_nonzero(fg))
    dt_ng = float(np.count_nonzero(mask_loc))
    dt_den = float(np.count_nonzero(m_den))
    ty_le_pct = round((dt_ng / dt_fg) * 100.0, 2) if dt_fg > 0.0 else 0.0
    ty_le_tham_den_pct = round((dt_den / dt_fg) * 100.0, 2) if dt_fg > 0.0 else 0.0

    return {
        "mask_nghi_ngo": mask_loc,
        "overlay": overlay,
        "so_vung": so_vung,
        "ty_le_pct": ty_le_pct,
        "ty_le_tham_den_pct": ty_le_tham_den_pct,
    }
