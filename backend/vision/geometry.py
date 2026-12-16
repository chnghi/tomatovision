from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.vision.segmentation import lay_contour


def _nhan_xet_hinh_dang(
    circularity: float,
    solidity: float,
    eccentricity: float | None,
) -> tuple[str, str]:
    """Đánh giá mô tả độ tròn và độ đều trên hình chiếu 2D."""
    if circularity >= 0.82 and solidity >= 0.94:
        nhan = "Tròn đều"
        mo_ta = (
            f"Hình chiếu 2D khá tròn và liền nét (Circularity={circularity:.3f}, "
            f"Solidity={solidity:.3f})."
        )
    elif circularity >= 0.68 and solidity >= 0.88:
        nhan = "Tương đối đều"
        mo_ta = (
            f"Hình chiếu 2D tương đối đều, hơi thuôn hoặc gợn nhẹ "
            f"(Circularity={circularity:.3f}, Solidity={solidity:.3f})."
        )
    else:
        nhan = "Không đồng đều"
        mo_ta = (
            f"Hình chiếu 2D lệch tròn hoặc đường viền kém liền mạch "
            f"(Circularity={circularity:.3f}, Solidity={solidity:.3f})."
        )

    if eccentricity is not None:
        mo_ta += f" Độ lệch tâm elip Eccentricity={eccentricity:.3f}."
    mo_ta += " Lưu ý: các chỉ số đo trên hình chiếu 2D, không phải kích thước hay diện tích bề mặt 3D."
    return nhan, mo_ta


def _ket_qua_rong(status: str, area_px: float, px_per_cm: float | None) -> dict[str, Any]:
    return {
        "valid": False,
        "status": status,
        "area_px": float(area_px),
        "contour_area_px": 0.0,
        "perimeter_px": None,
        "equivalent_diameter_px": None,
        "major_axis_px": None,
        "minor_axis_px": None,
        "circularity": None,
        "eccentricity": None,
        "solidity": None,
        "aspect_ratio": None,
        "ellipse_fitted": False,
        "ellipse": None,
        "calibrated": px_per_cm is not None,
        "px_per_cm": float(px_per_cm) if px_per_cm is not None else None,
        "unit_length": "cm" if px_per_cm is not None else "px",
        "unit_area": "cm^2" if px_per_cm is not None else "px^2",
        "area_cm2": None,
        "equivalent_diameter_cm": None,
        "major_axis_cm": None,
        "minor_axis_cm": None,
        "shape_label": "Không xác định",
        "shape_note": "Mask rỗng hoặc vùng đối tượng quá nhỏ, không đủ điều kiện đo hình học.",
    }


def hinh_hoc(
    mask: np.ndarray,
    px_per_cm: float | None = None,
    min_area_px: int = 16,
) -> dict[str, Any]:
    """Tính các chỉ số kích thước và hình dạng 2D từ mask nhị phân 0/255."""
    if px_per_cm is not None:
        px_per_cm = float(px_per_cm)
        if not np.isfinite(px_per_cm) or px_per_cm <= 0.0:
            raise ValueError("px_per_cm must be a positive finite number")

    if mask is None or mask.size == 0:
        return _ket_qua_rong("empty_mask", 0.0, px_per_cm)
    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D grayscale array")

    nhi_phan = np.where(mask > 0, 255, 0).astype(np.uint8)
    dien_tich_px = float(np.count_nonzero(nhi_phan))
    if dien_tich_px == 0.0:
        return _ket_qua_rong("empty_mask", 0.0, px_per_cm)

    contour = lay_contour(nhi_phan)
    if contour is None or dien_tich_px < float(min_area_px):
        return _ket_qua_rong("too_small", dien_tich_px, px_per_cm)

    dt_bien = float(cv2.contourArea(contour))
    chu_vi = float(cv2.arcLength(contour, True))
    if dt_bien <= 0.0 or chu_vi <= 0.0:
        return _ket_qua_rong("degenerate_contour", dien_tich_px, px_per_cm)

    duong_kinh_td = float(np.sqrt(4.0 * dien_tich_px / np.pi))
    do_tron = float(4.0 * np.pi * dt_bien / (chu_vi**2))

    bao_loi = cv2.convexHull(contour)
    dt_loi = float(cv2.contourArea(bao_loi))
    do_dac = float(dt_bien / dt_loi) if dt_loi > 0.0 else 0.0

    truc_dai: float | None = None
    truc_ngan: float | None = None
    do_lech_tam: float | None = None
    ty_le_truc: float | None = None
    da_fit_elip = False
    thong_tin_elip: dict[str, Any] | None = None

    if len(contour) >= 5:
        try:
            (cx, cy), (w_e, h_e), goc = cv2.fitEllipse(contour)
            if (
                np.isfinite(cx)
                and np.isfinite(cy)
                and np.isfinite(w_e)
                and np.isfinite(h_e)
                and np.isfinite(goc)
                and w_e > 0.0
                and h_e > 0.0
            ):
                truc_dai = float(max(w_e, h_e))
                truc_ngan = float(min(w_e, h_e))
                a = truc_dai / 2.0
                b = truc_ngan / 2.0
                do_lech_tam = float(np.sqrt(max(0.0, 1.0 - (b / a) ** 2)))
                ty_le_truc = float(truc_dai / truc_ngan)
                da_fit_elip = True
                thong_tin_elip = {
                    "center": [float(cx), float(cy)],
                    "axes": [float(w_e), float(h_e)],
                    "angle_deg": float(goc),
                }
        except cv2.error:
            da_fit_elip = False

    if not da_fit_elip:
        _, (rw, rh), _ = cv2.minAreaRect(contour)
        if rw > 0.0 and rh > 0.0:
            truc_dai = float(max(rw, rh))
            truc_ngan = float(min(rw, rh))
            ty_le_truc = float(truc_dai / truc_ngan)

    nhan_hinh, ghi_chu = _nhan_xet_hinh_dang(do_tron, do_dac, do_lech_tam)

    da_hieu_chuan = px_per_cm is not None
    dt_cm2 = float(dien_tich_px / (px_per_cm**2)) if da_hieu_chuan else None
    dk_cm = float(duong_kinh_td / px_per_cm) if da_hieu_chuan else None
    truc_dai_cm = (
        float(truc_dai / px_per_cm) if (da_hieu_chuan and truc_dai is not None) else None
    )
    truc_ngan_cm = (
        float(truc_ngan / px_per_cm) if (da_hieu_chuan and truc_ngan is not None) else None
    )

    ket_qua: dict[str, Any] = {
        "valid": True,
        "status": "ok",
        "area_px": dien_tich_px,
        "contour_area_px": dt_bien,
        "perimeter_px": chu_vi,
        "equivalent_diameter_px": duong_kinh_td,
        "major_axis_px": truc_dai,
        "minor_axis_px": truc_ngan,
        "circularity": do_tron,
        "eccentricity": do_lech_tam,
        "solidity": do_dac,
        "aspect_ratio": ty_le_truc,
        "ellipse_fitted": da_fit_elip,
        "ellipse": thong_tin_elip,
        "calibrated": da_hieu_chuan,
        "px_per_cm": px_per_cm,
        "unit_length": "cm" if da_hieu_chuan else "px",
        "unit_area": "cm^2" if da_hieu_chuan else "px^2",
        "area_cm2": dt_cm2,
        "equivalent_diameter_cm": dk_cm,
        "major_axis_cm": truc_dai_cm,
        "minor_axis_cm": truc_ngan_cm,
        "shape_label": nhan_hinh,
        "shape_note": ghi_chu,
    }

    for k, v in ket_qua.items():
        if isinstance(v, float) and not np.isfinite(v):
            raise ValueError(f"Non-finite geometry metric for {k}: {v}")

    return ket_qua


def ve_hinh_hoc(
    img: np.ndarray,
    mask: np.ndarray,
    kq_hinh_hoc: dict[str, Any] | None = None,
) -> np.ndarray:
    """Vẽ contour, elip khớp và trục chính/phụ lên bản sao ảnh BGR."""
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Input image must be a 3-channel uint8 BGR array")

    anh_ve = img.copy()
    if mask is None or mask.size == 0 or mask.shape != img.shape[:2]:
        return anh_ve

    if kq_hinh_hoc is None:
        kq_hinh_hoc = hinh_hoc(mask)

    nhi_phan = np.where(mask > 0, 255, 0).astype(np.uint8)
    contour = lay_contour(nhi_phan)
    if contour is not None:
        cv2.drawContours(anh_ve, [contour], -1, (0, 220, 0), 2)

    elip = kq_hinh_hoc.get("ellipse")
    if kq_hinh_hoc.get("valid") and elip is not None:
        cx, cy = elip["center"]
        w_e, h_e = elip["axes"]
        goc_deg = elip["angle_deg"]
        cv2.ellipse(
            anh_ve,
            ((cx, cy), (w_e, h_e), goc_deg),
            (0, 215, 255),
            2,
        )

        # OpenCV fitEllipse: góc tính theo chiều kim đồng hồ từ trục Y hoặc X tùy trục w_e/h_e
        rad = np.deg2rad(goc_deg)
        dx_w = (w_e / 2.0) * np.cos(rad)
        dy_w = (w_e / 2.0) * np.sin(rad)
        dx_h = -(h_e / 2.0) * np.sin(rad)
        dy_h = (h_e / 2.0) * np.cos(rad)

        if w_e >= h_e:
            mau_w, mau_h = (255, 0, 255), (255, 160, 0)
        else:
            mau_w, mau_h = (255, 160, 0), (255, 0, 255)

        cv2.line(
            anh_ve,
            (int(round(cx - dx_w)), int(round(cy - dy_w))),
            (int(round(cx + dx_w)), int(round(cy + dy_w))),
            mau_w,
            2,
        )
        cv2.line(
            anh_ve,
            (int(round(cx - dx_h)), int(round(cy - dy_h))),
            (int(round(cx + dx_h)), int(round(cy + dy_h))),
            mau_h,
            2,
        )
        cv2.circle(anh_ve, (int(round(cx)), int(round(cy))), 4, (0, 0, 255), -1)

    return anh_ve
