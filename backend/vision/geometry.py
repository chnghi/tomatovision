import math
import cv2
import numpy as np

from backend.vision.segmentation import lay_contour


def phan_tich_hinh_hoc(
    mask: np.ndarray,
    px_cm: float | None = None,
    ty_le_resize: float = 1.0,
) -> dict[str, object]:
    nhi_phan = np.where(mask > 0, 255, 0).astype(np.uint8)
    contour = lay_contour(nhi_phan)
    if contour is None:
        return {
            "dien_tich_px2": 0.0,
            "chu_vi_px": 0.0,
            "duong_kinh_px": 0.0,
            "truc_lon_px": 0.0,
            "truc_nho_px": 0.0,
            "do_tron": 0.0,
            "do_lech_tam": 0.0,
            "do_loi": 0.0,
            "ty_le_truc": 0.0,
            "mo_ta_hinh_dang": "Không đồng đều",
        }

    dt = float(cv2.contourArea(contour))
    cv = float(cv2.arcLength(contour, True))
    dk = math.sqrt(4.0 * dt / math.pi) if dt > 0.0 else 0.0

    if len(contour) >= 5:
        _, (w_e, h_e), _ = cv2.fitEllipse(contour)
        truc_lon = float(max(w_e, h_e))
        truc_nho = float(min(w_e, h_e))
    else:
        _, (w_r, h_r), _ = cv2.minAreaRect(contour)
        truc_lon = float(max(w_r, h_r))
        truc_nho = float(min(w_r, h_r))

    do_tron = (4.0 * math.pi * dt / (cv * cv)) if cv > 0.0 else 0.0
    ty_le_truc = (truc_lon / truc_nho) if truc_nho > 0.0 else 1.0

    if truc_lon > 0.0 and truc_nho <= truc_lon:
        do_lech_tam = math.sqrt(max(0.0, 1.0 - (truc_nho / truc_lon) ** 2))
    else:
        do_lech_tam = 0.0

    dt_loi = float(cv2.contourArea(cv2.convexHull(contour)))
    do_loi = (dt / dt_loi) if dt_loi > 0.0 else 0.0

    if do_tron >= 0.80 and do_loi >= 0.93:
        mo_ta = "Tròn đều"
    elif do_tron >= 0.65 and do_loi >= 0.88:
        mo_ta = "Tương đối đều"
    else:
        mo_ta = "Không đồng đều"

    kq: dict[str, object] = {
        "dien_tich_px2": round(dt, 2),
        "chu_vi_px": round(cv, 2),
        "duong_kinh_px": round(dk, 2),
        "truc_lon_px": round(truc_lon, 2),
        "truc_nho_px": round(truc_nho, 2),
        "do_tron": round(do_tron, 4),
        "do_lech_tam": round(do_lech_tam, 4),
        "do_loi": round(do_loi, 4),
        "ty_le_truc": round(ty_le_truc, 4),
        "mo_ta_hinh_dang": mo_ta,
    }

    if px_cm is not None and px_cm > 0.0 and ty_le_resize > 0.0:
        s = px_cm * ty_le_resize
        kq.update(
            {
                "dien_tich_cm2": round(dt / (s * s), 3),
                "chu_vi_cm": round(cv / s, 3),
                "duong_kinh_cm": round(dk / s, 3),
                "truc_lon_cm": round(truc_lon / s, 3),
                "truc_nho_cm": round(truc_nho / s, 3),
            }
        )

    return kq
