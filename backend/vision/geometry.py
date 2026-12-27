import math
import cv2
import numpy as np

from backend.vision.segmentation import lay_contour


def uoc_luong_mm_per_px_aruco(
    img: np.ndarray,
    marker_size_mm: float = 30.0,
    dict_id: int | None = None,
) -> float | None:
    """Detect an ArUco reference marker (default 30mm) and return physical scale (mm/px)."""
    if img is None or img.size == 0 or marker_size_mm <= 0:
        return None
    if not hasattr(cv2, "aruco"):
        return None
    resolved_dict_id = cv2.aruco.DICT_4X4_50 if dict_id is None else dict_id
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    aruco_dict = cv2.aruco.getPredefinedDictionary(resolved_dict_id)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or not corners:
        return None
    side_px_list: list[float] = []
    for c in corners:
        pts = c.reshape(4, 2)
        for i in range(4):
            side_px_list.append(float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])))
    mean_side_px = float(np.mean(side_px_list)) if side_px_list else 0.0
    if mean_side_px <= 1.0:
        return None
    return float(marker_size_mm / mean_side_px)


def phan_tich_hinh_hoc(
    mask: np.ndarray,
    mm_per_px: float | None = None,
) -> dict[str, object]:
    nhi_phan = np.where(mask > 0, 255, 0).astype(np.uint8)
    contour = lay_contour(nhi_phan)
    calibrated = mm_per_px is not None and mm_per_px > 0.0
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
            "calibrated": calibrated,
            "mm_per_px": round(float(mm_per_px), 6) if calibrated else None,
            "duong_kinh_mm": 0.0 if calibrated else None,
            "truc_lon_mm": 0.0 if calibrated else None,
            "truc_nho_mm": 0.0 if calibrated else None,
            "dien_tich_mm2": 0.0 if calibrated else None,
        }

    dt = float(cv2.contourArea(contour))
    cv = float(cv2.arcLength(contour, True))
    dk = math.sqrt(4.0 * dt / math.pi) if dt > 0.0 else 0.0

    max_axis_limit = 2.0 * max(nhi_phan.shape[:2])
    use_rect = len(contour) < 5
    if not use_rect:
        try:
            _, (w_e, h_e), _ = cv2.fitEllipse(contour)
            truc_lon = float(max(w_e, h_e))
            truc_nho = float(min(w_e, h_e))
            if (
                not math.isfinite(truc_lon)
                or not math.isfinite(truc_nho)
                or truc_nho <= 0.0
                or truc_lon > max_axis_limit
            ):
                use_rect = True
        except cv2.error:
            use_rect = True
    if use_rect:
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

    s = float(mm_per_px) if calibrated else 0.0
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
        "calibrated": calibrated,
        "mm_per_px": round(s, 6) if calibrated else None,
        "duong_kinh_mm": round(dk * s, 2) if calibrated else None,
        "truc_lon_mm": round(truc_lon * s, 2) if calibrated else None,
        "truc_nho_mm": round(truc_nho * s, 2) if calibrated else None,
        "dien_tich_mm2": round(dt * s * s, 2) if calibrated else None,
    }

    return kq
