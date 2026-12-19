from __future__ import annotations

import cv2
import numpy as np


def tu_dong_hieu_chuan_aruco(
    img: np.ndarray,
    kich_thuoc_cm: float = 5.0,
) -> dict[str, object] | None:
    if img is None or img.size == 0 or kich_thuoc_cm <= 0:
        return None
    if not hasattr(cv2, "aruco"):
        return None

    xam = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    tu_dien = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    if hasattr(cv2.aruco, "ArucoDetector"):
        bo_doc = cv2.aruco.ArucoDetector(tu_dien, cv2.aruco.DetectorParameters())
        goc_the, _, _ = bo_doc.detectMarkers(xam)
    else:
        goc_the, _, _ = cv2.aruco.detectMarkers(xam, tu_dien)

    if not goc_the:
        return None

    ds_canh = []
    for c in goc_the:
        pts = c.reshape(4, 2).astype(np.float32)
        for i in range(4):
            ds_canh.append(float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])))

    canh_tb_px = float(np.mean(ds_canh))
    if canh_tb_px <= 0.0:
        return None

    return {
        "px_cm": round(canh_tb_px / float(kich_thuoc_cm), 4),
        "so_the": len(goc_the),
    }
