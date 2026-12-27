import cv2
import numpy as np


def khu_choi_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fg = mask > 0
    if not np.any(fg):
        return img.copy()

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Tighter specular highlight gate avoids erasing pale-yellow/pink flesh or white mold.
    choi = np.where(
        fg & (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 200), 255, 0
    ).astype(np.uint8)
    if not np.any(choi):
        return img.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    choi = cv2.dilate(choi, kernel, iterations=1)
    return cv2.inpaint(img, choi, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def tim_vung_bat_thuong_cuc_bo(
    img: np.ndarray,
    mask: np.ndarray,
    cam_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Detect local CIELAB color/darkness anomalies (rot, mold, cracks) inside tomato mask."""
    fg = mask > 0
    if int(np.count_nonzero(fg)) < 25:
        return np.zeros(mask.shape[:2], dtype=np.uint8)

    # Erode 2px to avoid background edge artifacts at the tomato boundary.
    fg_u8 = fg.astype(np.uint8) * 255
    inner = cv2.erode(fg_u8, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    roi = inner if int(np.count_nonzero(inner)) >= 20 else fg

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    med = np.median(lab[roi], axis=0)
    delta_e = np.linalg.norm(lab - med[None, None, :], axis=2)
    dark_drop = med[0] - lab[:, :, 0]

    # Anomaly: strong color shift (Delta-E) or strong local darkening (rot/crack/mold).
    de_thr = max(24.0, float(np.percentile(delta_e[roi], 85)))
    anom = roi & ((delta_e >= de_thr) | (dark_drop >= 28.0))
    if cam_weight is not None and cam_weight.shape == mask.shape[:2]:
        anom = anom & (cam_weight >= 0.35)

    out = np.where(anom, 255, 0).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k3)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k3)
    return out
