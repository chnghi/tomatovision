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
