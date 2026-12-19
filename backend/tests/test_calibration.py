import cv2
import numpy as np

from backend.vision.calibration import tu_dong_hieu_chuan_aruco


def test_aruco_hieu_chuan_chinh_xac():
    tu_dien = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(tu_dien, 0, 100)
    canvas = np.full((220, 220), 255, dtype=np.uint8)
    canvas[60:160, 60:160] = marker
    img = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    kq = tu_dong_hieu_chuan_aruco(img, kich_thuoc_cm=5.0)
    assert kq is not None
    assert kq["so_the"] == 1
    assert abs(kq["px_cm"] - 20.0) < 0.5


def test_aruco_khong_co_the():
    img = np.full((120, 120, 3), 200, dtype=np.uint8)
    assert tu_dong_hieu_chuan_aruco(img) is None
