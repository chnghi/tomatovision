import cv2
import numpy as np

from backend.vision.geometry import phan_tich_hinh_hoc, uoc_luong_mm_per_px_aruco


def test_phan_tich_hinh_hoc_hinh_tron():
    mask = np.zeros((200, 200), dtype=np.uint8)
    y, x = np.ogrid[:200, :200]
    mask[(x - 100) ** 2 + (y - 100) ** 2 <= 40 ** 2] = 255

    kq = phan_tich_hinh_hoc(mask)
    assert kq["dien_tich_px2"] > 4500
    assert kq["duong_kinh_px"] > 75.0
    assert kq["do_tron"] > 0.85
    assert kq["mo_ta_hinh_dang"] == "Tròn đều"


def test_phan_tich_hinh_hoc_mask_rong():
    mask = np.zeros((50, 50), dtype=np.uint8)
    kq = phan_tich_hinh_hoc(mask)
    assert kq["dien_tich_px2"] == 0.0
    assert kq["mo_ta_hinh_dang"] == "Không đồng đều"
    assert kq["calibrated"] is False
    assert kq["duong_kinh_mm"] is None


def test_hieu_chuan_aruco_mm_per_px():
    if not hasattr(cv2, "aruco"):
        return
    canvas = np.full((240, 240, 3), 240, dtype=np.uint8)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 60)
    canvas[20:80, 20:80] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    mm_per_px = uoc_luong_mm_per_px_aruco(canvas, marker_size_mm=30.0)
    assert mm_per_px is not None
    assert 0.45 <= mm_per_px <= 0.55

    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.circle(mask, (150, 150), 30, 255, -1)  # 60 px diameter -> ~30 mm
    kq = phan_tich_hinh_hoc(mask, mm_per_px=mm_per_px)
    assert kq["calibrated"] is True
    assert 27.0 <= float(kq["duong_kinh_mm"]) <= 33.0


def test_phan_tich_hinh_hoc_contour_thang_hang():
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[40, 10:30] = 255  # 1px horizontal line -> collinear contour
    kq = phan_tich_hinh_hoc(mask)
    assert kq["dien_tich_px2"] >= 0.0
    assert kq["truc_lon_px"] > 0.0
