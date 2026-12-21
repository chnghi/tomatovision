import numpy as np

from backend.vision.defects import khu_choi_inpaint


def test_khu_choi_inpaint_phuc_hoi_mau_vo():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:85, 15:85] = 255
    img[mask > 0] = (20, 25, 200)
    img[45:55, 45:55] = (250, 250, 255)

    sach = khu_choi_inpaint(img, mask)
    assert sach[50, 50, 2] > 170
    assert sach[50, 50, 0] < 60
