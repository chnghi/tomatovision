import cv2
import numpy as np
import pytest
from backend.vision.segmentation import phan_vung_moc_lab
from backend.vision.segmentation import (
    lay_bien, lay_vung_lon_nhat,
    lay_contour, phan_doan_ca_chua
)
from backend.vision.segmentation import phan_nguong
from backend.vision.segmentation import (
    tim_nguong_otsu, phan_nguong_otsu
)
from backend.vision.segmentation import (
    phan_doan_hsv, tinh_chroma, phan_doan_lab
)
from backend.vision.segmentation import (
    co_anh, gian_anh, mo_anh,
    dong_anh, lap_lo, lam_sach_mask
)

from backend.vision.segmentation import phan_doan_watershed
from backend.vision.segmentation import (
    phan_doan_watershed,
    tao_anh_watershed
)
from backend.vision.segmentation import phan_doan_watershed_dt
def test_phan_nguong():
    img = np.array([
        [20, 100, 150],
        [50, 200, 255]
    ], dtype=np.uint8)

    mau = np.array([
        [0, 0, 255],
        [0, 255, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(
        phan_nguong(img, 100), mau
    )


def test_phan_nguong_kich_thuoc():
    img = np.zeros((10, 20), dtype=np.uint8)
    out = phan_nguong(img, 100)

    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_mask_nhi_phan():
    img = np.arange(256, dtype=np.uint8)
    out = phan_nguong(img, 100)

    assert set(np.unique(out)) == {0, 255}


def test_phan_nguong_opencv():
    img = np.arange(
        256, dtype=np.uint8
    ).reshape(16, 16)

    _, mau = cv2.threshold(
        img, 100, 255, cv2.THRESH_BINARY
    )

    np.testing.assert_array_equal(
        phan_nguong(img, 100), mau
    )

def test_nguong_otsu():
    img = np.array([
        [10, 10],
        [200, 200]
    ], dtype=np.uint8)

    assert tim_nguong_otsu(img) == 10


def test_mask_otsu():
    img = np.array([
        [10, 10],
        [200, 200]
    ], dtype=np.uint8)

    T, mask = phan_nguong_otsu(img)

    mau = np.array([
        [0, 0],
        [255, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(mask, mau)


def test_otsu_opencv():
    img = np.arange(
        256, dtype=np.uint8
    ).reshape(16, 16)

    T, mask = phan_nguong_otsu(img)

    T_cv, mau = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    assert T == T_cv
    np.testing.assert_array_equal(mask, mau)


def test_otsu_anh_dong_nhat():
    img = np.full((5, 5), 100, dtype=np.uint8)

    assert tim_nguong_otsu(img) == 100


def test_otsu_kich_thuoc():
    img = np.arange(
        100, dtype=np.uint8
    ).reshape(10, 10)

    T, mask = phan_nguong_otsu(img)

    assert mask.shape == img.shape
    assert mask.dtype == np.uint8

def test_hsv_ca_chua_do():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[3:7, 3:7] = [0, 0, 255]

    mask = phan_doan_hsv(img)

    assert mask[5, 5] == 255
    assert mask[0, 0] == 0


def test_hsv_ca_chua_xanh():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[3:7, 3:7] = [0, 180, 0]

    mask = phan_doan_hsv(img)

    assert mask[5, 5] == 255
    assert mask[0, 0] == 0


def test_chroma_anh_xam():
    img = np.full((10, 10, 3), 100, dtype=np.uint8)

    c = tinh_chroma(img)

    assert np.all(c == 0)


def test_phan_doan_lab():
    img = np.full((10, 10, 3), 80, dtype=np.uint8)
    img[3:7, 3:7] = [0, 0, 255]

    mask = phan_doan_lab(img)

    assert mask[5, 5] == 255
    assert mask[0, 0] == 0
    assert mask.dtype == np.uint8


def test_phan_doan_anh_dong_nhat():
    img = np.full((10, 10, 3), 100, dtype=np.uint8)

    assert np.count_nonzero(phan_doan_hsv(img)) == 0
    assert np.count_nonzero(phan_doan_lab(img)) == 0

def test_co_anh():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[2:5, 2:5] = 255

    out = co_anh(mask)

    assert np.count_nonzero(out) == 1


def test_gian_anh():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[3, 3] = 255

    out = gian_anh(mask)

    assert np.count_nonzero(out) == 9


def test_mo_anh():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[3:6, 3:6] = 255
    mask[1, 1] = 255

    out = mo_anh(mask)

    assert out[1, 1] == 0
    assert np.count_nonzero(out) == 9


def test_dong_anh():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255
    mask[4, 4] = 0

    out = dong_anh(mask)

    assert out[4, 4] == 255
    assert np.count_nonzero(out) == 25


def test_lap_lo():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[1:8, 1:8] = 255
    mask[3:6, 3:6] = 0

    out = lap_lo(mask)

    assert out[4, 4] == 255
    assert out[0, 0] == 0
    assert np.count_nonzero(out) == 49


def test_lap_lo_mask_rong():
    mask = np.zeros((9, 9), dtype=np.uint8)

    np.testing.assert_array_equal(lap_lo(mask), mask)


def test_lam_sach_mask():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[3:12, 3:12] = 255
    mask[7, 7] = 0
    mask[1, 1] = 255

    out = lam_sach_mask(mask)

    assert out[1, 1] == 0
    assert out[7, 7] == 255
    assert out.shape == mask.shape
    assert out.dtype == np.uint8

def test_lay_bien():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255

    out = lay_bien(mask)

    assert out[4, 4] == 0
    assert np.count_nonzero(out) == 16


def test_vung_lon_nhat():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[3:10, 3:10] = 255
    mask[12:14, 12:14] = 255

    out = lay_vung_lon_nhat(mask)

    assert np.count_nonzero(out) == 49
    assert out[12, 12] == 0


def test_vung_lon_nhat_rong():
    mask = np.zeros((10, 10), dtype=np.uint8)

    np.testing.assert_array_equal(
        lay_vung_lon_nhat(mask), mask
    )


def test_lay_contour():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:7, 2:7] = 255

    contour = lay_contour(mask)

    assert contour is not None
    assert cv2.contourArea(contour) == 16


def test_contour_rong():
    mask = np.zeros((10, 10), dtype=np.uint8)

    assert lay_contour(mask) is None


def test_phan_doan_ca_chua():
    img = np.zeros((30, 30, 3), dtype=np.uint8)
    img[8:22, 8:22] = [0, 0, 255]

    for pp in ["hsv", "lab"]:
        mask = phan_doan_ca_chua(img, pp)

        assert mask[15, 15] == 255
        assert mask[0, 0] == 0
        assert np.count_nonzero(mask) == 196


def test_phan_doan_pp_loi():
    img = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        phan_doan_ca_chua(img, pp="abc")

def test_region_growing():
    img = np.zeros((15, 15, 3), dtype=np.uint8)

    img[3:12, 3:12] = [0, 0, 255]

    mask = phan_vung_moc_lab(img, T=10)

    assert mask[7, 7] == 255
    assert mask[0, 0] == 0


def test_region_growing_kich_thuoc():
    img = np.full((20, 30, 3), 100, dtype=np.uint8)

    mask = phan_vung_moc_lab(img)

    assert mask.shape == (20, 30)
    assert mask.dtype == np.uint8


def test_region_growing_lien_thong():
    img = np.zeros((15, 15, 3), dtype=np.uint8)

    img[3:8, 3:8] = [0, 0, 255]

    img[10:13, 10:13] = [0, 0, 255]

    mask = phan_vung_moc_lab(img, T=10)

    assert mask[4, 4] == 255
    assert mask[11, 11] == 0


def test_region_growing_anh_goc():
    img = np.zeros((15, 15, 3), dtype=np.uint8)
    img[3:12, 3:12] = [0, 0, 255]

    goc = img.copy()

    phan_vung_moc_lab(img)

    np.testing.assert_array_equal(img, goc)


def test_watershed_marker():
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    cv2.circle(img, (50, 50), 30, (0, 0, 255), -1)

    mask = phan_doan_watershed(img, 4, 2)

    assert mask[50, 50] == 255
    assert mask[0, 0] == 0
    assert mask.dtype == np.uint8


def test_watershed_kich_thuoc():
    img = np.zeros((120, 160, 3), dtype=np.uint8)

    mask = phan_doan_watershed(img)

    assert mask.shape == (120, 160)


def test_watershed_khong_sua_anh_goc():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [0, 0, 255]

    goc = img.copy()

    phan_doan_watershed(img)

    np.testing.assert_array_equal(img, goc)


def test_watershed_marker_trung_nhau():
    img = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        phan_doan_watershed(img, 80, 20)
def test_watershed_modes():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(img, (50, 50), 30, (0, 0, 255), -1)

    for mode in [
        "bgr", "lab", "gradient_l", "gradient_lab"
    ]:
        mask = phan_doan_watershed(
            img, image_mode=mode
        )

        assert mask.shape == img.shape[:2]
        assert mask.dtype == np.uint8
        assert set(np.unique(mask)).issubset({0, 255})


def test_watershed_mode_loi():
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        phan_doan_watershed(
            img, image_mode="abc"
        )


def test_watershed_modes_khong_sua_anh():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [0, 0, 255]

    goc = img.copy()

    for mode in ["lab", "gradient_l", "gradient_lab"]:
        phan_doan_watershed(
            img, image_mode=mode
        )

    np.testing.assert_array_equal(img, goc)


def test_watershed_dt_hsv():
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    cv2.circle(img, (50, 50), 30, (0, 0, 255), -1)

    mask = phan_doan_watershed_dt(
        img, source="hsv"
    )

    assert mask[50, 50] == 255
    assert mask[0, 0] == 0


def test_watershed_dt_lab():
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    cv2.circle(img, (50, 50), 30, (0, 0, 255), -1)

    mask = phan_doan_watershed_dt(
        img, source="lab"
    )

    assert mask[50, 50] == 255
    assert mask[0, 0] == 0


def test_watershed_dt_kich_thuoc():
    img = np.zeros((80, 120, 3), dtype=np.uint8)

    mask = phan_doan_watershed_dt(img)

    assert mask.shape == (80, 120)
    assert mask.dtype == np.uint8


def test_watershed_dt_anh_goc():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [0, 0, 255]

    goc = img.copy()

    phan_doan_watershed_dt(img)

    np.testing.assert_array_equal(img, goc)


def test_watershed_dt_tham_so_loi():
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        phan_doan_watershed_dt(
            img, dist_ratio=1.5
        )
