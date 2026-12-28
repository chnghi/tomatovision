import cv2
import numpy as np
import pytest
from backend.vision.preprocess import kernel_gauss, loc_gauss
from backend.vision.preprocess import tich_chap, loc_tb
from backend.vision.preprocess import loc_trung_vi
from backend.vision.preprocess import loc_anh_mau
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.preprocess import (
    histogram, histogram_chuan, can_bang_hist
)
from backend.vision.preprocess import (
    can_bang_hist_mau, clahe_mau
)

def test_doc_anh(tmp_path):
    path = tmp_path / "test.jpg"
    img = np.zeros((100, 200, 3), dtype=np.uint8)

    assert cv2.imwrite(str(path), img)
    assert doc_anh(path).shape == (100, 200, 3)


def test_doc_anh_loi(tmp_path):
    with pytest.raises(ValueError):
        doc_anh(tmp_path / "khong_ton_tai.jpg")


def test_resize():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ket_qua = resize_anh(img)

    assert ket_qua.shape == (576, 1024, 3)


def test_resize_anh_nho():
    img = np.zeros((100, 200, 3), dtype=np.uint8)

    assert resize_anh(img).shape == img.shape

def test_tich_chap():
    img = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    kernel = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ])

    np.testing.assert_allclose(
        tich_chap(img, kernel), img
    )


def test_xoay_kernel():
    img = np.arange(1, 10).reshape(3, 3)

    kernel = np.array([
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
    ])

    out = tich_chap(img, kernel)

    assert out[1, 1] == 9


def test_loc_tb():
    img = np.arange(1, 10).reshape(3, 3)
    out = loc_tb(img)

    assert out.shape == img.shape
    assert out[1, 1] == pytest.approx(5)
    # Edge-padded 3x3 window at (0,0): [1,1,2; 1,1,2; 4,4,5] -> 21 / 9
    assert out[0, 0] == pytest.approx(21 / 9)

def test_kernel_gauss():
    kernel = kernel_gauss(3, 1)

    assert kernel.shape == (3, 3)
    assert np.sum(kernel) == pytest.approx(1)


def test_gauss_slide():
    mau = np.array([
        [0.3679, 0.6065, 0.3679],
        [0.6065, 1.0000, 0.6065],
        [0.3679, 0.6065, 0.3679]
    ]) / 4.8976

    np.testing.assert_allclose(
        kernel_gauss(3, 1), mau, atol=1e-5
    )


def test_gauss_doi_xung():
    kernel = kernel_gauss()

    np.testing.assert_allclose(
        kernel, np.flip(kernel)
    )


def test_loc_gauss():
    img = np.arange(1, 10).reshape(3, 3)
    out = loc_gauss(img)

    assert out.shape == img.shape
    assert out[1, 1] == pytest.approx(5)


def test_gauss_opencv():
    img = np.arange(1, 26).reshape(5, 5)
    img = img.astype(np.float32)

    out = loc_gauss(img, 3, 1)

    mau = cv2.GaussianBlur(
        img, (3, 3), 1,
        borderType=cv2.BORDER_REPLICATE
    )

    np.testing.assert_allclose(out, mau, atol=1e-5)

def test_trung_vi_nhieu_trang():
    img = np.full((5, 5), 100, dtype=np.uint8)
    img[2, 2] = 255

    out = loc_trung_vi(img)

    assert out[2, 2] == 100


def test_trung_vi_nhieu_den():
    img = np.full((5, 5), 100, dtype=np.uint8)
    img[2, 2] = 0

    out = loc_trung_vi(img)

    assert out[2, 2] == 100


def test_trung_vi_kich_thuoc():
    img = np.zeros((10, 20), dtype=np.uint8)
    out = loc_trung_vi(img)

    assert out.shape == img.shape
    assert out.dtype == img.dtype


def test_trung_vi_opencv():
    img = np.arange(25, dtype=np.uint8).reshape(5, 5)
    img[2, 2] = 255

    out = loc_trung_vi(img, 3)
    mau = cv2.medianBlur(img, 3)

    np.testing.assert_array_equal(out, mau)


def test_trung_vi_loi():
    img = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError):
        loc_trung_vi(img, 4)

    with pytest.raises(ValueError):
        loc_trung_vi(np.zeros((5, 5, 3), dtype=np.uint8), 3)

def test_anh_mau():
    img = np.full((5, 5, 3), 100, dtype=np.uint8)
    out = loc_anh_mau(img, loc_tb)

    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_anh_mau_gauss():
    img = np.full((5, 5, 3), 100, dtype=np.uint8)
    out = loc_anh_mau(img, loc_gauss)

    assert out.shape == img.shape
    assert out[2, 2].tolist() == [100, 100, 100]


def test_anh_mau_trung_vi():
    img = np.full((5, 5, 3), 100, dtype=np.uint8)
    img[2, 2] = [0, 255, 0]

    out = loc_anh_mau(img, loc_trung_vi)

    assert out[2, 2].tolist() == [100, 100, 100]


def test_giu_kenh_mau():
    img = np.zeros((5, 5, 3), dtype=np.uint8)
    img[:] = [50, 100, 200]

    out = loc_anh_mau(img, loc_trung_vi)

    np.testing.assert_array_equal(out, img)

def test_histogram():
    img = np.array([
        [0, 0],
        [1, 2]
    ], dtype=np.uint8)

    hist = histogram(img)

    assert hist[0] == 2
    assert hist[1] == 1
    assert hist[2] == 1
    assert hist.sum() == 4


def test_histogram_chuan():
    img = np.array([0, 0, 1, 2], dtype=np.uint8)
    p = histogram_chuan(img)

    assert p[0] == pytest.approx(0.5)
    assert p.sum() == pytest.approx(1)


def test_can_bang_hist():
    img = np.array([
        [0, 1],
        [2, 3]
    ], dtype=np.uint8)

    out = can_bang_hist(img)

    mau = np.array([
        [64, 128],
        [191, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(out, mau)


def test_hist_slide():
    sl = [790, 1023, 850, 656, 329, 245, 122, 81]

    img = np.repeat(
        np.arange(8, dtype=np.uint8), sl
    ).reshape(64, 64)

    out = can_bang_hist(img, L=8)

    np.testing.assert_array_equal(
        np.unique(out, return_counts=True)[1],
        [790, 1023, 850, 985, 448]
    )

def test_hist_mau():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    out = can_bang_hist_mau(img)

    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_clahe_mau():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    out = clahe_mau(img)

    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_clahe_khong_sua_anh_goc():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    goc = img.copy()

    clahe_mau(img)

    np.testing.assert_array_equal(img, goc)


def test_clahe_tham_so():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    out = clahe_mau(img, clip=3, grid=(4, 4))

    assert out.shape == img.shape