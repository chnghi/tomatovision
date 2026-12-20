import cv2
import joblib
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.quality import (
    QUALITY_FEATURE_COLUMNS,
    QualityPredictor,
    dac_trung_be_mat,
    tach_mask_chat_luong,
    tinh_chi_so_glcm,
    tinh_dac_trung_glcm,
    tinh_dac_trung_lbp,
    tinh_ma_tran_glcm,
)


def _tao_anh_va_mask(kich_thuoc: int = 128, mau_bgr=(35, 45, 200), nham: bool = False):
    img = np.full((kich_thuoc, kich_thuoc, 3), (220, 220, 220), dtype=np.uint8)
    mask = np.zeros((kich_thuoc, kich_thuoc), dtype=np.uint8)
    tam = (kich_thuoc // 2, kich_thuoc // 2)
    cv2.circle(img, tam, 42, mau_bgr, -1)
    cv2.circle(mask, tam, 42, 255, -1)
    if nham:
        rng = np.random.default_rng(7)
        nhieu = rng.integers(-55, 55, size=img.shape, dtype=np.int16)
        vung = mask > 0
        img[vung] = np.clip(img[vung].astype(np.int16) + nhieu[vung], 0, 255).astype(
            np.uint8
        )
    return img, mask


def test_glcm_anh_dong_nhat_contrast_bang_khong():
    xam = np.full((40, 40), 120, dtype=np.uint8)
    mask = np.full((40, 40), 255, dtype=np.uint8)

    ds_p = tinh_ma_tran_glcm(xam, mask, so_muc=16, khoang_cach=1)
    assert len(ds_p) == 4
    for p in ds_p:
        assert np.isclose(p.sum(), 1.0)
        cs = tinh_chi_so_glcm(p)
        assert cs["contrast"] == 0.0
        assert cs["dissimilarity"] == 0.0
        assert np.isclose(cs["homogeneity"], 1.0)
        assert np.isclose(cs["energy"], 1.0)
        assert np.isclose(cs["correlation"], 1.0)
        assert cs["entropy"] == 0.0


def test_glcm_ban_co_contrast_cao_hon_anh_muot():
    mask = np.full((40, 40), 255, dtype=np.uint8)
    muot = np.full((40, 40), 128, dtype=np.uint8)
    y, x = np.indices((40, 40))
    ban_co = np.where((x + y) % 2 == 0, 20, 230).astype(np.uint8)

    dt_muot = tinh_dac_trung_glcm(muot, mask)
    dt_ban_co = tinh_dac_trung_glcm(ban_co, mask)

    assert dt_ban_co["glcm_d1_contrast"] > dt_muot["glcm_d1_contrast"]
    assert dt_ban_co["glcm_d1_homogeneity"] < dt_muot["glcm_d1_homogeneity"]


def test_dac_trung_khong_bi_anh_huong_boi_nen_ngoai_mask():
    img_1, mask = _tao_anh_va_mask(nham=True)
    img_2 = img_1.copy()
    # Đổi hoàn toàn màu nền bên ngoài mask từ trắng sang nhiễu ngẫu nhiên
    rng = np.random.default_rng(123)
    nen_nhieu = rng.integers(0, 255, size=img_2.shape, dtype=np.uint8)
    img_2[mask == 0] = nen_nhieu[mask == 0]

    dt_1 = dac_trung_be_mat(img_1, mask)
    dt_2 = dac_trung_be_mat(img_2, mask)

    # GLCM, LBP và thống kê màu phải giống hệt nhau vì chỉ tính trong mask quả
    for khoa in (
        "glcm_d1_contrast",
        "glcm_d1_homogeneity",
        "glcm_d1_energy",
        "glcm_d1_correlation",
        "lbp_uniform_ratio",
        "lab_l_mean",
        "hsv_s_mean",
    ):
        assert np.isclose(dt_1[khoa], dt_2[khoa], atol=1e-6), f"Khác biệt tại {khoa}"


def test_vector_dac_trung_co_dinh_va_huu_han():
    img, mask = _tao_anh_va_mask(nham=True)
    dt = dac_trung_be_mat(img, mask)

    assert list(dt.keys()) == QUALITY_FEATURE_COLUMNS
    for ten, gia_tri in dt.items():
        assert isinstance(gia_tri, float)
        assert np.isfinite(gia_tri), f"Giá trị không hữu hạn tại {ten}"


def test_lbp_anh_dong_nhat_ty_le_uniform_bang_mot():
    xam = np.full((32, 32), 100, dtype=np.uint8)
    mask = np.full((32, 32), 255, dtype=np.uint8)
    lbp = tinh_dac_trung_lbp(xam, mask)
    assert np.isclose(lbp["lbp_uniform_ratio"], 1.0)
    assert np.isclose(sum(lbp[f"lbp_hist_{i}"] for i in range(8)), 1.0)


def test_luu_nap_va_du_doan_quality_predictor_voi_fixture(tmp_path):
    # Tạo tập huấn luyện nhỏ tổng hợp: quả tươi mịn vs quả hỏng tối/nhám
    X = []
    y = []
    for i in range(6):
        img_f, mask_f = _tao_anh_va_mask(mau_bgr=(30 + i, 45, 205), nham=False)
        dt_f = dac_trung_be_mat(img_f, mask_f)
        X.append([dt_f[c] for c in QUALITY_FEATURE_COLUMNS])
        y.append("FRESH")

        img_r, mask_r = _tao_anh_va_mask(mau_bgr=(25, 35, 110 + i), nham=True)
        cv2.circle(img_r, (64, 64), 16, (15, 25, 35), -1)
        dt_r = dac_trung_be_mat(img_r, mask_r)
        X.append([dt_r[c] for c in QUALITY_FEATURE_COLUMNS])
        y.append("ROTTEN")

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=1.0, random_state=42),
                    cv=3,
                    ensemble=False,
                ),
            ),
        ]
    )
    pipe.fit(np.array(X), np.array(y))

    duong_dan_model = tmp_path / "quality_fixture.joblib"
    joblib.dump(
        {
            "model": pipe,
            "model_name": "SVM_RBF_Fixture",
            "feature_columns": QUALITY_FEATURE_COLUMNS,
            "classes": ["FRESH", "ROTTEN"],
            "segmentation_method": "lab",
            "max_size": 320,
        },
        duong_dan_model,
    )

    predictor = QualityPredictor(duong_dan_model)

    img_test, mask_test = _tao_anh_va_mask(mau_bgr=(32, 46, 206), nham=False)
    kq = predictor.predict_with_mask(img_test, mask_test, return_visuals=True)
    assert kq["label"] in ("FRESH", "ROTTEN", "UNCERTAIN")
    assert set(kq["probabilities"].keys()) == {"FRESH", "ROTTEN"}
    assert np.isclose(sum(kq["probabilities"].values()), 1.0, atol=1e-4)
    assert "defect_overlay" in kq

    # Kiểm tra mask rỗng trả UNCERTAIN an toàn
    kq_rong = predictor.predict_with_mask(
        img_test, np.zeros_like(mask_test), return_visuals=True
    )
    assert kq_rong["label"] == "UNCERTAIN"
    assert kq_rong["is_uncertain"] is True
    assert kq_rong["defect_ratio_pct"] is None


def test_mask_rong_nem_loi_khi_trich_dac_trung():
    img, mask = _tao_anh_va_mask()
    with pytest.raises(ValueError):
        dac_trung_be_mat(img, np.zeros_like(mask))


def test_mask_hybrid_grabcut_khop_pipeline():
    img, _ = _tao_anh_va_mask()
    m_quality = tach_mask_chat_luong(img, phuong_phap="hybrid_grabcut")
    m_pipeline = phan_doan_hybrid_or_grabcut(img)
    assert np.array_equal(m_quality, m_pipeline)
