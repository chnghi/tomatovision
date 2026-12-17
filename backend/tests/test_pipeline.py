"""Kiểm thử tích hợp toàn pipeline và API không phụ thuộc dataset lớn (TV-09).

Sử dụng ảnh tổng hợp nhỏ và mô hình fixture lưu tạm trong `tmp_path`
(ghi rõ chỉ dùng cho kiểm thử, không dùng làm kết quả thực nghiệm).
"""

from __future__ import annotations

import cv2
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import backend.app.main as api_main
from backend.vision.features import (
    FEATURE_COLUMNS,
    extract_features_from_image_and_mask,
)
from backend.vision.pipeline import phan_tich
from backend.vision.quality import (
    QUALITY_FEATURE_COLUMNS,
    QualityPredictor,
    dac_trung_be_mat,
)
from backend.vision.ripeness import RipenessPredictor


def _tao_anh_ca_chua(mau_bgr=(25, 35, 215), vet_tham: bool = False):
    img = np.full((128, 128, 3), (225, 225, 225), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(img, (64, 64), 40, mau_bgr, -1)
    cv2.circle(mask, (64, 64), 40, 255, -1)
    if vet_tham:
        cv2.circle(img, (64, 64), 14, (15, 20, 35), -1)
    return img, mask


def _tao_fixture_models(tmp_path):
    """Tạo hai mô hình fixture nhỏ (độ chín + chất lượng) chỉ dùng cho kiểm thử."""
    # Fixture độ chín (3 lớp)
    X_rip, y_rip = [], []
    mau_lop = {
        "UNRIPE": (25, 185, 30),
        "SEMI_RIPE": (20, 145, 210),
        "RIPE": (20, 30, 215),
    }
    for nhan, bgr in mau_lop.items():
        for d in range(4):
            img, mask = _tao_anh_ca_chua(
                mau_bgr=(bgr[0] + d, bgr[1], bgr[2])
            )
            dt = extract_features_from_image_and_mask(img, mask)
            X_rip.append([dt[c] for c in FEATURE_COLUMNS])
            y_rip.append(nhan)

    pipe_rip = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(kernel="linear", random_state=42), cv=3, ensemble=False
                ),
            ),
        ]
    )
    pipe_rip.fit(np.array(X_rip), np.array(y_rip))
    rip_path = tmp_path / "fixture_ripeness_test_only.joblib"
    joblib.dump(
        {
            "model": pipe_rip,
            "model_name": "TEST_FIXTURE_RIPENESS",
            "feature_columns": FEATURE_COLUMNS,
            "classes": ["UNRIPE", "SEMI_RIPE", "RIPE"],
            "use_grabcut": False,
        },
        rip_path,
    )

    # Fixture chất lượng (2 lớp Fresh / Rotten)
    X_q, y_q = [], []
    for d in range(5):
        img_f, mask_f = _tao_anh_ca_chua(mau_bgr=(25 + d, 40, 210), vet_tham=False)
        dt_f = dac_trung_be_mat(img_f, mask_f)
        X_q.append([dt_f[c] for c in QUALITY_FEATURE_COLUMNS])
        y_q.append("FRESH")

        img_r, mask_r = _tao_anh_ca_chua(mau_bgr=(20 + d, 30, 120), vet_tham=True)
        dt_r = dac_trung_be_mat(img_r, mask_r)
        X_q.append([dt_r[c] for c in QUALITY_FEATURE_COLUMNS])
        y_q.append("ROTTEN")

    pipe_q = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(kernel="linear", random_state=42), cv=3, ensemble=False
                ),
            ),
        ]
    )
    pipe_q.fit(np.array(X_q), np.array(y_q))
    q_path = tmp_path / "fixture_quality_test_only.joblib"
    joblib.dump(
        {
            "model": pipe_q,
            "model_name": "TEST_FIXTURE_QUALITY",
            "feature_columns": QUALITY_FEATURE_COLUMNS,
            "classes": ["FRESH", "ROTTEN"],
            "segmentation_method": "lab",
            "max_size": 320,
        },
        q_path,
    )

    return RipenessPredictor(rip_path), QualityPredictor(q_path)


def test_pipeline_day_du_voi_fixture(tmp_path):
    rip_pred, q_pred = _tao_fixture_models(tmp_path)
    img, _ = _tao_anh_ca_chua(vet_tham=True)

    kq = phan_tich(
        img,
        single_crop=True,
        px_per_cm=None,
        ripeness_predictor=rip_pred,
        quality_predictor=q_pred,
    )

    assert kq["ripeness_available"] is True
    assert kq["label"] in ("UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN")
    assert kq["calibration"]["calibrated"] is False
    assert kq["calibration"]["unit"] == "px"
    assert kq["surface"]["available"] is True
    assert kq["surface"]["label"] in ("FRESH", "ROTTEN", "UNCERTAIN")
    assert 0.0 <= kq["surface"]["defect_ratio_pct"] <= 100.0
    assert set(kq["visuals_raw"].keys()) >= {
        "original",
        "mask",
        "segmented",
        "defect_mask",
        "defect_overlay",
        "glare_mask",
    }


def test_pipeline_thieu_ca_hai_model_van_khong_crash():
    img, _ = _tao_anh_ca_chua(vet_tham=True)
    kq = phan_tich(img, ripeness_predictor=None, quality_predictor=None)

    assert kq["ripeness_available"] is False
    assert kq["label"] == "UNCERTAIN"
    assert kq["surface"]["available"] is False
    assert kq["surface"]["label"] == "UNCERTAIN"
    assert len(kq["warnings"]) >= 2


def test_pipeline_anh_dong_nhat_mask_rong_xu_ly_an_toan(tmp_path):
    rip_pred, q_pred = _tao_fixture_models(tmp_path)
    # Ảnh đen tuyền đồng nhất: không thể tách được quả
    anh_rong = np.zeros((100, 100, 3), dtype=np.uint8)
    kq = phan_tich(
        anh_rong,
        ripeness_predictor=rip_pred,
        quality_predictor=q_pred,
    )
    assert kq["label"] == "UNCERTAIN"
    assert kq["surface"]["label"] in ("FRESH", "ROTTEN", "UNCERTAIN")


def test_pipeline_px_per_cm_khong_hop_le():
    img, _ = _tao_anh_ca_chua()
    with pytest.raises(ValueError):
        phan_tich(img, px_per_cm=0.0)


def test_api_analyze_tich_hop_day_du_voi_fixture(tmp_path, monkeypatch):
    rip_pred, q_pred = _tao_fixture_models(tmp_path)
    monkeypatch.setattr(api_main, "get_predictor", lambda: rip_pred)
    monkeypatch.setattr(api_main, "get_quality_predictor", lambda: q_pred)

    client = TestClient(api_main.app)
    img, _ = _tao_anh_ca_chua(vet_tham=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = client.post(
        "/api/v1/analyze",
        files={"file": ("tomato.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true"},
    )
    assert res.status_code == 200
    data = res.json()

    assert data["label"] in ("UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN")
    assert data["surface"]["available"] is True
    assert data["surface"]["label"] in ("FRESH", "ROTTEN", "UNCERTAIN")
    assert data["calibration"]["calibrated"] is False
    assert data["visuals"]["defect_mask"].startswith("data:image/png;base64,")
    assert data["visuals"]["defect_overlay"].startswith("data:image/png;base64,")

    # Kiểm tra tham số px_per_cm âm bị từ chối rõ ràng
    bad_cal = client.post(
        "/api/v1/analyze",
        files={"file": ("tomato.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true", "px_per_cm": "-5"},
    )
    assert bad_cal.status_code == 400
