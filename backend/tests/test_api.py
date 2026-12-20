import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.vision.ripeness import DEFAULT_MODEL_PATH

client = TestClient(app)


def test_trang_chu():
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["message"] == "TomatoVision API"


def test_kiem_tra():
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_anh_loi():
    bad = client.post(
        "/api/v1/analyze",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad.status_code == 400


def test_anh_hop_le():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Chua co model")

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (20, 20, 20)
    img[20:80, 20:80] = (10, 10, 220)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = client.post(
        "/api/v1/analyze",
        files={"file": ("tomato.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true"},
    )

    assert res.status_code == 200
    data = res.json()

    assert data["label"] in (
        "UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN"
    )
    assert "visuals" in data and "mask" in data["visuals"]
    assert "geometry" in data["visuals"]
    assert "geometry" in data
    assert data["geometry"]["calibrated"] is False
    assert data["geometry"]["area_cm2"] is None


def test_anh_kem_hieu_chuan_cm():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Chua co model")

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (20, 20, 20)
    cv2.circle(img, (50, 50), 30, (10, 10, 220), -1)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = client.post(
        "/api/v1/analyze",
        files={"file": ("tomato.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true", "px_per_cm": "10.0"},
    )
    assert res.status_code == 200
    geom = res.json()["geometry"]
    assert geom["calibrated"] is True
    assert geom["unit_length"] == "cm"
    assert geom["equivalent_diameter_cm"] is not None

    bad_cal = client.post(
        "/api/v1/analyze",
        files={"file": ("tomato.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true", "px_per_cm": "-2"},
    )
    assert bad_cal.status_code == 400


def test_hieu_chuan_cm_khi_anh_bi_resize():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Chua co model")

    # 640x640 se bi resize xuong 320x320 (scale = 0.5)
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    img[:, :] = (20, 20, 20)
    cv2.circle(img, (320, 320), 160, (10, 10, 220), -1)  # D_orig = 320 px

    ok, buf = cv2.imencode(".png", img)
    assert ok

    # 32 px/cm tren anh goc => D = 320 / 32 = 10.0 cm
    res = client.post(
        "/api/v1/analyze",
        files={"file": ("tomato_640.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true", "px_per_cm": "32.0"},
    )
    assert res.status_code == 200
    geom = res.json()["geometry"]
    assert geom["calibrated"] is True
    assert geom["px_per_cm"] == 32.0
    assert np.isclose(geom["equivalent_diameter_cm"], 10.0, rtol=0.08)


def test_analyze_skip_visuals_reduces_payload():
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    img[:, :] = (20, 20, 20)
    cv2.circle(img, (80, 80), 40, (10, 10, 220), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    full = client.post(
        "/api/v1/analyze",
        files={"file": ("t.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true", "include_visuals": "true"},
    )
    lite = client.post(
        "/api/v1/analyze",
        files={"file": ("t.png", buf.tobytes(), "image/png")},
        data={"single_crop": "true", "include_visuals": "false"},
    )
    assert full.status_code == 200 and lite.status_code == 200
    assert lite.json()["visuals"] == {}
    assert len(lite.content) < len(full.content)
