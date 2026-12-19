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
    ctype = res.headers.get("content-type", "")
    if "application/json" in ctype:
        assert res.json()["message"] == "TomatoVision API"
    else:
        assert "TomatoVision" in res.text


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


def test_analyze_3d_endpoint():
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    img[:, :] = (20, 20, 20)
    y, x = np.ogrid[:120, :120]
    img[(x - 60) ** 2 + (y - 60) ** 2 <= 38 ** 2] = (15, 20, 210)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    b = buf.tobytes()

    res = client.post(
        "/api/v1/analyze-3d",
        files=[
            ("files", ("g1.png", b, "image/png")),
            ("files", ("g2.png", b, "image/png")),
        ],
        data={"px_cm": "20.0", "mode": "classic"},
    )
    assert res.status_code == 200
    d = res.json()
    assert d["so_goc"] == 2
    assert d["the_tich_cm3"] > 0
    assert d["khoi_luong_g"] > 0
    assert d["anh_3d_b64"].startswith("data:image/png;base64,")
    assert len(d["mesh_3d"]["verts"]) > 0 and len(d["mesh_3d"]["faces"]) > 0
