from fastapi.testclient import TestClient

from backend.app import main as app_main
from backend.app.main import app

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


def test_analyze_video_validation():
    res_bad = client.post(
        "/api/v1/analyze-video",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res_bad.status_code == 400

    res_empty = client.post(
        "/api/v1/analyze-video",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert res_empty.status_code == 400


def test_analyze_video_endpoint(monkeypatch):
    fake_result = {
        "tong_quan": {
            "tong_so_qua": 1,
            "so_qua_tuoi": 0,
            "so_qua_hu": 1,
            "phan_bo_do_chin": {"RIPE": 1, "SEMI_RIPE": 0, "UNRIPE": 0, "UNCERTAIN": 0},
            "thoi_luong_s": 2.0,
            "so_khung_phan_tich": 5,
            "tong_ms": 120.0,
        },
        "danh_sach_qua": [],
    }
    monkeypatch.setattr(app_main, "_lay_models", lambda: {"ripeness": {}, "deep_quality": {}})
    monkeypatch.setattr(app_main, "phan_tich_video", lambda _p, _m, **_kw: fake_result)

    res = client.post(
        "/api/v1/analyze-video",
        files={"file": ("clip.webm", b"fake-video-bytes", "video/webm")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["tong_quan"]["tong_so_qua"] == 1
    assert body["tong_quan"]["so_qua_hu"] == 1


def test_analyze_frame_endpoint(monkeypatch):
    import cv2
    import numpy as np

    res_empty = client.post(
        "/api/v1/analyze-frame",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert res_empty.status_code == 400

    monkeypatch.setattr(app_main, "_MAX_FRAME_BYTES", 64)
    res_big = client.post(
        "/api/v1/analyze-frame",
        files={"file": ("big.jpg", b"x" * 65, "image/jpeg")},
    )
    assert res_big.status_code == 413
    monkeypatch.undo()

    img = np.full((120, 120, 3), 30, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    monkeypatch.setattr(app_main, "_lay_models", lambda: {"ripeness": {}, "deep_quality": {}})
    monkeypatch.setattr(
        app_main,
        "_phan_tich_khung_realtime",
        lambda _anh, _m: {
            "danh_sach_qua": [
                {
                    "do_chin": "RIPE",
                    "do_tin_cay_chin": 0.9,
                    "chat_luong": "Fresh",
                    "do_tin_cay_cl": 0.95,
                    "p_rotten": 0.05,
                    "bbox": [0.1, 0.1, 0.4, 0.4],
                }
            ],
            "tong_ms": 42.0,
        },
    )

    res = client.post(
        "/api/v1/analyze-frame",
        files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["danh_sach_qua"]) == 1
    assert data["danh_sach_qua"][0]["do_chin"] == "RIPE"
