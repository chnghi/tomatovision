import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.vision.ripeness import DEFAULT_MODEL_PATH
from backend.vision.deep_seg import DEFAULT_YOLO_SEG_PATH
from backend.vision.deep_quality import DEFAULT_DEEP_QUALITY_PATH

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


def test_ws_realtime():
    if not all(p.exists() for p in (DEFAULT_MODEL_PATH, DEFAULT_YOLO_SEG_PATH, DEFAULT_DEEP_QUALITY_PATH)):
        pytest.skip("Chua co model")

    img = np.zeros((120, 120, 3), dtype=np.uint8)
    img[:, :] = (20, 20, 20)
    img[20:100, 20:100] = (15, 20, 210)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    with client.websocket_connect("/ws/realtime") as ws:
        ws.send_bytes(buf.tobytes())
        d = ws.receive_json()
        assert d["do_chin"] in ("UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN")
        assert d["chat_luong"] in ("Fresh", "Rotten", "UNCERTAIN")
        assert "fps" in d and "tong_ms" in d
        assert d["bbox"] is None or len(d["bbox"]) == 4

        ws.send_bytes(b"")
        d_rong = ws.receive_json()
        assert d_rong["do_chin"] == "UNCERTAIN"
        assert d_rong["bbox"] is None
