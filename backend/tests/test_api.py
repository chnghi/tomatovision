from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_trang_chu():
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["message"] == "TomatoVision API"

def test_kiem_tra():
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"