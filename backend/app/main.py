from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.vision.pipeline import nap_cac_mo_hinh, phan_tich_toan_dien
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH
from backend.vision.ripeness import DEFAULT_MODEL_PATH

_MODELS: dict[str, Any] = {}


def _lay_models() -> dict[str, Any]:
    if not _MODELS:
        _MODELS.update(nap_cac_mo_hinh())
    return _MODELS


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if DEFAULT_MODEL_PATH.exists() and DEFAULT_QUALITY_MODEL_PATH.exists():
        _lay_models()
    yield


app = FastAPI(title="TomatoVision API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def kiem_tra():
    return {
        "status": "ok",
        "model_ready": DEFAULT_MODEL_PATH.exists()
        and DEFAULT_QUALITY_MODEL_PATH.exists(),
    }


@app.post("/api/v1/analyze")
async def analyze_tomato(
    file: UploadFile = File(...),
    px_cm: float | None = Form(None),
    single_crop: bool = Form(True),
    mode: str = Form("classic"),
):
    _ = single_crop
    if mode not in ("classic", "deep"):
        raise HTTPException(status_code=400, detail="Chế độ phân tích không hợp lệ")
    du_lieu = await file.read()
    if not du_lieu:
        raise HTTPException(status_code=400, detail="Tệp tải lên rỗng")

    mang = np.frombuffer(du_lieu, dtype=np.uint8)
    anh = cv2.imdecode(mang, cv2.IMREAD_COLOR)
    if anh is None:
        raise HTTPException(status_code=400, detail="Không thể đọc ảnh")

    if px_cm is not None and px_cm <= 0:
        raise HTTPException(status_code=400, detail="Giá trị px/cm phải lớn hơn 0")

    try:
        cac_mh = _lay_models()
    except FileNotFoundError as loi:
        raise HTTPException(status_code=503, detail=str(loi)) from loi

    kq = phan_tich_toan_dien(anh, px_cm=px_cm, models=cac_mh, mode=mode)
    do_chin = kq["do_chin"]
    anh_tg = kq["anh_trung_gian"]

    return {
        **kq,
        "label": do_chin["nhan"],
        "confidence": do_chin["do_tin_cay"],
        "processing_time_ms": kq["tong_ms"],
        "visuals": {
            "original": anh_tg["anh_goc"],
            "mask": anh_tg["mask"],
            "segmented": anh_tg["tach_nen"],
            "defect_overlay": anh_tg["overlay_khuyet_tat"],
        },
    }


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend/dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def trang_chu():
        return {"message": "TomatoVision API"}
