from __future__ import annotations

import base64
import math
from functools import lru_cache

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from backend.vision.pipeline import phan_tich
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH, QualityPredictor
from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

app = FastAPI(title="TomatoVision API", version="0.3.0")


@lru_cache(maxsize=1)
def get_predictor() -> RipenessPredictor | None:
    if not DEFAULT_MODEL_PATH.exists():
        return None
    return RipenessPredictor(DEFAULT_MODEL_PATH)


@lru_cache(maxsize=1)
def get_quality_predictor() -> QualityPredictor | None:
    if not DEFAULT_QUALITY_MODEL_PATH.exists():
        return None
    return QualityPredictor(DEFAULT_QUALITY_MODEL_PATH)


def _encode_png_data_url(anh: np.ndarray) -> str:
    ok, bo_dem = cv2.imencode(".png", anh)
    if not ok:
        raise ValueError("Failed to encode image")
    ma_b64 = base64.b64encode(bo_dem.tobytes()).decode("ascii")
    return f"data:image/png;base64,{ma_b64}"


@app.get("/")
def trang_chu():
    return {"message": "TomatoVision API"}


@app.get("/api/v1/health")
def kiem_tra():
    return {
        "status": "ok",
        "model_ready": DEFAULT_MODEL_PATH.exists(),
        "quality_model_ready": DEFAULT_QUALITY_MODEL_PATH.exists(),
    }


@app.post("/api/v1/analyze")
async def analyze_tomato(
    file: UploadFile = File(...),
    single_crop: bool = Form(True),
    px_per_cm: float | None = Form(None),
    include_visuals: bool = Form(True),
):
    if px_per_cm is not None and (not math.isfinite(px_per_cm) or px_per_cm <= 0):
        raise HTTPException(
            status_code=400, detail="px_per_cm must be a positive finite number"
        )

    du_lieu = await file.read()
    if not du_lieu:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    mang = np.frombuffer(du_lieu, dtype=np.uint8)
    anh = cv2.imdecode(mang, cv2.IMREAD_COLOR)
    if anh is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file")

    try:
        kq = phan_tich(
            anh,
            single_crop=single_crop,
            px_per_cm=px_per_cm,
            ripeness_predictor=get_predictor(),
            quality_predictor=get_quality_predictor(),
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    anh_trung_gian = kq.pop("visuals_raw")
    kq["visuals"] = (
        {
            ten: _encode_png_data_url(anh_item)
            for ten, anh_item in anh_trung_gian.items()
        }
        if include_visuals
        else {}
    )
    return kq
