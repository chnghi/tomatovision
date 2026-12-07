from __future__ import annotations

import base64
from functools import lru_cache

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

app = FastAPI(title="TomatoVision API", version="0.2.0")


@lru_cache(maxsize=1)
def get_predictor() -> RipenessPredictor:
    if not DEFAULT_MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {DEFAULT_MODEL_PATH}")
    return RipenessPredictor(DEFAULT_MODEL_PATH)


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
    return {"status": "ok", "model_ready": DEFAULT_MODEL_PATH.exists()}


@app.post("/api/v1/analyze")
async def analyze_tomato(
    file: UploadFile = File(...),
    single_crop: bool = Form(True),
):
    du_lieu = await file.read()
    if not du_lieu:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    mang = np.frombuffer(du_lieu, dtype=np.uint8)
    anh = cv2.imdecode(mang, cv2.IMREAD_COLOR)
    if anh is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file")

    bo_du_doan = get_predictor()
    ket_qua = bo_du_doan.predict_image(
        anh, single_crop=single_crop, return_visuals=True
    )
    if not ket_qua:
        raise HTTPException(status_code=422, detail="No regions could be analyzed")

    kq_chinh = ket_qua[0]
    ds_dac_trung_chinh = [
        "red_ratio",
        "green_ratio",
        "yellow_orange_ratio",
        "lab_a_mean",
        "hsv_h_circular_mean_deg",
        "circularity",
        "solidity",
        "area_ratio",
    ]
    dac_trung_chinh = {
        k: round(float(kq_chinh["features"][k]), 4)
        for k in ds_dac_trung_chinh
        if k in kq_chinh["features"]
    }

    return {
        "model_name": bo_du_doan.model_name,
        "label": kq_chinh["label"],
        "raw_label": kq_chinh["raw_label"],
        "confidence": round(float(kq_chinh["confidence"]), 4),
        "is_uncertain": bool(kq_chinh["is_uncertain"]),
        "uncertainty_reason": kq_chinh["uncertainty_reason"],
        "probabilities": {
            k: round(float(v), 4) for k, v in kq_chinh["probabilities"].items()
        },
        "processing_time_ms": round(float(kq_chinh["processing_time_ms"]), 2),
        "key_features": dac_trung_chinh,
        "num_regions": len(ket_qua),
        "visuals": {
            "original": _encode_png_data_url(kq_chinh["crop"]),
            "mask": _encode_png_data_url(kq_chinh["mask"]),
            "segmented": _encode_png_data_url(kq_chinh["segmented"]),
        },
    }
