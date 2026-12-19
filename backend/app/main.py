from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.vision.calibration import tu_dong_hieu_chuan_aruco
from backend.vision.pipeline import nap_cac_mo_hinh, phan_tich_toan_dien
from backend.vision.preprocess import resize_anh
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH
from backend.vision.ripeness import DEFAULT_MODEL_PATH
from backend.vision.volume_3d import uoc_luong_3d_tu_nhieu_goc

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
    kich_thuoc_aruco_cm: float = Form(5.0),
):
    _ = single_crop
    if mode not in ("classic", "deep"):
        raise HTTPException(status_code=400, detail="Chế độ phân tích không hợp lệ")
    if kich_thuoc_aruco_cm <= 0:
        raise HTTPException(status_code=400, detail="Kích thước ArUco phải lớn hơn 0")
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

    kq = phan_tich_toan_dien(
        anh,
        px_cm=px_cm,
        models=cac_mh,
        mode=mode,
        kich_thuoc_aruco_cm=kich_thuoc_aruco_cm,
    )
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


@app.post("/api/v1/analyze-3d")
async def analyze_tomato_3d(
    files: list[UploadFile] = File(...),
    px_cm: float | None = Form(None),
    kich_thuoc_aruco_cm: float = Form(5.0),
    rho: float = Form(0.95),
    mode: str = Form("deep"),
):
    if len(files) < 2 or len(files) > 4:
        raise HTTPException(status_code=400, detail="Cần từ 2 đến 4 ảnh nhiều góc")
    if mode not in ("classic", "deep"):
        raise HTTPException(status_code=400, detail="Chế độ phân tích không hợp lệ")
    if px_cm is not None and px_cm <= 0:
        raise HTTPException(status_code=400, detail="Giá trị px/cm phải lớn hơn 0")
    if kich_thuoc_aruco_cm <= 0 or rho <= 0:
        raise HTTPException(status_code=400, detail="Tham số hiệu chuẩn không hợp lệ")

    t0 = perf_counter()
    ds_anh_goc: list[np.ndarray] = []
    ds_anh_nho: list[np.ndarray] = []
    for tep in files:
        du_lieu = await tep.read()
        if not du_lieu:
            raise HTTPException(status_code=400, detail="Có tệp ảnh rỗng")
        anh = cv2.imdecode(np.frombuffer(du_lieu, dtype=np.uint8), cv2.IMREAD_COLOR)
        if anh is None:
            raise HTTPException(status_code=400, detail="Không thể đọc một trong các ảnh")
        ds_anh_goc.append(anh)
        ds_anh_nho.append(resize_anh(anh, max_size=320))

    ty_le_resize = ds_anh_nho[0].shape[1] / float(ds_anh_goc[0].shape[1])
    nguon_hieu_chuan: str | None = None
    if px_cm is not None and px_cm > 0:
        nguon_hieu_chuan = "thu_cong"
    else:
        kq_aruco = tu_dong_hieu_chuan_aruco(
            ds_anh_goc[0], kich_thuoc_cm=kich_thuoc_aruco_cm
        )
        if kq_aruco is not None:
            px_cm = float(kq_aruco["px_cm"])
            nguon_hieu_chuan = "aruco"

    try:
        kq_3d = uoc_luong_3d_tu_nhieu_goc(
            ds_anh_nho,
            px_cm=px_cm,
            ty_le_resize=ty_le_resize,
            rho=rho,
            mode=mode,
        )
    except ValueError as loi:
        raise HTTPException(status_code=422, detail=str(loi)) from loi

    tong_ms = round((perf_counter() - t0) * 1000.0, 2)
    return {
        "so_goc": kq_3d["so_goc"],
        "the_tich_px3": kq_3d["the_tich_px3"],
        "the_tich_cm3": kq_3d["the_tich_cm3"],
        "khoi_luong_g": kq_3d["khoi_luong_g"],
        "px_cm": px_cm,
        "nguon_hieu_chuan": nguon_hieu_chuan,
        "anh_3d_b64": kq_3d["anh_3d_b64"],
        "mesh_3d": kq_3d["mesh_3d"],
        "tong_ms": tong_ms,
    }


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend/dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def trang_chu():
        return {"message": "TomatoVision API"}
