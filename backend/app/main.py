from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    du_doan_chat_luong_deep_batch,
)
from backend.vision.deep_seg import DEFAULT_YOLO_SEG_PATH, phan_doan_nhieu_qua
from backend.vision.pipeline import _du_doan_do_chin_nhieu_mask, nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh
from backend.vision.ripeness import DEFAULT_MODEL_PATH
from backend.vision.video_eval import phan_tich_video

_MODELS: dict[str, Any] = {}
_VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
_MAX_VIDEO_BYTES = 200 * 1024 * 1024


def _lay_models() -> dict[str, Any]:
    if not _MODELS:
        _MODELS.update(nap_cac_mo_hinh())
    return _MODELS


def _du_mo_hinh() -> bool:
    return (
        DEFAULT_MODEL_PATH.exists()
        and DEFAULT_DEEP_QUALITY_PATH.exists()
        and DEFAULT_YOLO_SEG_PATH.exists()
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if _du_mo_hinh():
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
        "model_ready": _du_mo_hinh(),
    }


def _phan_tich_khung_realtime(anh_goc: np.ndarray, cac_mh: dict[str, Any]) -> dict[str, Any]:
    t0 = perf_counter()
    anh = resize_anh(anh_goc, max_size=320)
    ds_phat_hien = phan_doan_nhieu_qua(anh, conf=0.35, imgsz=320)
    if not ds_phat_hien:
        tong_ms = round((perf_counter() - t0) * 1000.0, 1)
        return {"danh_sach_qua": [], "tong_ms": tong_ms}

    cao, rong = anh.shape[:2]
    masks = [det["mask"] for det in ds_phat_hien]
    ds_chin = _du_doan_do_chin_nhieu_mask(
        anh, masks, cac_mh["ripeness"], target_max_size=128
    )
    ds_cl = du_doan_chat_luong_deep_batch(
        anh, masks, model_bundle=cac_mh.get("deep_quality")
    )

    danh_sach_qua: list[dict[str, Any]] = []
    for det, kq_chin, kq_cl in zip(ds_phat_hien, ds_chin, ds_cl):
        x, y, bw, bh = det["bbox"]
        danh_sach_qua.append(
            {
                "do_chin": kq_chin["nhan"],
                "do_tin_cay_chin": kq_chin["do_tin_cay"],
                "chat_luong": kq_cl["nhan"],
                "do_tin_cay_cl": kq_cl["do_tin_cay"],
                "p_rotten": kq_cl.get("p_rotten", 0.0),
                "bbox": [
                    round(x / rong, 4),
                    round(y / cao, 4),
                    round(bw / rong, 4),
                    round(bh / cao, 4),
                ],
            }
        )

    tong_ms = round((perf_counter() - t0) * 1000.0, 1)
    return {"danh_sach_qua": danh_sach_qua, "tong_ms": tong_ms}


@app.post("/api/v1/analyze-frame")
async def phan_tich_khung_api(file: UploadFile = File(...)):
    du_lieu = await file.read(10 * 1024 * 1024)
    if not du_lieu:
        raise HTTPException(status_code=400, detail="Khung hình rỗng.")
    anh = cv2.imdecode(np.frombuffer(du_lieu, dtype=np.uint8), cv2.IMREAD_COLOR)
    if anh is None:
        raise HTTPException(status_code=400, detail="Không đọc được khung hình.")
    try:
        cac_mh = _lay_models()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return await run_in_threadpool(_phan_tich_khung_realtime, anh, cac_mh)


@app.post("/api/v1/analyze-video")
async def phan_tich_video_api(
    file: UploadFile = File(...),
    sample_fps: float = Query(2.0, ge=0.25, le=10.0),
    max_frames: int = Query(20, ge=1, le=120),
):
    ten_file = file.filename or "upload.webm"
    ext = Path(ten_file).suffix.lower()
    ctype = (file.content_type or "").lower()
    if ext not in _VIDEO_EXTS and not ctype.startswith("video/"):
        raise HTTPException(
            status_code=400,
            detail="Định dạng video không hỗ trợ. Vui lòng dùng .mp4, .webm hoặc .mov.",
        )

    du_lieu = await file.read(_MAX_VIDEO_BYTES + 1)
    if not du_lieu:
        raise HTTPException(status_code=400, detail="File video rỗng.")
    if len(du_lieu) > _MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="File video vượt quá giới hạn 200 MB.")

    try:
        cac_mh = _lay_models()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    suffix = ext if ext in _VIDEO_EXTS else ".webm"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(du_lieu)
            tmp_path = Path(tmp.name)
        return await run_in_threadpool(
            phan_tich_video,
            tmp_path,
            cac_mh,
            sample_fps=sample_fps,
            max_frames=max_frames,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend/dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def trang_chu():
        return {"message": "TomatoVision API"}
