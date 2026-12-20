from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    du_doan_chat_luong_deep,
)
from backend.vision.deep_seg import phan_doan_deep
from backend.vision.defects import phat_hien_khuyet_tat
from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.pipeline import (
    _du_doan_do_chin_tu_mask,
    nap_cac_mo_hinh,
    phan_tich_toan_dien,
)
from backend.vision.preprocess import resize_anh
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH, du_doan_chat_luong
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


def _phan_tich_frame_nhanh(
    anh_goc: np.ndarray,
    cac_mh: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    t0 = perf_counter()
    anh = resize_anh(anh_goc, max_size=320)
    mask = phan_doan_deep(anh) if mode == "deep" else phan_doan_hybrid_or_grabcut(anh)

    if not np.any(mask):
        tong_ms = round((perf_counter() - t0) * 1000.0, 1)
        return {
            "do_chin": "UNCERTAIN",
            "do_tin_cay_chin": 0.0,
            "chat_luong": "UNCERTAIN",
            "do_tin_cay_cl": 0.0,
            "ty_le_khuyet_tat": 0.0,
            "bbox": None,
            "tong_ms": tong_ms,
            "fps": round(1000.0 / max(tong_ms, 1.0), 1),
        }

    cao, rong = mask.shape
    x, y, bw, bh = cv2.boundingRect(np.where(mask > 0, 255, 0).astype(np.uint8))
    bbox = [
        round(x / rong, 4),
        round(y / cao, 4),
        round(bw / rong, 4),
        round(bh / cao, 4),
    ]

    kq_chin = _du_doan_do_chin_tu_mask(anh, mask, cac_mh["ripeness"])
    kq_kt = phat_hien_khuyet_tat(anh, mask)

    if mode == "deep" and (
        "deep_quality" in cac_mh or DEFAULT_DEEP_QUALITY_PATH.exists()
    ):
        kq_cl = du_doan_chat_luong_deep(
            anh, mask, model_bundle=cac_mh.get("deep_quality"), kq_khuyet_tat=kq_kt
        )
    else:
        kq_cl = du_doan_chat_luong(anh, mask, model_bundle=cac_mh["quality"])
        if (
            kq_kt["ty_le_tham_den_pct"] >= 3.5
            and kq_kt["ty_le_pct"] >= 8.0
            and kq_cl["nhan"] == "Fresh"
        ):
            kq_cl["nhan"] = "Rotten"
            kq_cl["do_tin_cay"] = round(
                min(0.95, 0.60 + kq_kt["ty_le_tham_den_pct"] / 40.0), 4
            )

    if kq_chin.get("ly_do") and "saturation" in str(kq_chin["ly_do"]).lower():
        kq_cl["nhan"] = "UNCERTAIN"

    xs_cl = kq_cl.get("xac_suat", {})
    print(
        f"[RT] do_chin={kq_chin['nhan']} | "
        f"cl_model={kq_cl.get('nhan_goc', kq_cl['nhan'])} "
        f"(fresh={xs_cl.get('Fresh', 0):.2f}, rotten={xs_cl.get('Rotten', 0):.2f}) | "
        f"kt={kq_kt['ty_le_pct']}% | tham_den={kq_kt['ty_le_tham_den_pct']}% | "
        f"nguon={kq_cl.get('nguon_quyet_dinh', 'classic')}"
    )

    tong_ms = round((perf_counter() - t0) * 1000.0, 1)
    return {
        "do_chin": kq_chin["nhan"],
        "do_tin_cay_chin": kq_chin["do_tin_cay"],
        "chat_luong": kq_cl["nhan"],
        "do_tin_cay_cl": kq_cl["do_tin_cay"],
        "ty_le_khuyet_tat": kq_kt["ty_le_pct"],
        "bbox": bbox,
        "tong_ms": tong_ms,
        "fps": round(1000.0 / max(tong_ms, 1.0), 1),
    }


@app.websocket("/ws/realtime")
async def ws_realtime(ws: WebSocket):
    await ws.accept()
    try:
        cac_mh = _lay_models()
    except FileNotFoundError:
        await ws.send_json({"error": "Thiếu file model"})
        await ws.close()
        return

    mode_mac_dinh = ws.query_params.get("mode", "deep")
    if mode_mac_dinh not in ("classic", "deep"):
        mode_mac_dinh = "deep"

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            mode = mode_mac_dinh
            du_lieu: bytes | None = msg.get("bytes")
            if du_lieu is None and msg.get("text"):
                try:
                    payload = json.loads(msg["text"])
                    if payload.get("mode") in ("classic", "deep"):
                        mode = payload["mode"]
                    chuoi = str(payload.get("image", ""))
                    if "," in chuoi:
                        chuoi = chuoi.split(",", 1)[1]
                    du_lieu = base64.b64decode(chuoi) if chuoi else b""
                except Exception:
                    du_lieu = b""

            if not du_lieu:
                await ws.send_json(
                    {
                        "do_chin": "UNCERTAIN",
                        "do_tin_cay_chin": 0.0,
                        "chat_luong": "UNCERTAIN",
                        "do_tin_cay_cl": 0.0,
                        "ty_le_khuyet_tat": 0.0,
                        "bbox": None,
                        "tong_ms": 0.0,
                        "fps": 0.0,
                    }
                )
                continue

            anh = cv2.imdecode(np.frombuffer(du_lieu, dtype=np.uint8), cv2.IMREAD_COLOR)
            if anh is None:
                await ws.send_json({"error": "Không đọc được khung hình"})
                continue

            kq = _phan_tich_frame_nhanh(anh, cac_mh, mode)
            await ws.send_json(kq)
    except WebSocketDisconnect:
        pass


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend/dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def trang_chu():
        return {"message": "TomatoVision API"}
