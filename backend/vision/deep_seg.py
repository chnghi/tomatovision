from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
import torch

from backend.vision.segmentation import lay_vung_lon_nhat

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_YOLO_SEG_PATH = MODELS_DIR / "yolo11n-seg-tomato.pt"

_MODEL_SEG = None
_YOLO_LOCK = threading.Lock()


def _nap_mo_hinh_seg():
    global _MODEL_SEG
    if _MODEL_SEG is None:
        from ultralytics import YOLO

        if not DEFAULT_YOLO_SEG_PATH.exists():
            raise FileNotFoundError(f"Thiếu model phân đoạn: {DEFAULT_YOLO_SEG_PATH}")
        _MODEL_SEG = YOLO(str(DEFAULT_YOLO_SEG_PATH))
    return _MODEL_SEG


def phan_doan_deep(img: np.ndarray, conf: float = 0.35) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if int(img.min()) == int(img.max()):
        return np.zeros(img.shape[:2], dtype=np.uint8)

    cao, rong = img.shape[:2]
    thiet_bi = 0 if torch.cuda.is_available() else "cpu"
    with _YOLO_LOCK:
        model = _nap_mo_hinh_seg()
        ket_qua = model.predict(
            img, conf=conf, imgsz=320, device=thiet_bi, verbose=False
        )
    if not ket_qua or ket_qua[0].masks is None:
        return np.zeros((cao, rong), dtype=np.uint8)

    r = ket_qua[0]
    masks_data = r.masks.data.cpu().numpy()
    dt_min = 0.01 * cao * rong

    mask_tot_nhat = None
    dt_max = 0
    for m in masks_data:
        m_bin = cv2.resize(
            (m > 0.5).astype(np.uint8) * 255,
            (rong, cao),
            interpolation=cv2.INTER_NEAREST,
        )
        dt = int(np.count_nonzero(m_bin))
        if dt < dt_min:
            continue
        if dt > dt_max:
            dt_max = dt
            mask_tot_nhat = m_bin

    if mask_tot_nhat is None or not np.any(mask_tot_nhat):
        return np.zeros((cao, rong), dtype=np.uint8)

    mask_sach = lay_vung_lon_nhat(mask_tot_nhat)
    return mask_sach if np.any(mask_sach) else np.zeros((cao, rong), dtype=np.uint8)


def phan_doan_nhieu_qua(
    img: np.ndarray,
    conf: float = 0.35,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.90,
    imgsz: int = 320,
) -> list[dict[str, Any]]:
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if int(img.min()) == int(img.max()):
        return []

    cao, rong = img.shape[:2]
    thiet_bi = 0 if torch.cuda.is_available() else "cpu"
    with _YOLO_LOCK:
        model = _nap_mo_hinh_seg()
        ket_qua = model.predict(
            img, conf=conf, imgsz=imgsz, device=thiet_bi, verbose=False
        )
    if not ket_qua or ket_qua[0].masks is None:
        return []

    r = ket_qua[0]
    masks_data = r.masks.data.cpu().numpy()
    confs = (
        r.boxes.conf.cpu().numpy().tolist()
        if r.boxes is not None and r.boxes.conf is not None
        else [1.0] * len(masks_data)
    )
    dt_min = min_area_ratio * cao * rong

    danh_sach: list[dict[str, Any]] = []
    for idx, m in enumerate(masks_data):
        m_bin = cv2.resize(
            (m > 0.5).astype(np.uint8) * 255,
            (rong, cao),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_sach = lay_vung_lon_nhat(m_bin)
        dt = int(np.count_nonzero(mask_sach))
        if dt < dt_min or dt > max_area_ratio * cao * rong:
            continue
        x, y, bw, bh = cv2.boundingRect(mask_sach)
        if bh <= 0 or bw <= 0:
            continue
        aspect = bw / float(bh)
        if aspect > 2.5 or aspect < 0.4:
            continue
        contours, _ = cv2.findContours(mask_sach, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c_lon = max(contours, key=cv2.contourArea)
            hull_area = float(cv2.contourArea(cv2.convexHull(c_lon)))
            if hull_area > 0 and (cv2.contourArea(c_lon) / hull_area) < 0.65:
                continue
        danh_sach.append(
            {
                "mask": mask_sach,
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "conf": round(float(confs[idx]) if idx < len(confs) else 1.0, 4),
                "area": dt,
            }
        )

    danh_sach.sort(key=lambda item: item["area"], reverse=True)
    return danh_sach
