from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from backend.vision.segmentation import lay_vung_lon_nhat

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_YOLO_SEG_PATH = MODELS_DIR / "yolo11n-seg.pt"

_MODEL_SEG = None


def _nap_mo_hinh_seg():
    global _MODEL_SEG
    if _MODEL_SEG is None:
        from ultralytics import YOLO

        if not DEFAULT_YOLO_SEG_PATH.exists():
            raise FileNotFoundError(f"Thiếu model phân đoạn: {DEFAULT_YOLO_SEG_PATH}")
        _MODEL_SEG = YOLO(str(DEFAULT_YOLO_SEG_PATH))
    return _MODEL_SEG


def phan_doan_deep(img: np.ndarray, conf: float = 0.25) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")

    cao, rong = img.shape[:2]
    model = _nap_mo_hinh_seg()
    thiet_bi = 0 if torch.cuda.is_available() else "cpu"
    ket_qua = model.predict(
        img, conf=conf, imgsz=320, device=thiet_bi, verbose=False
    )
    if not ket_qua or ket_qua[0].masks is None:
        return np.zeros((cao, rong), dtype=np.uint8)

    r = ket_qua[0]
    masks_data = r.masks.data.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
    dt_min = 0.01 * cao * rong

    mask_tot_nhat = None
    dt_max = 0
    for i, m in enumerate(masks_data):
        if i < len(cls_ids) and cls_ids[i] == 0:
            continue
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
