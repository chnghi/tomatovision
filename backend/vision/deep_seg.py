from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.segmentation import lay_vung_lon_nhat

DEFAULT_YOLO_SEG_PATH = (
    Path(__file__).resolve().parents[2] / "models/yolo11n-seg.pt"
)

_MODEL_YOLO = None


def _nap_yolo_seg():
    global _MODEL_YOLO
    if _MODEL_YOLO is None:
        from ultralytics import YOLO

        duong_dan = (
            str(DEFAULT_YOLO_SEG_PATH)
            if DEFAULT_YOLO_SEG_PATH.exists()
            else "yolo11n-seg.pt"
        )
        _MODEL_YOLO = YOLO(duong_dan)
    return _MODEL_YOLO


def phan_doan_deep(img: np.ndarray, conf: float = 0.25) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")

    cao, rong = img.shape[:2]
    try:
        model = _nap_yolo_seg()
        thiet_bi = 0 if torch.cuda.is_available() else "cpu"
        ket_qua = model.predict(
            img, conf=conf, imgsz=320, device=thiet_bi, verbose=False
        )
        if not ket_qua or ket_qua[0].masks is None:
            return phan_doan_hybrid_or_grabcut(img)

        r = ket_qua[0]
        masks_data = r.masks.data.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
        tam_anh = np.array([rong / 2.0, cao / 2.0])
        dt_min = 0.01 * cao * rong

        mask_tot_nhat = None
        kc_min = float("inf")
        for i, m in enumerate(masks_data):
            if i < len(cls_ids) and cls_ids[i] == 0:
                continue
            m_bin = cv2.resize(
                (m > 0.5).astype(np.uint8) * 255,
                (rong, cao),
                interpolation=cv2.INTER_NEAREST,
            )
            ys, xs = np.where(m_bin > 0)
            if len(xs) < dt_min:
                continue
            tam_m = np.array([float(np.mean(xs)), float(np.mean(ys))])
            kc = float(np.linalg.norm(tam_m - tam_anh))
            if kc < kc_min:
                kc_min = kc
                mask_tot_nhat = m_bin

        if mask_tot_nhat is not None and np.any(mask_tot_nhat):
            mask_sach = lay_vung_lon_nhat(mask_tot_nhat)
            if np.any(mask_sach):
                return mask_sach
    except Exception:
        pass

    return phan_doan_hybrid_or_grabcut(img)
