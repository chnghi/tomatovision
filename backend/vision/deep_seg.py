from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.segmentation import lay_vung_lon_nhat

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_YOLO_SEG_PATH = MODELS_DIR / "yolo11n-seg.pt"

_MODEL_SEG = None


def _nap_mo_hinh_seg():
    global _MODEL_SEG
    if _MODEL_SEG is None:
        from ultralytics import YOLO

        for ten in ("sam2_t.pt", "yolo11m-seg.pt", "yolo11n-seg.pt"):
            p = MODELS_DIR / ten
            if p.exists():
                _MODEL_SEG = YOLO(str(p))
                return _MODEL_SEG
        _MODEL_SEG = YOLO("yolo11n-seg.pt")
    return _MODEL_SEG


def _loc_bong_do_meps(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fg = mask > 0
    dt_fg = int(np.count_nonzero(fg))
    if dt_fg < 50:
        return mask

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Lọc vùng tối xám bão hòa thấp sát rìa dưới mask (bóng đổ nền)
    bong_toi = fg & (hsv[:, :, 1] < 55) & (hsv[:, :, 2] < 75)
    if not np.any(bong_toi):
        return mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_u8 = np.where(fg, 255, 0).astype(np.uint8)
    trong_ruot = cv2.erode(fg_u8, kernel, iterations=2) > 0
    bong_ria = bong_toi & (~trong_ruot)

    mask_sach = np.where(fg & (~bong_ria), 255, 0).astype(np.uint8)
    if np.count_nonzero(mask_sach) < 0.4 * dt_fg:
        return mask
    mask_lon = lay_vung_lon_nhat(mask_sach)
    return mask_lon if np.any(mask_lon) else mask


def phan_doan_deep(img: np.ndarray, conf: float = 0.25) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")

    cao, rong = img.shape[:2]
    try:
        model = _nap_mo_hinh_seg()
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
                return _loc_bong_do_meps(img, mask_sach)
    except Exception:
        pass

    return phan_doan_hybrid_or_grabcut(img)
