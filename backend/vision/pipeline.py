from __future__ import annotations

import base64
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import joblib
import numpy as np

from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    du_doan_chat_luong_deep,
    nap_mo_hinh_chat_luong_deep,
)
from backend.vision.deep_seg import DEFAULT_YOLO_SEG_PATH, phan_doan_deep
from backend.vision.defects import khu_choi_inpaint
from backend.vision.features import extract_features_from_image_and_mask
from backend.vision.geometry import phan_tich_hinh_hoc, uoc_luong_mm_per_px_aruco
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.ripeness import (
    DEFAULT_MODEL_PATH,
    RipenessPredictor,
    _CACHE_RIPENESS,
    toi_uu_suy_luan_don_le,
)


def ma_hoa_png_base64(img: np.ndarray) -> str:
    ok, bo_dem = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Không thể mã hóa ảnh PNG")
    ma = base64.b64encode(bo_dem.tobytes()).decode("ascii")
    return f"data:image/png;base64,{ma}"


def nap_cac_mo_hinh(
    ripeness_path: str | Path = DEFAULT_MODEL_PATH,
    deep_quality_path: str | Path = DEFAULT_DEEP_QUALITY_PATH,
) -> dict[str, Any]:
    p_chin = Path(ripeness_path)
    p_deep = Path(deep_quality_path)
    if not p_chin.exists():
        raise FileNotFoundError(f"Thiếu file model độ chín: {p_chin}")
    if not p_deep.exists():
        raise FileNotFoundError(f"Thiếu file model chất lượng: {p_deep}")
    if not DEFAULT_YOLO_SEG_PATH.exists():
        raise FileNotFoundError(f"Thiếu file model phân đoạn: {DEFAULT_YOLO_SEG_PATH}")
    key_chin = str(p_chin.resolve())
    if key_chin not in _CACHE_RIPENESS:
        goi_nap = joblib.load(p_chin)
        toi_uu_suy_luan_don_le(goi_nap["model"])
        _CACHE_RIPENESS[key_chin] = goi_nap
    return {
        "ripeness": _CACHE_RIPENESS[key_chin],
        "deep_quality": nap_mo_hinh_chat_luong_deep(p_deep),
    }


def _cat_crop_va_mask(
    anh: np.ndarray,
    mask: np.ndarray,
    anh_sach: np.ndarray | None = None,
    pad_ratio: float = 0.10,
    target_max_size: int = 320,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return anh, mask, anh_sach

    cao, rong = anh.shape[:2]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    px = int(round(bw * pad_ratio))
    py = int(round(bh * pad_ratio))

    x1p, y1p = max(0, x1 - px), max(0, y1 - py)
    x2p, y2p = min(rong, x2 + 1 + px), min(cao, y2 + 1 + py)

    crop = anh[y1p:y2p, x1p:x2p]
    crop_mask = mask[y1p:y2p, x1p:x2p]
    crop_sach = anh_sach[y1p:y2p, x1p:x2p] if anh_sach is not None else None

    ch, cw = crop.shape[:2]
    canh_lon = max(ch, cw)
    if canh_lon > 0 and canh_lon != target_max_size:
        ty_le = target_max_size / float(canh_lon)
        nw = max(1, int(round(cw * ty_le)))
        nh = max(1, int(round(ch * ty_le)))
        interp = cv2.INTER_AREA if ty_le < 1.0 else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (nw, nh), interpolation=interp)
        crop_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if crop_sach is not None:
            crop_sach = cv2.resize(crop_sach, (nw, nh), interpolation=interp)

    return crop, crop_mask, crop_sach


def _du_doan_do_chin_tu_mask(
    anh: np.ndarray,
    mask: np.ndarray,
    goi_chin: dict[str, Any],
    nguong_tin_cay: float = 0.38,
    anh_sach: np.ndarray | None = None,
) -> dict[str, Any]:
    mo_hinh = goi_chin["model"]
    cot_dt: list[str] = list(goi_chin["feature_columns"])
    lop_mh: list[str] = list(goi_chin["classes"])

    # Crop tightly around the tomato and normalize to 320px to match training distribution.
    crop, crop_mask, crop_sach = _cat_crop_va_mask(anh, mask, anh_sach=anh_sach)
    if not np.any(crop_mask):
        return {
            "nhan": "UNCERTAIN",
            "nhan_goc": "UNCERTAIN",
            "do_tin_cay": 0.0,
            "is_uncertain": True,
            "ly_do": "Không phát hiện được vùng trái cà chua",
            "xac_suat": {str(c): 0.0 for c in lop_mh},
            "dac_trung": {},
        }
    anh_inp = crop_sach if crop_sach is not None else khu_choi_inpaint(crop, crop_mask)
    dt = extract_features_from_image_and_mask(anh_inp, crop_mask)
    vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)
    mang_xs = mo_hinh.predict_proba(vec)[0]
    ds_lop = list(mo_hinh.classes_)
    scales: dict[str, float] = goi_chin.get("class_scales") or {}
    scores = np.array([mang_xs[i] * float(scales.get(str(ds_lop[i]), 1.0)) for i in range(len(ds_lop))], dtype=np.float64)
    nhan_goc = str(ds_lop[int(np.argmax(scores))])
    xac_suat = {str(c): float(mang_xs[ds_lop.index(c)]) for c in lop_mh}
    do_tin_cay = float(xac_suat.get(nhan_goc, max(xac_suat.values())))

    ly_do = RipenessPredictor._assess_image_quality(crop, crop_mask, dt)
    if ly_do is None and do_tin_cay < nguong_tin_cay:
        ly_do = f"Độ tin cậy thấp ({do_tin_cay:.2f} < {nguong_tin_cay:.2f})"

    return {
        "nhan": "UNCERTAIN" if ly_do else nhan_goc,
        "nhan_goc": nhan_goc,
        "do_tin_cay": round(do_tin_cay, 4),
        "is_uncertain": ly_do is not None,
        "ly_do": ly_do,
        "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
        "dac_trung": dt,
    }


def _du_doan_do_chin_nhieu_mask(
    anh: np.ndarray,
    masks: list[np.ndarray],
    goi_chin: dict[str, Any],
    nguong_tin_cay: float = 0.38,
    target_max_size: int = 160,
) -> list[dict[str, Any]]:
    if not masks:
        return []

    mo_hinh = goi_chin["model"]
    cot_dt: list[str] = list(goi_chin["feature_columns"])
    lop_mh: list[str] = list(goi_chin["classes"])
    ds_lop = list(mo_hinh.classes_)

    ket_qua: list[dict[str, Any] | None] = [None] * len(masks)
    valid_indices: list[int] = []
    crops_info: list[tuple[np.ndarray, np.ndarray, dict[str, float]]] = []
    vectors: list[list[float]] = []

    for i, mask in enumerate(masks):
        crop, crop_mask, _ = _cat_crop_va_mask(
            anh, mask, pad_ratio=0.10, target_max_size=target_max_size
        )
        if not np.any(crop_mask):
            ket_qua[i] = {
                "nhan": "UNCERTAIN",
                "nhan_goc": "UNCERTAIN",
                "do_tin_cay": 0.0,
                "is_uncertain": True,
                "ly_do": "Không phát hiện được vùng trái cà chua",
                "xac_suat": {str(c): 0.0 for c in lop_mh},
            }
            continue
        anh_inp = khu_choi_inpaint(crop, crop_mask)
        dt = extract_features_from_image_and_mask(anh_inp, crop_mask)
        # Scale area_px back to 320px reference if resized smaller for speed.
        if target_max_size < 320 and "area_px" in dt:
            dt["area_px"] = dt["area_px"] * ((320.0 / float(target_max_size)) ** 2)
        valid_indices.append(i)
        crops_info.append((crop, crop_mask, dt))
        vectors.append([dt[c] for c in cot_dt])

    if vectors:
        mang_xs_all = mo_hinh.predict_proba(np.asarray(vectors, dtype=np.float64))
        scales: dict[str, float] = goi_chin.get("class_scales") or {}
        mult = np.array([float(scales.get(str(c), 1.0)) for c in ds_lop], dtype=np.float64)
        for idx_orig, (crop, crop_mask, dt), mang_xs in zip(valid_indices, crops_info, mang_xs_all):
            nhan_goc = str(ds_lop[int(np.argmax(mang_xs * mult))])
            xac_suat = {str(c): float(mang_xs[ds_lop.index(c)]) for c in lop_mh}
            do_tin_cay = float(xac_suat.get(nhan_goc, max(xac_suat.values())))

            ly_do = RipenessPredictor._assess_image_quality(crop, crop_mask, dt)
            if ly_do is None and do_tin_cay < nguong_tin_cay:
                ly_do = f"Độ tin cậy thấp ({do_tin_cay:.2f} < {nguong_tin_cay:.2f})"

            ket_qua[idx_orig] = {
                "nhan": "UNCERTAIN" if ly_do else nhan_goc,
                "nhan_goc": nhan_goc,
                "do_tin_cay": round(do_tin_cay, 4),
                "is_uncertain": ly_do is not None,
                "ly_do": ly_do,
                "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
            }
    return [item for item in ket_qua if item is not None]


def phan_tich_toan_dien(
    img: np.ndarray,
    models: dict[str, Any] | None = None,
    max_size: int = 320,
) -> dict[str, Any]:
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Ảnh phải có 3 kênh màu BGR uint8")

    t_bat_dau = perf_counter()
    cac_mh = models if models is not None else nap_cac_mo_hinh()

    anh = resize_anh(img, max_size=max_size)
    mm_per_px = uoc_luong_mm_per_px_aruco(anh)

    t0 = perf_counter()
    mask = phan_doan_deep(anh)
    tg_phan_doan = (perf_counter() - t0) * 1000.0

    if not np.any(mask):
        tong_ms = (perf_counter() - t_bat_dau) * 1000.0
        trong = np.zeros_like(anh)
        return {
            "do_chin": {
                "nhan": "UNCERTAIN",
                "nhan_goc": "UNCERTAIN",
                "do_tin_cay": 0.0,
                "is_uncertain": True,
                "ly_do": "Không phát hiện được vùng trái cà chua",
                "xac_suat": {"UNRIPE": 0.0, "SEMI_RIPE": 0.0, "RIPE": 0.0},
            },
            "chat_luong": {
                "nhan": "UNCERTAIN",
                "nhan_goc": "UNCERTAIN",
                "do_tin_cay": 0.0,
                "xac_suat": {"Fresh": 0.0, "Rotten": 0.0},
                "ly_do": "Mask rỗng",
            },
            "hinh_hoc": phan_tich_hinh_hoc(mask),
            "thoi_gian_ms": {
                "phan_doan_ms": round(tg_phan_doan, 2),
                "tong_ms": round(tong_ms, 2),
            },
            "tong_ms": round(tong_ms, 2),
            "anh_trung_gian": {
                "anh_goc": ma_hoa_png_base64(anh),
                "mask": ma_hoa_png_base64(mask),
                "tach_nen": ma_hoa_png_base64(trong),
            },
        }

    anh_sach = khu_choi_inpaint(anh, mask)

    t1 = perf_counter()
    kq_chin = _du_doan_do_chin_tu_mask(anh, mask, cac_mh["ripeness"], anh_sach=anh_sach)
    tg_chin = (perf_counter() - t1) * 1000.0

    t2 = perf_counter()
    kq_hinh = phan_tich_hinh_hoc(mask, mm_per_px=mm_per_px)
    tg_hinh = (perf_counter() - t2) * 1000.0

    t3 = perf_counter()
    kq_cl = du_doan_chat_luong_deep(
        anh, mask, model_bundle=cac_mh.get("deep_quality")
    )
    tg_cl = (perf_counter() - t3) * 1000.0

    tach_nen = cv2.bitwise_and(anh, anh, mask=mask)
    tong_ms = (perf_counter() - t_bat_dau) * 1000.0

    dt_chin = kq_chin.pop("dac_trung", {})
    dac_trung_mau = {
        k: round(float(dt_chin[k]), 4)
        for k in ("red_ratio", "green_ratio", "yellow_orange_ratio", "lab_a_mean")
        if k in dt_chin
    }

    return {
        "do_chin": kq_chin,
        "chat_luong": kq_cl,
        "hinh_hoc": kq_hinh,
        "dac_trung_mau": dac_trung_mau,
        "thoi_gian_ms": {
            "phan_doan_ms": round(tg_phan_doan, 2),
            "do_chin_ms": round(tg_chin, 2),
            "hinh_hoc_ms": round(tg_hinh, 2),
            "chat_luong_ms": round(tg_cl, 2),
            "tong_ms": round(tong_ms, 2),
        },
        "tong_ms": round(tong_ms, 2),
        "anh_trung_gian": {
            "anh_goc": ma_hoa_png_base64(anh),
            "mask": ma_hoa_png_base64(mask),
            "tach_nen": ma_hoa_png_base64(tach_nen),
        },
    }


def phan_tich_tu_duong_dan(
    duong_dan: str | Path,
    models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    anh = doc_anh(duong_dan)
    return phan_tich_toan_dien(
        anh,
        models=models,
    )
