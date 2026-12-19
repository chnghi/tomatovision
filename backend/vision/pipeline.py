from __future__ import annotations

import base64
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import joblib
import numpy as np

from backend.vision.calibration import tu_dong_hieu_chuan_aruco
from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    du_doan_chat_luong_deep,
    nap_mo_hinh_chat_luong_deep,
    tao_gradcam_chat_luong,
)
from backend.vision.deep_seg import phan_doan_deep
from backend.vision.defects import phat_hien_khuyet_tat
from backend.vision.features import (
    extract_features_from_image_and_mask,
    phan_doan_hybrid_or_grabcut,
)
from backend.vision.geometry import phan_tich_hinh_hoc
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH, du_doan_chat_luong
from backend.vision.ripeness import (
    DEFAULT_MODEL_PATH,
    RipenessPredictor,
    _CACHE_RIPENESS,
)


def ma_hoa_png_base64(img: np.ndarray) -> str:
    ok, bo_dem = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Không thể mã hóa ảnh PNG")
    ma = base64.b64encode(bo_dem.tobytes()).decode("ascii")
    return f"data:image/png;base64,{ma}"


def nap_cac_mo_hinh(
    ripeness_path: str | Path = DEFAULT_MODEL_PATH,
    quality_path: str | Path = DEFAULT_QUALITY_MODEL_PATH,
    deep_quality_path: str | Path = DEFAULT_DEEP_QUALITY_PATH,
) -> dict[str, Any]:
    p_chin = Path(ripeness_path)
    p_cl = Path(quality_path)
    if not p_chin.exists():
        raise FileNotFoundError(f"Thiếu file model độ chín: {p_chin}")
    if not p_cl.exists():
        raise FileNotFoundError(f"Thiếu file model chất lượng: {p_cl}")
    key_chin = str(p_chin.resolve())
    if key_chin not in _CACHE_RIPENESS:
        _CACHE_RIPENESS[key_chin] = joblib.load(p_chin)
    kq: dict[str, Any] = {
        "ripeness": _CACHE_RIPENESS[key_chin],
        "quality": joblib.load(p_cl),
    }
    p_deep = Path(deep_quality_path)
    if p_deep.exists():
        kq["deep_quality"] = nap_mo_hinh_chat_luong_deep(p_deep)
    return kq


def _du_doan_do_chin_tu_mask(
    anh: np.ndarray,
    mask: np.ndarray,
    goi_chin: dict[str, Any],
    nguong_tin_cay: float = 0.55,
) -> dict[str, Any]:
    mo_hinh = goi_chin["model"]
    cot_dt: list[str] = list(goi_chin["feature_columns"])
    lop_mh: list[str] = list(goi_chin["classes"])

    dt = extract_features_from_image_and_mask(anh, mask)
    vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)
    nhan_goc = str(mo_hinh.predict(vec)[0])
    mang_xs = mo_hinh.predict_proba(vec)[0]
    ds_lop = list(mo_hinh.classes_)
    xac_suat = {str(c): float(mang_xs[ds_lop.index(c)]) for c in lop_mh}
    do_tin_cay = float(max(xac_suat.values()))

    ly_do = RipenessPredictor._assess_image_quality(anh, mask, dt)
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


def phan_tich_toan_dien(
    img: np.ndarray,
    px_cm: float | None = None,
    models: dict[str, Any] | None = None,
    max_size: int = 320,
    mode: str = "classic",
    kich_thuoc_aruco_cm: float = 5.0,
) -> dict[str, Any]:
    if mode not in ("classic", "deep"):
        raise ValueError("Chế độ phân tích phải là 'classic' hoặc 'deep'")
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Ảnh phải có 3 kênh màu BGR uint8")

    t_bat_dau = perf_counter()
    cac_mh = models if models is not None else nap_cac_mo_hinh()

    nguon_hieu_chuan: str | None = None
    if px_cm is not None and px_cm > 0:
        nguon_hieu_chuan = "thu_cong"
    else:
        kq_aruco = tu_dong_hieu_chuan_aruco(img, kich_thuoc_cm=kich_thuoc_aruco_cm)
        if kq_aruco is not None:
            px_cm = float(kq_aruco["px_cm"])
            nguon_hieu_chuan = "aruco"

    cao_goc, rong_goc = img.shape[:2]
    anh = resize_anh(img, max_size=max_size)
    ty_le_resize = anh.shape[1] / float(rong_goc) if rong_goc > 0 else 1.0

    t0 = perf_counter()
    mask = phan_doan_deep(anh) if mode == "deep" else phan_doan_hybrid_or_grabcut(anh)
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
            "hinh_hoc": phan_tich_hinh_hoc(mask, px_cm=px_cm, ty_le_resize=ty_le_resize),
            "khuyet_tat": {"so_vung": 0, "ty_le_pct": 0.0, "ty_le_tham_den_pct": 0.0},
            "thoi_gian_ms": {
                "phan_doan_ms": round(tg_phan_doan, 2),
                "tong_ms": round(tong_ms, 2),
            },
            "tong_ms": round(tong_ms, 2),
            "anh_trung_gian": {
                "anh_goc": ma_hoa_png_base64(anh),
                "mask": ma_hoa_png_base64(mask),
                "tach_nen": ma_hoa_png_base64(trong),
                "overlay_khuyet_tat": ma_hoa_png_base64(anh),
            },
        }

    t1 = perf_counter()
    kq_chin = _du_doan_do_chin_tu_mask(anh, mask, cac_mh["ripeness"])
    tg_chin = (perf_counter() - t1) * 1000.0

    t2 = perf_counter()
    kq_hinh = phan_tich_hinh_hoc(mask, px_cm=px_cm, ty_le_resize=ty_le_resize)
    tg_hinh = (perf_counter() - t2) * 1000.0

    t3 = perf_counter()
    kq_kt = phat_hien_khuyet_tat(anh, mask)
    tg_kt = (perf_counter() - t3) * 1000.0

    t4 = perf_counter()
    anh_gradcam_b64: str | None = None
    if mode == "deep" and (
        "deep_quality" in cac_mh or DEFAULT_DEEP_QUALITY_PATH.exists()
    ):
        goi_deep = cac_mh.get("deep_quality")
        kq_cl = du_doan_chat_luong_deep(anh, mask, model_bundle=goi_deep)
        anh_gradcam_b64 = ma_hoa_png_base64(
            tao_gradcam_chat_luong(anh, mask, model_bundle=goi_deep)
        )
    else:
        kq_cl = du_doan_chat_luong(anh, mask, model_bundle=cac_mh["quality"])
    tg_cl = (perf_counter() - t4) * 1000.0

    # Nếu không phải cà chua (độ bão hòa quá thấp), đồng bộ chất lượng về UNCERTAIN
    if kq_chin.get("ly_do") and "saturation" in str(kq_chin["ly_do"]).lower():
        kq_cl["nhan"] = "UNCERTAIN"
        kq_cl["ly_do"] = "Ảnh không đủ sắc độ cà chua"
    elif (
        kq_kt["ty_le_tham_den_pct"] >= 3.5
        and kq_kt["ty_le_pct"] >= 8.0
        and kq_cl["nhan"] == "Fresh"
    ):
        kq_cl["nhan"] = "Rotten"
        kq_cl["do_tin_cay"] = round(
            min(0.95, 0.60 + kq_kt["ty_le_tham_den_pct"] / 40.0), 4
        )
        kq_cl["ly_do"] = "Phát hiện vùng thâm/đen lớn trên bề mặt"

    tach_nen = cv2.bitwise_and(anh, anh, mask=mask)
    tong_ms = (perf_counter() - t_bat_dau) * 1000.0

    dt_chin = kq_chin.pop("dac_trung", {})
    dac_trung_mau = {
        k: round(float(dt_chin[k]), 4)
        for k in ("red_ratio", "green_ratio", "yellow_orange_ratio", "lab_a_mean")
        if k in dt_chin
    }

    return {
        "mode": mode,
        "nguon_hieu_chuan": nguon_hieu_chuan,
        "px_cm": px_cm,
        "anh_gradcam_b64": anh_gradcam_b64,
        "do_chin": kq_chin,
        "chat_luong": kq_cl,
        "hinh_hoc": kq_hinh,
        "khuyet_tat": {
            "so_vung": kq_kt["so_vung"],
            "ty_le_pct": kq_kt["ty_le_pct"],
            "ty_le_tham_den_pct": kq_kt["ty_le_tham_den_pct"],
        },
        "dac_trung_mau": dac_trung_mau,
        "thoi_gian_ms": {
            "phan_doan_ms": round(tg_phan_doan, 2),
            "do_chin_ms": round(tg_chin, 2),
            "hinh_hoc_ms": round(tg_hinh, 2),
            "khuyet_tat_ms": round(tg_kt, 2),
            "chat_luong_ms": round(tg_cl, 2),
            "tong_ms": round(tong_ms, 2),
        },
        "tong_ms": round(tong_ms, 2),
        "anh_trung_gian": {
            "anh_goc": ma_hoa_png_base64(anh),
            "mask": ma_hoa_png_base64(mask),
            "tach_nen": ma_hoa_png_base64(tach_nen),
            "overlay_khuyet_tat": ma_hoa_png_base64(kq_kt["overlay"]),
        },
    }


def phan_tich_tu_duong_dan(
    duong_dan: str | Path,
    px_cm: float | None = None,
    models: dict[str, Any] | None = None,
    mode: str = "classic",
    kich_thuoc_aruco_cm: float = 5.0,
) -> dict[str, Any]:
    anh = doc_anh(duong_dan)
    return phan_tich_toan_dien(
        anh,
        px_cm=px_cm,
        models=models,
        mode=mode,
        kich_thuoc_aruco_cm=kich_thuoc_aruco_cm,
    )
