"""Pipeline tổng hợp phân tích trái cà chua (TV-03 / TV-09).

Điều phối tuần tự các module độc lập trong `backend/vision/`:
1. Tiền xử lý và phân đoạn vùng trái cà chua (preprocess / segmentation / features).
2. Phân loại độ chín (ripeness.py) nếu có mô hình độ chín.
3. Khoanh vùng nghi ngờ khuyết tật bề mặt (defects.py - TV-07).
4. Trích đặc trưng kết cấu (GLCM, LBP, độ nhám) và phân loại chất lượng Fresh/Rotten
   (quality.py - TV-08) nếu có mô hình chất lượng.

Nguyên tắc an toàn:
- Thiếu mô hình nào thì báo rõ `available = False` và ghi cảnh báo, không giả lập kết quả.
- Không quy đổi kích thước sang cm/cm² khi chưa có hệ số hiệu chuẩn `px_per_cm`.
- Mask vùng nghi ngờ khuyết tật luôn được tính trên cùng ảnh crop và mask quả.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import cv2
import numpy as np

from backend.vision.defects import CANH_BAO_MAC_DINH, vung_nghi_loi
from backend.vision.features import (
    extract_features_from_image_and_mask,
    phan_doan_hybrid_or_grabcut,
)
from backend.vision.geometry import hinh_hoc, ve_hinh_hoc
from backend.vision.preprocess import resize_anh
from backend.vision.quality import (
    CANH_BAO_CHAT_LUONG,
    QualityPredictor,
    dac_trung_be_mat,
)
from backend.vision.ripeness import RipenessPredictor

DS_DAC_TRUNG_DO_CHIN = (
    "red_ratio",
    "green_ratio",
    "yellow_orange_ratio",
    "lab_a_mean",
    "hsv_h_circular_mean_deg",
    "circularity",
    "solidity",
    "area_ratio",
)

DS_DAC_TRUNG_BE_MAT = (
    "glcm_d1_contrast",
    "glcm_d1_homogeneity",
    "glcm_d1_energy",
    "glcm_d1_correlation",
    "lbp_uniform_ratio",
    "laplacian_std",
    "defect_area_ratio",
)


def _lam_tron_dac_trung(
    dac_trung: dict[str, float], danh_sach: tuple[str, ...]
) -> dict[str, float]:
    return {
        k: round(float(dac_trung[k]), 4) for k in danh_sach if k in dac_trung
    }


def phan_tich(
    img: np.ndarray,
    single_crop: bool = True,
    px_per_cm: float | None = None,
    ripeness_predictor: RipenessPredictor | None = None,
    quality_predictor: QualityPredictor | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline phân tích độ chín, bề mặt và vùng nghi ngờ khuyết tật."""
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải là mảng 3 kênh BGR kiểu uint8")
    if px_per_cm is not None and px_per_cm <= 0:
        raise ValueError("Hệ số hiệu chuẩn px_per_cm phải > 0")

    t0 = perf_counter()
    canh_bao: list[str] = []

    if px_per_cm is None:
        canh_bao.append(
            "Chưa hiệu chuẩn tỷ lệ thực (px_per_cm), không quy đổi kích thước sang cm/cm²."
        )

    # Bước 1 + 2: Phân đoạn và phân loại độ chín
    so_vung = 1
    if ripeness_predictor is not None:
        ds_kq = ripeness_predictor.predict_image(
            img, single_crop=single_crop, return_visuals=True
        )
        if not ds_kq:
            raise ValueError("Không phát hiện được vùng phân tích hợp lệ")
        so_vung = len(ds_kq)
        kq_chin = ds_kq[0]
        anh_crop = kq_chin["crop"]
        mask_qua = kq_chin["mask"]
        anh_tach_nen = kq_chin["segmented"]
        do_chin_kha_dung = True
        ten_model_chin = ripeness_predictor.model_name
        x1, _, x2, _ = kq_chin.get("bbox", (0, 0, img.shape[1], img.shape[0]))
        orig_w = max(1, int(x2 - x1))
    else:
        canh_bao.append("Chưa có mô hình phân loại độ chín (ripeness_best_model.joblib).")
        anh_crop = resize_anh(img, max_size=320)
        orig_w = max(1, int(img.shape[1]))
        mask_qua = phan_doan_hybrid_or_grabcut(anh_crop)
        anh_tach_nen = (
            cv2.bitwise_and(anh_crop, anh_crop, mask=mask_qua)
            if np.any(mask_qua)
            else np.zeros_like(anh_crop)
        )
        dt_tam = (
            extract_features_from_image_and_mask(anh_crop, mask_qua)
            if np.any(mask_qua)
            else {}
        )
        kq_chin = {
            "label": "UNCERTAIN",
            "raw_label": "UNCERTAIN",
            "confidence": 0.0,
            "is_uncertain": True,
            "uncertainty_reason": "Chưa có mô hình độ chín",
            "probabilities": {},
            "features": dt_tam,
            "processing_time_ms": 0.0,
        }
        do_chin_kha_dung = False
        ten_model_chin = "unavailable"

    # Bước 3 + 4: Khoanh vùng nghi ngờ khuyết tật (TV-07) và SVM chất lượng (TV-08)
    if quality_predictor is not None:
        kq_be_mat = quality_predictor.predict_with_mask(
            anh_crop, mask_qua, return_visuals=True
        )
        be_mat_kha_dung = True
        ten_model_cl = quality_predictor.model_name
        mask_loi = kq_be_mat["defect_mask"]
        overlay_loi = kq_be_mat["defect_overlay"]
        mask_choi = kq_be_mat["glare_mask"]
        dt_be_mat = _lam_tron_dac_trung(kq_be_mat["features"], DS_DAC_TRUNG_BE_MAT)
        be_mat = {
            "available": be_mat_kha_dung,
            "model_name": ten_model_cl,
            "label": kq_be_mat["label"],
            "raw_label": kq_be_mat["raw_label"],
            "confidence": round(float(kq_be_mat["confidence"]), 4),
            "is_uncertain": bool(kq_be_mat["is_uncertain"]),
            "uncertainty_reason": kq_be_mat["uncertainty_reason"],
            "probabilities": {
                k: round(float(v), 4) for k, v in kq_be_mat["probabilities"].items()
            },
            "defect_ratio_pct": kq_be_mat["defect_ratio_pct"],
            "defect_region_count": int(kq_be_mat["defect_region_count"]),
            "key_features": dt_be_mat,
            "processing_time_ms": round(float(kq_be_mat["processing_time_ms"]), 2),
            "warning": f"{CANH_BAO_CHAT_LUONG} {CANH_BAO_MAC_DINH}",
        }
    else:
        canh_bao.append("Chưa có mô hình phân loại chất lượng bề mặt (quality.joblib).")
        kq_loi = vung_nghi_loi(anh_crop, mask_qua)
        mask_loi = kq_loi["mask_loi"]
        overlay_loi = kq_loi["overlay"]
        mask_choi = kq_loi["mask_choi"]
        dt_raw = (
            dac_trung_be_mat(anh_crop, mask_qua, ket_qua_loi=kq_loi)
            if kq_loi["hop_le"]
            else {}
        )
        be_mat = {
            "available": False,
            "model_name": "unavailable",
            "label": "UNCERTAIN",
            "raw_label": "UNCERTAIN",
            "confidence": 0.0,
            "is_uncertain": True,
            "uncertainty_reason": "Chưa có mô hình phân loại chất lượng bề mặt",
            "probabilities": {},
            "defect_ratio_pct": kq_loi["ty_le_loi"],
            "defect_region_count": int(kq_loi["so_vung_nghi_ngo"]),
            "key_features": _lam_tron_dac_trung(dt_raw, DS_DAC_TRUNG_BE_MAT),
            "processing_time_ms": 0.0,
            "warning": kq_loi["canh_bao"],
        }

    resized_w = max(1, int(mask_qua.shape[1]))
    resize_scale = resized_w / orig_w
    effective_px_per_cm = (
        px_per_cm * resize_scale if px_per_cm is not None else None
    )
    kq_hinh_hoc = hinh_hoc(mask_qua, px_per_cm=effective_px_per_cm)
    if px_per_cm is not None:
        kq_hinh_hoc["px_per_cm"] = float(px_per_cm)
        kq_hinh_hoc["resize_scale"] = round(float(resize_scale), 6)
    anh_ve_hh = ve_hinh_hoc(anh_crop, mask_qua, kq_hinh_hoc)

    tong_tg_ms = (perf_counter() - t0) * 1000.0

    return {
        "model_name": ten_model_chin,
        "ripeness_available": do_chin_kha_dung,
        "label": kq_chin["label"],
        "raw_label": kq_chin["raw_label"],
        "confidence": round(float(kq_chin["confidence"]), 4),
        "is_uncertain": bool(kq_chin["is_uncertain"]),
        "uncertainty_reason": kq_chin["uncertainty_reason"],
        "probabilities": {
            k: round(float(v), 4) for k, v in kq_chin["probabilities"].items()
        },
        "processing_time_ms": round(float(tong_tg_ms), 2),
        "key_features": _lam_tron_dac_trung(kq_chin["features"], DS_DAC_TRUNG_DO_CHIN),
        "geometry": kq_hinh_hoc,
        "num_regions": so_vung,
        "calibration": {
            "calibrated": px_per_cm is not None,
            "px_per_cm": px_per_cm,
            "unit": "cm" if px_per_cm is not None else "px",
        },
        "surface": be_mat,
        "warnings": canh_bao,
        "visuals_raw": {
            "original": anh_crop,
            "mask": mask_qua,
            "segmented": anh_tach_nen,
            "geometry": anh_ve_hh,
            "defect_mask": mask_loi,
            "defect_overlay": overlay_loi,
            "glare_mask": mask_choi,
        },
    }
