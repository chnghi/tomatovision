from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from backend.vision.defects import phat_hien_khuyet_tat

DEFAULT_QUALITY_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models/quality_best_model.joblib"
)

QUALITY_FEATURE_COLUMNS: list[str] = [
    "hsv_h_sin_mean",
    "hsv_h_cos_mean",
    "hsv_s_mean",
    "hsv_s_std",
    "hsv_v_mean",
    "hsv_v_std",
    "lab_l_mean",
    "lab_l_std",
    "lab_l_p10",
    "lab_l_p50",
    "lab_l_p90",
    "lab_a_mean",
    "lab_a_std",
    "lab_a_p10",
    "lab_a_p50",
    "lab_a_p90",
    "lab_b_mean",
    "lab_b_std",
    "lab_b_p10",
    "lab_b_p50",
    "lab_b_p90",
    "ty_le_toi",
    "ty_le_nau_xam",
    "ty_le_lech_mau",
    "kt_ty_le_pct",
    "kt_so_vung",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    *[f"lbp_{i}" for i in range(10)],
    "lap_mean",
    "lap_std",
    "lap_p90",
    "sobel_mean",
    "sobel_std",
    "sobel_p90",
]


def trich_dac_trung_chat_luong(
    img: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    fg = mask > 0
    if not np.any(fg):
        raise ValueError("Mask rỗng, không thể trích đặc trưng chất lượng")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    xam = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h_fg = hsv[:, :, 0][fg]
    s_fg = hsv[:, :, 1][fg]
    v_fg = hsv[:, :, 2][fg]
    theta = 2.0 * np.pi * (h_fg / 180.0)

    l_fg = lab[:, :, 0][fg]
    a_fg = lab[:, :, 1][fg]
    b_fg = lab[:, :, 2][fg]

    l_p10, l_p50, l_p90 = np.percentile(l_fg, [10, 50, 90])
    a_p10, a_p50, a_p90 = np.percentile(a_fg, [10, 50, 90])
    b_p10, b_p50, b_p90 = np.percentile(b_fg, [10, 50, 90])

    n_fg = float(len(l_fg))
    ty_le_toi = float(np.sum((l_fg < 75.0) | (v_fg < 85.0)) / n_fg)
    ty_le_nau_xam = float(
        np.sum(
            ((l_fg < 120.0) & (s_fg < 90.0))
            | ((h_fg >= 10.0) & (h_fg <= 30.0) & (v_fg < 130.0))
        )
        / n_fg
    )
    lech_med = np.sqrt(
        (l_fg - l_p50) ** 2 + (a_fg - a_p50) ** 2 + (b_fg - b_p50) ** 2
    )
    ty_le_lech_mau = float(np.sum(lech_med > 25.0) / n_fg)

    kt = phat_hien_khuyet_tat(img, mask)

    ys, xs = np.where(fg)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    xam_roi = xam[y1:y2, x1:x2]
    fg_roi = fg[y1:y2, x1:x2]
    xam_32 = (xam_roi // 8).astype(np.uint8)
    # Đặt pixel nền trong ROI thành 0 để GLCM tập trung vào bề mặt trái
    xam_32[~fg_roi] = 0

    if xam_32.shape[0] >= 3 and xam_32.shape[1] >= 3:
        glcm = graycomatrix(
            xam_32,
            distances=[1, 2],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=32,
            symmetric=True,
            normed=True,
        )
        glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
        glcm_homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
        glcm_energy = float(np.mean(graycoprops(glcm, "energy")))
        glcm_correlation = float(np.mean(graycoprops(glcm, "correlation")))
    else:
        glcm_contrast = glcm_homogeneity = glcm_energy = glcm_correlation = 0.0

    lbp = local_binary_pattern(xam, P=8, R=1, method="uniform")
    lbp_fg = lbp[fg]
    hist_lbp, _ = np.histogram(lbp_fg, bins=10, range=(0.0, 10.0))
    hist_lbp = hist_lbp.astype(np.float64) / n_fg

    lap = np.abs(cv2.Laplacian(xam, cv2.CV_32F, ksize=3))[fg]
    gx = cv2.Sobel(xam, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(xam, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.magnitude(gx, gy)[fg]

    dt: dict[str, float] = {
        "hsv_h_sin_mean": float(np.mean(np.sin(theta))),
        "hsv_h_cos_mean": float(np.mean(np.cos(theta))),
        "hsv_s_mean": float(np.mean(s_fg)),
        "hsv_s_std": float(np.std(s_fg)),
        "hsv_v_mean": float(np.mean(v_fg)),
        "hsv_v_std": float(np.std(v_fg)),
        "lab_l_mean": float(np.mean(l_fg)),
        "lab_l_std": float(np.std(l_fg)),
        "lab_l_p10": float(l_p10),
        "lab_l_p50": float(l_p50),
        "lab_l_p90": float(l_p90),
        "lab_a_mean": float(np.mean(a_fg)),
        "lab_a_std": float(np.std(a_fg)),
        "lab_a_p10": float(a_p10),
        "lab_a_p50": float(a_p50),
        "lab_a_p90": float(a_p90),
        "lab_b_mean": float(np.mean(b_fg)),
        "lab_b_std": float(np.std(b_fg)),
        "lab_b_p10": float(b_p10),
        "lab_b_p50": float(b_p50),
        "lab_b_p90": float(b_p90),
        "ty_le_toi": ty_le_toi,
        "ty_le_nau_xam": ty_le_nau_xam,
        "ty_le_lech_mau": ty_le_lech_mau,
        "kt_ty_le_pct": float(kt["ty_le_pct"]),
        "kt_so_vung": float(kt["so_vung"]),
        "glcm_contrast": glcm_contrast,
        "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy,
        "glcm_correlation": glcm_correlation,
        "lap_mean": float(np.mean(lap)),
        "lap_std": float(np.std(lap)),
        "lap_p90": float(np.percentile(lap, 90)),
        "sobel_mean": float(np.mean(sobel)),
        "sobel_std": float(np.std(sobel)),
        "sobel_p90": float(np.percentile(sobel, 90)),
    }
    for i, val in enumerate(hist_lbp):
        dt[f"lbp_{i}"] = float(val)

    return dt


def du_doan_chat_luong(
    img: np.ndarray,
    mask: np.ndarray,
    model_bundle: dict[str, Any] | None = None,
    nguong_tin_cay: float = 0.55,
) -> dict[str, object]:
    if int(np.count_nonzero(mask)) < 25:
        return {
            "nhan": "UNCERTAIN",
            "nhan_goc": "UNCERTAIN",
            "do_tin_cay": 0.0,
            "xac_suat": {"Fresh": 0.0, "Rotten": 0.0},
            "ly_do": "Vùng trái quá nhỏ",
        }

    goi = (
        model_bundle
        if model_bundle is not None
        else joblib.load(DEFAULT_QUALITY_MODEL_PATH)
    )
    mo_hinh = goi["model"]
    cot_dt: list[str] = list(goi["feature_columns"])
    lop_mh: list[str] = list(goi["classes"])

    dt = trich_dac_trung_chat_luong(img, mask)
    vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)

    nhan_goc = str(mo_hinh.predict(vec)[0])
    mang_xs = mo_hinh.predict_proba(vec)[0]
    ds_lop = list(mo_hinh.classes_)
    xac_suat = {str(c): float(mang_xs[ds_lop.index(c)]) for c in lop_mh}
    do_tin_cay = float(max(xac_suat.values()))

    ly_do = None
    if do_tin_cay < nguong_tin_cay:
        ly_do = f"Độ tin cậy thấp ({do_tin_cay:.2f} < {nguong_tin_cay:.2f})"

    return {
        "nhan": "UNCERTAIN" if ly_do else nhan_goc,
        "nhan_goc": nhan_goc,
        "do_tin_cay": round(do_tin_cay, 4),
        "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
        "ly_do": ly_do,
    }
