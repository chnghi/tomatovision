from __future__ import annotations

import cv2
import numpy as np

from backend.vision.segmentation import (
    lam_sach_mask,
    lay_contour,
    lay_vung_lon_nhat,
    phan_doan_hsv,
    phan_doan_watershed,
)

COLOR_FEATURE_COLUMNS: list[str] = [
    "rgb_r_mean",
    "rgb_r_std",
    "rgb_g_mean",
    "rgb_g_std",
    "rgb_b_mean",
    "rgb_b_std",
    "hsv_h_sin_mean",
    "hsv_h_cos_mean",
    "hsv_h_circular_mean_deg",
    "hsv_h_circular_std",
    "hsv_s_mean",
    "hsv_s_std",
    "hsv_v_mean",
    "hsv_v_std",
    "lab_l_mean",
    "lab_l_std",
    "lab_a_mean",
    "lab_a_std",
    "lab_b_mean",
    "lab_b_std",
    "red_ratio",
    "green_ratio",
    "yellow_orange_ratio",
    "pure_red_ratio",
    "orange_ratio",
    "yellow_ratio",
    "red_to_green_ratio",
    "lab_a_p10",
    "lab_a_p25",
    "lab_a_p50",
    "lab_a_p75",
    "lab_a_p90",
    "lab_a_iqr",
    "lab_b_p10",
    "lab_b_p50",
    "lab_b_p90",
    "rg_diff_mean",
    "rg_diff_std",
    "rg_diff_p10",
    "rg_diff_p50",
    "rg_diff_p90",
    "norm_rg_mean",
    "norm_rg_std",
    "center_lab_a_mean",
    "rim_lab_a_mean",
    "center_minus_rim_lab_a",
    "grad_mag_mean",
    "grad_mag_std",
    *[f"hist_h_{i}" for i in range(8)],
    *[f"hist_a_{i}" for i in range(8)],
]

SHAPE_FEATURE_COLUMNS: list[str] = [
    "area_px",
    "area_ratio",
    "circularity",
    "aspect_ratio",
    "solidity",
]

QUADRANT_FEATURE_COLUMNS: list[str] = [
    "quad_lab_a_min",
    "quad_lab_a_max",
    "quad_lab_a_range",
    "quad_lab_a_std",
    "quad_rg_range",
    "quad_green_max",
    "quad_red_max",
    "quad_yellow_max",
    "bicolor_index",
    "quad_transition_ratio",
]

FEATURE_COLUMNS: list[str] = COLOR_FEATURE_COLUMNS + SHAPE_FEATURE_COLUMNS + QUADRANT_FEATURE_COLUMNS
FEATURE_COLUMNS_V3: list[str] = (
    [c for c in COLOR_FEATURE_COLUMNS if c not in ("red_ratio", "yellow_orange_ratio", "hsv_h_circular_mean_deg")]
    + SHAPE_FEATURE_COLUMNS
    + QUADRANT_FEATURE_COLUMNS
)


def phan_doan_hybrid_or(img: np.ndarray) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Input image must be a 3-channel uint8 BGR array")

    m04 = lam_sach_mask(phan_doan_hsv(img))
    ws = phan_doan_watershed(img, 6, 2, "bgr")
    return cv2.bitwise_or(m04, ws)


def phan_doan_hybrid_or_grabcut(
    img: np.ndarray, max_dim: int = 140, iters: int = 2
) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Input image must be a 3-channel uint8 BGR array")

    cao, rong = img.shape[:2]
    ty_le = min(1.0, max_dim / max(cao, rong))
    if ty_le < 1.0:
        rong_nho, cao_nho = max(16, int(rong * ty_le)), max(16, int(cao * ty_le))
        anh_nho = cv2.resize(img, (rong_nho, cao_nho), interpolation=cv2.INTER_AREA)
    else:
        anh_nho = img

    m04 = lam_sach_mask(phan_doan_hsv(anh_nho))
    ws = phan_doan_watershed(anh_nho, 6, 2, "bgr")
    hop = cv2.bitwise_or(m04, ws)
    giao = cv2.bitwise_and(m04, ws)

    cn, rn = anh_nho.shape[:2]
    gc_mask = np.full((cn, rn), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[hop > 0] = cv2.GC_PR_FGD

    vien = np.zeros((cn, rn), dtype=bool)
    vien[:2, :] = vien[-2:, :] = vien[:, :2] = vien[:, -2:] = True
    gc_mask[vien & (hop == 0)] = cv2.GC_BGD

    if np.count_nonzero(giao) >= 12:
        gc_mask[giao > 0] = cv2.GC_FGD
    else:
        cy, cx = cn // 2, rn // 2
        bk = max(2, min(cn, rn) // 10)
        gc_mask[cy - bk : cy + bk, cx - bk : cx + bk] = cv2.GC_FGD

    co_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    co_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if co_fg and co_bg:
        # Cố định RNG để GrabCut cho kết quả ổn định qua nhiều lần chạy
        cv2.setRNGSeed(42)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(
            anh_nho, gc_mask, None, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK
        )
        kq = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        if np.any(kq):
            kq = lay_vung_lon_nhat(lam_sach_mask(kq, n=3))
        if not np.any(kq):
            kq = hop
    else:
        kq = hop

    if ty_le < 1.0:
        kq = cv2.resize(kq, (rong, cao), interpolation=cv2.INTER_NEAREST)
    return kq

def validate_image_and_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Input image must be a 3-channel uint8 BGR array")
    if mask is None or mask.size == 0:
        raise ValueError("Input mask is empty")
    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D grayscale array")
    if mask.shape != img.shape[:2]:
        raise ValueError(
            f"Image shape {img.shape[:2]} does not match mask shape {mask.shape}"
        )

    fg = mask > 0
    if not np.any(fg):
        raise ValueError("Mask contains zero foreground pixels")
    return fg

def extract_color_features(img: np.ndarray, fg: np.ndarray) -> dict[str, float]:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    xam = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    rgb_fg = rgb[fg].astype(np.float32)
    hsv_fg = hsv[fg].astype(np.float32)
    lab_fg = lab[fg].astype(np.float32)

    r_fg, g_fg, b_fg = rgb_fg[:, 0], rgb_fg[:, 1], rgb_fg[:, 2]
    dac_trung: dict[str, float] = {
        "rgb_r_mean": float(np.mean(r_fg)),
        "rgb_r_std": float(np.std(r_fg)),
        "rgb_g_mean": float(np.mean(g_fg)),
        "rgb_g_std": float(np.std(g_fg)),
        "rgb_b_mean": float(np.mean(b_fg)),
        "rgb_b_std": float(np.std(b_fg)),
    }

    h_fg, s_fg, v_fg = hsv_fg[:, 0], hsv_fg[:, 1], hsv_fg[:, 2]
    # Hue OpenCV thuộc [0, 179], đổi sang góc tròn [0, 2*pi) để tránh đứt gãy vùng đỏ
    theta = 2.0 * np.pi * (h_fg / 180.0)
    sin_tb = float(np.mean(np.sin(theta)))
    cos_tb = float(np.mean(np.cos(theta)))
    do_dai_tb = float(np.hypot(sin_tb, cos_tb))
    goc_tb_do = float(np.degrees(np.arctan2(sin_tb, cos_tb)) % 360.0)
    do_lech_tron = float(np.sqrt(-2.0 * np.log(max(min(do_dai_tb, 1.0), 1e-8))))

    dac_trung.update(
        {
            "hsv_h_sin_mean": sin_tb,
            "hsv_h_cos_mean": cos_tb,
            "hsv_h_circular_mean_deg": goc_tb_do,
            "hsv_h_circular_std": do_lech_tron,
            "hsv_s_mean": float(np.mean(s_fg)),
            "hsv_s_std": float(np.std(s_fg)),
            "hsv_v_mean": float(np.mean(v_fg)),
            "hsv_v_std": float(np.std(v_fg)),
        }
    )

    l_fg, a_fg, lab_b_fg = lab_fg[:, 0], lab_fg[:, 1], lab_fg[:, 2]
    dac_trung.update(
        {
            "lab_l_mean": float(np.mean(l_fg)),
            "lab_l_std": float(np.std(l_fg)),
            "lab_a_mean": float(np.mean(a_fg)),
            "lab_a_std": float(np.std(a_fg)),
            "lab_b_mean": float(np.mean(lab_b_fg)),
            "lab_b_std": float(np.std(lab_b_fg)),
        }
    )

    co_mau = (s_fg >= 40.0) & (v_fg >= 40.0)
    so_px = float(len(h_fg))
    pure_red = float(np.sum(co_mau & ((h_fg <= 8.0) | (h_fg >= 172.0))) / so_px)
    orange = float(np.sum(co_mau & (h_fg >= 9.0) & (h_fg <= 24.0)) / so_px)
    yellow = float(np.sum(co_mau & (h_fg >= 25.0) & (h_fg <= 34.0)) / so_px)
    ty_le_xanh = float(np.sum(co_mau & (h_fg >= 35.0) & (h_fg <= 85.0)) / so_px)
    ty_le_do = float(np.sum(co_mau & ((h_fg <= 10.0) | (h_fg >= 170.0))) / so_px)

    dac_trung["red_ratio"] = ty_le_do
    dac_trung["green_ratio"] = ty_le_xanh
    dac_trung["yellow_orange_ratio"] = float(
        np.sum(co_mau & (h_fg >= 11.0) & (h_fg <= 34.0)) / so_px
    )
    dac_trung["pure_red_ratio"] = pure_red
    dac_trung["orange_ratio"] = orange
    dac_trung["yellow_ratio"] = yellow
    dac_trung["red_to_green_ratio"] = float((pure_red + orange + 1e-4) / (ty_le_xanh + 1e-4))

    a_p10, a_p25, a_p50, a_p75, a_p90 = np.percentile(a_fg, [10, 25, 50, 75, 90])
    b_p10, b_p50, b_p90 = np.percentile(lab_b_fg, [10, 50, 90])
    hieu_rg = r_fg - g_fg
    rg_p10, rg_p50, rg_p90 = np.percentile(hieu_rg, [10, 50, 90])
    rg_chuan = hieu_rg / (r_fg + g_fg + 1e-5)

    dac_trung.update(
        {
            "lab_a_p10": float(a_p10),
            "lab_a_p25": float(a_p25),
            "lab_a_p50": float(a_p50),
            "lab_a_p75": float(a_p75),
            "lab_a_p90": float(a_p90),
            "lab_a_iqr": float(a_p75 - a_p25),
            "lab_b_p10": float(b_p10),
            "lab_b_p50": float(b_p50),
            "lab_b_p90": float(b_p90),
            "rg_diff_mean": float(np.mean(hieu_rg)),
            "rg_diff_std": float(np.std(hieu_rg)),
            "rg_diff_p10": float(rg_p10),
            "rg_diff_p50": float(rg_p50),
            "rg_diff_p90": float(rg_p90),
            "norm_rg_mean": float(np.mean(rg_chuan)),
            "norm_rg_std": float(np.std(rg_chuan)),
        }
    )

    fg_u8 = fg.astype(np.uint8) * 255
    k_tam = max(3, min(fg.shape) // 8)
    if k_tam % 2 == 0:
        k_tam += 1
    kernel =cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tam, k_tam))
    vung_tam = cv2.erode(fg_u8, kernel, iterations=1) > 0
    vung_vien = fg & (~vung_tam)

    kenh_a = lab[:, :, 1].astype(np.float32)
    tam_a = float(np.mean(kenh_a[vung_tam])) if np.any(vung_tam) else float(np.mean(a_fg))
    vien_a = float(np.mean(kenh_a[vung_vien])) if np.any(vung_vien) else float(np.mean(a_fg))
    dac_trung["center_lab_a_mean"] = tam_a
    dac_trung["rim_lab_a_mean"] = vien_a
    dac_trung["center_minus_rim_lab_a"] = tam_a - vien_a

    gx =cv2.Sobel(xam, cv2.CV_32F, 1, 0, ksize=3)
    gy =cv2.Sobel(xam, cv2.CV_32F, 0, 1, ksize=3)
    bien_do_grad = cv2.magnitude(gx, gy)[fg]
    dac_trung["grad_mag_mean"] = float(np.mean(bien_do_grad))
    dac_trung["grad_mag_std"] = float(np.std(bien_do_grad))

    hist_h, _ = np.histogram(h_fg, bins=8, range=(0.0, 180.0))
    hist_h = hist_h.astype(np.float64) / so_px
    for i, val in enumerate(hist_h):
        dac_trung[f"hist_h_{i}"] = float(val)

    hist_a, _ = np.histogram(a_fg, bins=8, range=(0.0, 256.0))
    hist_a = hist_a.astype(np.float64) / so_px
    for i, val in enumerate(hist_a):
        dac_trung[f"hist_a_{i}"] = float(val)

    # Spatial quadrant color distribution to capture uneven ripening (SEMI_RIPE).
    ys, xs = np.where(fg)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    ym, xm = (y1 + y2) // 2, (x1 + x2) // 2
    q_slices = (
        (slice(y1, ym + 1), slice(x1, xm + 1)),
        (slice(y1, ym + 1), slice(xm + 1, x2 + 1)),
        (slice(ym + 1, y2 + 1), slice(x1, xm + 1)),
        (slice(ym + 1, y2 + 1), slice(xm + 1, x2 + 1)),
    )
    q_a_means, q_rg_means, q_greens, q_reds, q_yellows = [], [], [], [], []
    rgb_f = rgb.astype(np.float32)
    h_ch = hsv[:, :, 0].astype(np.float32)
    s_ch = hsv[:, :, 1].astype(np.float32)
    v_ch = hsv[:, :, 2].astype(np.float32)
    for sy, sx in q_slices:
        qfg = fg[sy, sx]
        if int(np.count_nonzero(qfg)) < 5:
            continue
        q_a_means.append(float(np.mean(kenh_a[sy, sx][qfg])))
        qr = rgb_f[sy, sx, 0][qfg]
        qg = rgb_f[sy, sx, 1][qfg]
        q_rg_means.append(float(np.mean(qr - qg)))
        qh = h_ch[sy, sx][qfg]
        qs = s_ch[sy, sx][qfg]
        qv = v_ch[sy, sx][qfg]
        qvalid = (qs >= 40.0) & (qv >= 40.0)
        qn = float(len(qh))
        q_greens.append(float(np.sum(qvalid & (qh >= 35.0) & (qh <= 85.0)) / qn))
        q_reds.append(float(np.sum(qvalid & ((qh <= 8.0) | (qh >= 172.0))) / qn))
        q_yellows.append(float(np.sum(qvalid & (qh >= 9.0) & (qh <= 34.0)) / qn))

    if not q_a_means:
        q_a_means = [float(np.mean(a_fg))]
        q_rg_means = [float(np.mean(hieu_rg))]
        q_greens = [ty_le_xanh]
        q_reds = [pure_red]
        q_yellows = [orange + yellow]

    red_like = pure_red + orange
    dac_trung.update(
        {
            "quad_lab_a_min": float(min(q_a_means)),
            "quad_lab_a_max": float(max(q_a_means)),
            "quad_lab_a_range": float(max(q_a_means) - min(q_a_means)),
            "quad_lab_a_std": float(np.std(q_a_means)),
            "quad_rg_range": float(max(q_rg_means) - min(q_rg_means)),
            "quad_green_max": float(max(q_greens)),
            "quad_red_max": float(max(q_reds)),
            "quad_yellow_max": float(max(q_yellows)),
            "bicolor_index": float(min(red_like, ty_le_xanh)),
            "quad_transition_ratio": float(np.mean(q_yellows)),
        }
    )

    return dac_trung

def extract_shape_features(mask: np.ndarray) -> dict[str, float]:
    nhi_phan = np.where(mask > 0, 255, 0).astype(np.uint8)
    dien_tich_px = float(np.count_nonzero(nhi_phan))
    tong_px = float(nhi_phan.shape[0] * nhi_phan.shape[1])
    ty_le_dt = dien_tich_px / tong_px if tong_px > 0 else 0.0

    bien = lay_contour(nhi_phan)
    if bien is None:
        return {
            "area_px": dien_tich_px,
            "area_ratio": ty_le_dt,
            "circularity": 0.0,
            "aspect_ratio": 0.0,
            "solidity": 0.0,
        }

    dt_bien = float(cv2.contourArea(bien))
    chu_vi = float(cv2.arcLength(bien, True))
    do_tron = float(4.0 * np.pi * dt_bien / (chu_vi**2)) if chu_vi > 0.0 else 0.0

    _, _, rong, cao = cv2.boundingRect(bien)
    ty_le_khung = float(rong / cao) if cao > 0 else 0.0

    bao_loi = cv2.convexHull(bien)
    dt_loi = float(cv2.contourArea(bao_loi))
    do_dac = float(dt_bien / dt_loi) if dt_loi > 0.0 else 0.0

    return {
        "area_px": dien_tich_px,
        "area_ratio": ty_le_dt,
        "circularity": do_tron,
        "aspect_ratio": ty_le_khung,
        "solidity": do_dac,
    }

def extract_features_from_image_and_mask(
    img: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    fg = validate_image_and_mask(img, mask)
    dac_trung = extract_color_features(img, fg)
    dac_trung.update(extract_shape_features(mask))

    for ten, gia_tri in dac_trung.items():
        if not np.isfinite(gia_tri):
            raise ValueError(f"Non-finite feature value for {ten}: {gia_tri}")

    return dac_trung

def extract_features_with_hybrid_or(
    img: np.ndarray,
    use_grabcut: bool = True,
) -> tuple[dict[str, float], np.ndarray]:
    mask = (
        phan_doan_hybrid_or_grabcut(img)
        if use_grabcut
        else phan_doan_hybrid_or(img)
    )
    dac_trung = extract_features_from_image_and_mask(img, mask)
    return dac_trung, mask
