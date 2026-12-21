"""Thực nghiệm lịch sử trước tinh gọn: chứa pipeline đo cả khuyết tật.
Không dùng để benchmark camera hiện tại; cần mã detector lịch sử tương ứng.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import DEFAULT_DEEP_QUALITY_PATH, du_doan_chat_luong_deep, nap_mo_hinh_chat_luong_deep
from backend.vision.deep_seg import phan_doan_deep
from backend.vision.defects import khu_choi_inpaint
try:
    from backend.vision.defects import phat_hien_khuyet_tat
except ImportError as exc:
    raise SystemExit(
        "Benchmark lịch sử cần mã phát hiện khuyết tật trước tinh gọn; "
        "không chạy trên pipeline camera hiện tại. Xem reports/FINAL_EXPERIMENTAL_RESULTS.md."
    ) from exc
from backend.vision.features import extract_features_from_image_and_mask
from backend.vision.geometry import phan_tich_hinh_hoc
from backend.vision.pipeline import _du_doan_do_chin_tu_mask, ma_hoa_png_base64, nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh
from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "reports/charts"
LABELS = ["unripe", "semi_ripe", "ripe"]


def _run_baseline_one(img: np.ndarray, goi_chin_raw: dict, goi_deep: dict) -> dict:
    t_all = perf_counter()
    anh = resize_anh(img, max_size=320)

    t0 = perf_counter()
    mask = phan_doan_deep(anh)
    t_yolo = (perf_counter() - t0) * 1000.0

    if not np.any(mask):
        return {"empty": True, "total_ms": (perf_counter() - t_all) * 1000.0}

    t1 = perf_counter()
    anh_inp = khu_choi_inpaint(anh, mask)
    t_inp = (perf_counter() - t1) * 1000.0

    t2 = perf_counter()
    dt = extract_features_from_image_and_mask(anh_inp, mask)
    t_feat = (perf_counter() - t2) * 1000.0

    mo_hinh = goi_chin_raw["model"]
    cot_dt = list(goi_chin_raw["feature_columns"])
    lop_mh = list(goi_chin_raw["classes"])
    vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)

    t3 = perf_counter()
    nhan_goc = str(mo_hinh.predict(vec)[0])
    mang_xs = mo_hinh.predict_proba(vec)[0]
    t_sv = (perf_counter() - t3) * 1000.0

    ds_lop = list(mo_hinh.classes_)
    xs_chin = {str(c): float(mang_xs[ds_lop.index(c)]) for c in lop_mh}
    ly_do = RipenessPredictor._assess_image_quality(anh, mask, dt)
    if ly_do is None and max(xs_chin.values()) < 0.38:
        ly_do = "low"
    nhan_chin = "UNCERTAIN" if ly_do else nhan_goc

    t4 = perf_counter()
    kq_cl = du_doan_chat_luong_deep(anh, mask, model_bundle=goi_deep)
    t_eff = (perf_counter() - t4) * 1000.0

    t5 = perf_counter()
    kq_hinh = phan_tich_hinh_hoc(mask)
    kq_kt = phat_hien_khuyet_tat(anh, mask)  # baseline chạy lại inpaint
    t_gd = (perf_counter() - t5) * 1000.0

    t6 = perf_counter()
    _ = ma_hoa_png_base64(anh)
    _ = ma_hoa_png_base64(mask)
    _ = ma_hoa_png_base64(cv2.bitwise_and(anh, anh, mask=mask))
    _ = ma_hoa_png_base64(kq_kt["overlay"])
    t_ser = (perf_counter() - t6) * 1000.0

    tot = (perf_counter() - t_all) * 1000.0
    rt_tot = t_yolo + t_inp + t_feat + t_sv + t_eff + t_gd - (t5 - t5)
    return {
        "empty": False,
        "mask_px": int(np.count_nonzero(mask)),
        "nhan_chin": nhan_chin,
        "xs_chin": xs_chin,
        "features": dt,
        "nhan_cl": kq_cl["nhan"],
        "p_rotten": kq_cl["p_rotten"],
        "dien_tich_px2": kq_hinh["dien_tich_px2"],
        "do_tron": kq_hinh["do_tron"],
        "ty_le_kt": kq_kt["ty_le_pct"],
        "times": {
            "yolo_seg": t_yolo,
            "inpaint": t_inp,
            "features": t_feat,
            "softvoting": t_sv,
            "efficientnet": t_eff,
            "geom_defects": t_gd,
            "serialize": t_ser,
            "total": tot,
            "rt_approx": t_yolo + t_inp + t_feat + t_sv + t_eff + t_gd,
        },
    }


def _run_optimized_one(img: np.ndarray, cac_mh: dict) -> dict:
    t_all = perf_counter()
    anh = resize_anh(img, max_size=320)

    t0 = perf_counter()
    mask = phan_doan_deep(anh)
    t_yolo = (perf_counter() - t0) * 1000.0

    if not np.any(mask):
        return {"empty": True, "total_ms": (perf_counter() - t_all) * 1000.0}

    t1 = perf_counter()
    anh_inp = khu_choi_inpaint(anh, mask)
    t_inp = (perf_counter() - t1) * 1000.0

    t2 = perf_counter()
    dt = extract_features_from_image_and_mask(anh_inp, mask)
    t_feat = (perf_counter() - t2) * 1000.0

    goi_chin = cac_mh["ripeness"]
    mo_hinh = goi_chin["model"]
    cot_dt = list(goi_chin["feature_columns"])
    lop_mh = list(goi_chin["classes"])
    vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)

    t3 = perf_counter()
    mang_xs = mo_hinh.predict_proba(vec)[0]
    ds_lop = list(mo_hinh.classes_)
    nhan_goc = str(ds_lop[int(np.argmax(mang_xs))])
    t_sv = (perf_counter() - t3) * 1000.0

    xs_chin = {str(c): float(mang_xs[ds_lop.index(c)]) for c in lop_mh}
    ly_do = RipenessPredictor._assess_image_quality(anh, mask, dt)
    if ly_do is None and max(xs_chin.values()) < 0.38:
        ly_do = "low"
    nhan_chin = "UNCERTAIN" if ly_do else nhan_goc

    t4 = perf_counter()
    kq_cl = du_doan_chat_luong_deep(anh, mask, model_bundle=cac_mh["deep_quality"])
    t_eff = (perf_counter() - t4) * 1000.0

    t5 = perf_counter()
    kq_hinh = phan_tich_hinh_hoc(mask)
    kq_kt = phat_hien_khuyet_tat(anh, mask, img_inpaint=anh_inp)  # tái sử dụng anh_inp
    t_gd = (perf_counter() - t5) * 1000.0

    t6 = perf_counter()
    _ = ma_hoa_png_base64(anh)
    _ = ma_hoa_png_base64(mask)
    _ = ma_hoa_png_base64(cv2.bitwise_and(anh, anh, mask=mask))
    _ = ma_hoa_png_base64(kq_kt["overlay"])
    t_ser = (perf_counter() - t6) * 1000.0

    tot = (perf_counter() - t_all) * 1000.0
    return {
        "empty": False,
        "mask_px": int(np.count_nonzero(mask)),
        "nhan_chin": nhan_chin,
        "xs_chin": xs_chin,
        "features": dt,
        "nhan_cl": kq_cl["nhan"],
        "p_rotten": kq_cl["p_rotten"],
        "dien_tich_px2": kq_hinh["dien_tich_px2"],
        "do_tron": kq_hinh["do_tron"],
        "ty_le_kt": kq_kt["ty_le_pct"],
        "times": {
            "yolo_seg": t_yolo,
            "inpaint": t_inp,
            "features": t_feat,
            "softvoting": t_sv,
            "efficientnet": t_eff,
            "geom_defects": t_gd,
            "serialize": t_ser,
            "total": tot,
            "rt_approx": t_yolo + t_inp + t_feat + t_sv + t_eff + t_gd,
        },
    }


def _agg(list_t: list[dict], key: str) -> dict:
    vals = [d["times"][key] for d in list_t if not d["empty"]]
    return {
        "mean": round(float(np.mean(vals)), 2),
        "median": round(float(np.median(vals)), 2),
        "p95": round(float(np.percentile(vals, 95)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    obj_df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    val_df = obj_df[obj_df["split"] == "val"].reset_index(drop=True)
    sample_df = pd.concat(
        [val_df[val_df["nhan"] == c].sample(n=40, random_state=42) for c in LABELS],
        ignore_index=True,
    )
    imgs = [cv2.imread(str(ROOT / p)) for p in sample_df["anh"]]

    goi_chin_raw = joblib.load(DEFAULT_MODEL_PATH)
    goi_deep = nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    cac_mh_opt = nap_cac_mo_hinh()

    # Warmup 5 lượt
    for i in range(5):
        _run_baseline_one(imgs[i], goi_chin_raw, goi_deep)
        _run_optimized_one(imgs[i], cac_mh_opt)

    base_res = [_run_baseline_one(im, goi_chin_raw, goi_deep) for im in imgs]
    opt_res = [_run_optimized_one(im, cac_mh_opt) for im in imgs]

    # Kiểm định tương đương
    n_non_empty = 0
    same_chin = 0
    same_cl = 0
    max_prob_diff = 0.0
    max_feat_diff = 0.0
    max_px_diff = 0
    max_kt_diff = 0.0
    for b, o in zip(base_res, opt_res):
        if b["empty"] or o["empty"]:
            assert b["empty"] == o["empty"]
            continue
        n_non_empty += 1
        if b["nhan_chin"] == o["nhan_chin"]:
            same_chin += 1
        if b["nhan_cl"] == o["nhan_cl"]:
            same_cl += 1
        for k in b["xs_chin"]:
            max_prob_diff = max(max_prob_diff, abs(b["xs_chin"][k] - o["xs_chin"][k]))
        for k in b["features"]:
            max_feat_diff = max(max_feat_diff, abs(b["features"][k] - o["features"][k]))
        max_px_diff = max(max_px_diff, abs(b["mask_px"] - o["mask_px"]))
        max_kt_diff = max(max_kt_diff, abs(b["ty_le_kt"] - o["ty_le_kt"]))

    stages = ["yolo_seg", "inpaint", "features", "softvoting", "efficientnet", "geom_defects", "serialize", "total", "rt_approx"]
    base_stats = {s: _agg(base_res, s) for s in stages}
    opt_stats = {s: _agg(opt_res, s) for s in stages}

    rt_med_opt = opt_stats["rt_approx"]["median"]
    rt_med_base = base_stats["rt_approx"]["median"]

    summary = {
        "n_samples": len(imgs),
        "n_non_empty": n_non_empty,
        "equivalence": {
            "ripeness_label_match": f"{same_chin}/{n_non_empty}",
            "quality_label_match": f"{same_cl}/{n_non_empty}",
            "max_ripeness_prob_diff": float(max_prob_diff),
            "max_feature_diff": float(max_feat_diff),
            "max_mask_px_diff": int(max_px_diff),
            "max_defect_pct_diff": float(max_kt_diff),
        },
        "baseline_ms": base_stats,
        "optimized_ms": opt_stats,
        "speedup_total_median": round(base_stats["total"]["median"] / opt_stats["total"]["median"], 2),
        "speedup_softvoting_median": round(base_stats["softvoting"]["median"] / opt_stats["softvoting"]["median"], 2),
        "fps_camera_before": round(1000.0 / rt_med_base, 2),
        "fps_camera_after": round(1000.0 / rt_med_opt, 2),
        "environment": {
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
    }
    (OUT_DIR / "inference_optimization_benchmark.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Vẽ biểu đồ so sánh trước/sau tối ưu
    keys = ["yolo_seg", "inpaint", "features", "softvoting", "efficientnet", "geom_defects", "serialize", "total"]
    labels_vn = ["YOLO11n-seg", "INPAINT_TELEA", "69 đặc trưng", "SoftVotingTop3", "EfficientNet-B0", "Hình học+Khuyết tật", "Mã hóa PNG/JSON", "Tổng Pipeline"]
    b_vals = [base_stats[k]["median"] for k in keys]
    o_vals = [opt_stats[k]["median"] for k in keys]

    y = np.arange(len(keys))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    ax.barh(y - h / 2, b_vals, h, label=f"Trước tối ưu (Tổng={base_stats['total']['median']:.1f} ms)", color="#94a3b8")
    ax.barh(y + h / 2, o_vals, h, label=f"Sau tối ưu (Tổng={opt_stats['total']['median']:.1f} ms)", color="#16a34a")
    for i, (bv, ov) in enumerate(zip(b_vals, o_vals)):
        ax.text(max(bv, ov) + 4, i, f"{bv:.1f} → {ov:.1f} ms", va="center", fontsize=8.5)
    ax.set_yticks(y, labels=labels_vn)
    ax.invert_yaxis()
    ax.set_xlabel("Thời gian xử lý trung vị (ms)")
    ax.set_title("So sánh độ trễ từng công đoạn Trước vs Sau tối ưu (n=120 ảnh Validation)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "inference_optimization_comparison.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
