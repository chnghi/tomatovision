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
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
import ultralytics
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import du_doan_chat_luong_deep
from backend.vision.deep_seg import phan_doan_deep
from backend.vision.defects import khu_choi_inpaint
try:
    from backend.vision.defects import phat_hien_khuyet_tat
except ImportError as exc:
    raise SystemExit(
        "Benchmark lịch sử cần mã phát hiện khuyết tật trước tinh gọn; "
        "không chạy trên pipeline camera hiện tại. Xem reports/FINAL_EXPERIMENTAL_RESULTS.md."
    ) from exc
from backend.vision.features import (
    COLOR_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    SHAPE_FEATURE_COLUMNS,
    extract_features_from_image_and_mask,
)
from backend.vision.geometry import phan_tich_hinh_hoc
from backend.vision.pipeline import ma_hoa_png_base64, nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh

LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "reports/charts"
RANDOM_STATE = 42


def _tao_soft_voting() -> VotingClassifier:
    et = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=None,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    hgb = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=250,
                    class_weight=None,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    svm = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(
                        C=5.0,
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                    cv=3,
                    ensemble=False,
                ),
            ),
        ]
    )
    return VotingClassifier(
        estimators=[("ExtraTrees", et), ("HistGradientBoosting", hgb), ("SVM", svm)],
        voting="soft",
    )


def _ablation_features() -> list[dict]:
    ds = pd.read_csv(OUT_DIR / "ripeness_features.csv")
    tr = ds[ds["split"] == "train"].reset_index(drop=True)
    va = ds[ds["split"] == "val"].reset_index(drop=True)
    y_tr = tr["ripeness_label"].to_numpy()
    y_va = va["ripeness_label"].to_numpy()

    texture_cols = ["grad_mag_mean", "grad_mag_std"]
    pure_color_cols = [c for c in COLOR_FEATURE_COLUMNS if c not in texture_cols]
    groups = [
        ("Chỉ màu sắc (62 đặc trưng)", pure_color_cols),
        ("Chỉ hình dạng (5 đặc trưng)", SHAPE_FEATURE_COLUMNS),
        ("Màu sắc + Kết cấu (64 đặc trưng)", COLOR_FEATURE_COLUMNS),
        ("Màu sắc + Hình dạng (67 đặc trưng)", pure_color_cols + SHAPE_FEATURE_COLUMNS),
        ("Toàn bộ 69 đặc trưng", FEATURE_COLUMNS),
    ]

    results = []
    for ten, cols in groups:
        clf = _tao_soft_voting()
        t0 = perf_counter()
        clf.fit(tr[cols].to_numpy(dtype=np.float64), y_tr)
        fit_s = perf_counter() - t0
        pred = clf.predict(va[cols].to_numpy(dtype=np.float64))
        results.append(
            {
                "config": ten,
                "num_features": len(cols),
                "val_accuracy": round(float(accuracy_score(y_va, pred)), 4),
                "val_balanced_accuracy": round(float(balanced_accuracy_score(y_va, pred)), 4),
                "val_macro_f1": round(
                    float(f1_score(y_va, pred, labels=LABELS, average="macro", zero_division=0)),
                    4,
                ),
                "fit_sec": round(fit_s, 2),
            }
        )
    return results


def _ablation_inpaint(cac_mh: dict) -> dict:
    obj_df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    val_df = obj_df[obj_df["split"] == "val"].reset_index(drop=True)
    goi_chin = cac_mh["ripeness"]
    pipe = goi_chin["model"]
    cols = list(goi_chin["feature_columns"])

    rows = []
    for _, r in val_df.iterrows():
        anh = resize_anh(cv2.imread(str(ROOT / r["anh"])), max_size=320)
        mask = phan_doan_deep(anh)
        if not np.any(mask):
            continue

        hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
        co_choi = bool(np.any((mask > 0) & (hsv[:, :, 1] <= 115) & (hsv[:, :, 2] >= 175)))

        dt_raw = extract_features_from_image_and_mask(anh, mask)
        vec_raw = np.array([[dt_raw[c] for c in cols]], dtype=np.float64)
        p_raw = str(pipe.predict(vec_raw)[0])

        anh_inp = khu_choi_inpaint(anh, mask)
        dt_inp = extract_features_from_image_and_mask(anh_inp, mask)
        vec_inp = np.array([[dt_inp[c] for c in cols]], dtype=np.float64)
        p_inp = str(pipe.predict(vec_inp)[0])

        rows.append(
            {
                "y_true": str(r["nhan"]).upper(),
                "pred_no_inpaint": p_raw,
                "pred_inpaint": p_inp,
                "has_glare": int(co_choi),
            }
        )

    df = pd.DataFrame(rows)

    def _stats(sub: pd.DataFrame, col: str) -> dict:
        if len(sub) == 0:
            return {"n": 0, "accuracy": 0.0, "macro_f1": 0.0}
        return {
            "n": int(len(sub)),
            "accuracy": round(float(accuracy_score(sub["y_true"], sub[col])), 4),
            "macro_f1": round(
                float(f1_score(sub["y_true"], sub[col], labels=LABELS, average="macro", zero_division=0)),
                4,
            ),
        }

    glare_df = df[df["has_glare"] == 1]
    clean_df = df[df["has_glare"] == 0]
    return {
        "n_val_segmented": int(len(df)),
        "n_glare": int(len(glare_df)),
        "n_no_glare": int(len(clean_df)),
        "no_inpaint_all": _stats(df, "pred_no_inpaint"),
        "inpaint_all": _stats(df, "pred_inpaint"),
        "no_inpaint_glare": _stats(glare_df, "pred_no_inpaint"),
        "inpaint_glare": _stats(glare_df, "pred_inpaint"),
        "no_inpaint_clean": _stats(clean_df, "pred_no_inpaint"),
        "inpaint_clean": _stats(clean_df, "pred_inpaint"),
        "changed_count": int((df["pred_no_inpaint"] != df["pred_inpaint"]).sum()),
    }


def _do_do_tre(cac_mh: dict) -> dict:
    sample_paths = sorted((ROOT / "outputs/demo_samples").glob("*.png"))
    if not sample_paths:
        sample_paths = sorted((ROOT / "data/processed/laboro/test/images").glob("*.png"))[:6]

    encoded_samples = [p.read_bytes() for p in sample_paths[:6]]
    goi_chin = cac_mh["ripeness"]
    goi_deep = cac_mh["deep_quality"]
    mo_hinh_chin = goi_chin["model"]
    cot_dt = list(goi_chin["feature_columns"])

    # Warm-up 5 lượt
    for i in range(5):
        b = encoded_samples[i % len(encoded_samples)]
        a0 = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
        a1 = resize_anh(a0, max_size=320)
        m1 = phan_doan_deep(a1)
        if np.any(m1):
            a_inp = khu_choi_inpaint(a1, m1)
            dt = extract_features_from_image_and_mask(a_inp, m1)
            vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)
            mo_hinh_chin.predict(vec)
            mo_hinh_chin.predict_proba(vec)
            du_doan_chat_luong_deep(a1, m1, model_bundle=goi_deep)
            phan_tich_hinh_hoc(m1)
            phat_hien_khuyet_tat(a1, m1)

    stages = [
        "decode",
        "preprocess",
        "yolo_seg",
        "inpaint",
        "features",
        "softvoting",
        "efficientnet",
        "geometry",
        "defects",
        "serialize",
        "total_e2e",
    ]
    timings = {s: [] for s in stages}

    n_runs = 30
    for i in range(n_runs):
        raw_bytes = encoded_samples[i % len(encoded_samples)]
        t_start = perf_counter()

        t0 = perf_counter()
        img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        t1 = perf_counter()

        anh = resize_anh(img, max_size=320)
        t2 = perf_counter()

        mask = phan_doan_deep(anh)
        t3 = perf_counter()

        anh_sach = khu_choi_inpaint(anh, mask)
        t4 = perf_counter()

        dt = extract_features_from_image_and_mask(anh_sach, mask)
        t5 = perf_counter()

        vec = np.array([[dt[c] for c in cot_dt]], dtype=np.float64)
        _ = mo_hinh_chin.predict(vec)
        _ = mo_hinh_chin.predict_proba(vec)
        t6 = perf_counter()

        kq_cl = du_doan_chat_luong_deep(anh, mask, model_bundle=goi_deep)
        t7 = perf_counter()

        kq_hinh = phan_tich_hinh_hoc(mask)
        t8 = perf_counter()

        kq_kt = phat_hien_khuyet_tat(anh, mask)
        t9 = perf_counter()

        tach_nen = cv2.bitwise_and(anh, anh, mask=mask)
        payload = {
            "chat_luong": kq_cl,
            "hinh_hoc": kq_hinh,
            "khuyet_tat": {"so_vung": kq_kt["so_vung"], "ty_le_pct": kq_kt["ty_le_pct"]},
            "anh": {
                "goc": ma_hoa_png_base64(anh),
                "mask": ma_hoa_png_base64(mask),
                "tach_nen": ma_hoa_png_base64(tach_nen),
                "overlay": ma_hoa_png_base64(kq_kt["overlay"]),
            },
        }
        _ = json.dumps(payload)
        t10 = perf_counter()

        timings["decode"].append((t1 - t0) * 1000.0)
        timings["preprocess"].append((t2 - t1) * 1000.0)
        timings["yolo_seg"].append((t3 - t2) * 1000.0)
        timings["inpaint"].append((t4 - t3) * 1000.0)
        timings["features"].append((t5 - t4) * 1000.0)
        timings["softvoting"].append((t6 - t5) * 1000.0)
        timings["efficientnet"].append((t7 - t6) * 1000.0)
        timings["geometry"].append((t8 - t7) * 1000.0)
        timings["defects"].append((t9 - t8) * 1000.0)
        timings["serialize"].append((t10 - t9) * 1000.0)
        timings["total_e2e"].append((t10 - t_start) * 1000.0)

    summary = {
        "n_runs": n_runs,
        "input_max_size": 320,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "stages_ms": {
            s: {
                "mean": round(float(np.mean(timings[s])), 2),
                "median": round(float(np.median(timings[s])), 2),
                "p95": round(float(np.percentile(timings[s], 95)), 2),
            }
            for s in stages
        },
        "dl_only_median_ms": round(
            float(np.median(np.array(timings["yolo_seg"]) + np.array(timings["efficientnet"]))),
            2,
        ),
        "dl_only_p95_ms": round(
            float(np.percentile(np.array(timings["yolo_seg"]) + np.array(timings["efficientnet"]), 95)),
            2,
        ),
    }
    return summary


def _ve_ablation_chart(feat_res: list[dict]) -> None:
    names = [r["config"] for r in feat_res]
    f1s = [r["val_macro_f1"] for r in feat_res]
    bals = [r["val_balanced_accuracy"] for r in feat_res]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    b1 = ax.bar(x - w / 2, f1s, w, label="Val Macro-F1", color="#2563eb")
    b2 = ax.bar(x + w / 2, bals, w, label="Val Balanced Acc", color="#16a34a")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x, labels=names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Điểm số (0–1)")
    ax.set_title("Ablation Study: Đóng góp từng nhóm đặc trưng (Validation n=1.224)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "ablation_features.png", dpi=150)
    plt.close(fig)


def _ve_latency_chart(lat: dict) -> None:
    labels_vn = {
        "decode": "Decode ảnh",
        "preprocess": "Tiền xử lý (320px)",
        "yolo_seg": "YOLO11n-seg",
        "inpaint": "Khử chói TELEA",
        "features": "Trích 69 đặc trưng",
        "softvoting": "SoftVotingTop3",
        "efficientnet": "EfficientNet-B0",
        "geometry": "Hình học 2D",
        "defects": "Phát hiện khuyết tật",
        "serialize": "Mã hóa PNG/JSON",
    }
    keys = list(labels_vn.keys())
    meds = [lat["stages_ms"][k]["median"] for k in keys]
    p95s = [lat["stages_ms"][k]["p95"] for k in keys]

    y = np.arange(len(keys))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    ax.barh(y + h / 2, meds, h, label="Median (ms)", color="#2563eb")
    ax.barh(y - h / 2, p95s, h, label="P95 (ms)", color="#f59e0b")
    for i, (m, p) in enumerate(zip(meds, p95s)):
        ax.text(max(m, p) + 0.8, i, f"{m:.1f} / {p:.1f} ms", va="center", fontsize=8)
    ax.set_yticks(y, labels=[labels_vn[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel("Thời gian xử lý (ms)")
    ax.set_title("Độ trễ từng thành phần trong pipeline trước tinh gọn (n=30, max_size=320)")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "pipeline_latency_breakdown.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    cac_mh = nap_cac_mo_hinh()
    feat_res = _ablation_features()
    inpaint_res = _ablation_inpaint(cac_mh)
    ablation = {"features": feat_res, "inpaint": inpaint_res}
    (OUT_DIR / "ablation_study_results.json").write_text(
        json.dumps(ablation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _ve_ablation_chart(feat_res)

    lat = _do_do_tre(cac_mh)
    (OUT_DIR / "pipeline_latency_v2.json").write_text(
        json.dumps(lat, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _ve_latency_chart(lat)
    print("DONE EXP 3 & 4")


if __name__ == "__main__":
    main()
