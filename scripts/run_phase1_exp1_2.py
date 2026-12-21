from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_seg import phan_doan_deep
from backend.vision.metrics import (
    sai_so_dien_tich,
    tinh_boundary_f1,
    tinh_dice,
    tinh_iou,
)
from backend.vision.pipeline import _du_doan_do_chin_tu_mask, nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh

LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "reports/charts"


def _cluster_bootstrap_ci(
    df: pd.DataFrame,
    group_col: str,
    fn,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    grouped = {g: sub for g, sub in df.groupby(group_col)}
    vals = []
    for _ in range(n_boot):
        chon = rng.choice(groups, size=len(groups), replace=True)
        mau = pd.concat([grouped[g] for g in chon], ignore_index=True)
        vals.append(float(fn(mau)))
    return (
        round(float(np.percentile(vals, 2.5)), 4),
        round(float(np.percentile(vals, 97.5)), 4),
    )


def _ve_luoi_anh(
    items: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    out_path: Path,
    title: str,
) -> None:
    if not items:
        return
    fig, axes = plt.subplots(len(items), 3, figsize=(10.5, 3.0 * len(items)), dpi=150)
    if len(items) == 1:
        axes = np.expand_dims(axes, axis=0)
    cols = ["Ảnh đầu vào (320px)", "Ground-Truth Mask", "Mask YOLO11n-seg"]
    for r, (img, gt, pred, cap) in enumerate(items):
        axes[r, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[r, 0].set_ylabel(cap, fontsize=9, fontweight="bold")
        axes[r, 1].imshow(gt, cmap="gray")
        axes[r, 2].imshow(pred, cmap="gray")
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=10, fontweight="bold")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _ve_cm(cm: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(LABELS)), labels=LABELS, rotation=15, ha="right")
    ax.set_yticks(range(len(LABELS)), labels=LABELS)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(title, fontsize=11, pad=10)
    ng = cm.max() / 2.0 if cm.size else 0.0
    row_sum = cm.sum(axis=1, keepdims=True)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            pct = (cm[i, j] / row_sum[i, 0] * 100.0) if row_sum[i, 0] > 0 else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > ng else "black",
                fontsize=9,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    obj_df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    test_df = obj_df[obj_df["split"] == "test"].reset_index(drop=True)
    old_feat_df = pd.read_csv(ROOT / "outputs/ripeness_features.csv")
    old_test_df = old_feat_df[old_feat_df["split"] == "test"].reset_index(drop=True)

    cac_mh = nap_cac_mo_hinh()
    goi_chin = cac_mh["ripeness"]

    # Warmup YOLO11n-seg + SoftVotingTop3
    anh0 = resize_anh(cv2.imread(str(ROOT / test_df.loc[0, "anh"])), max_size=320)
    m0 = phan_doan_deep(anh0)
    if np.any(m0):
        _du_doan_do_chin_tu_mask(anh0, m0, goi_chin)

    seg_rows = []
    rip_rows = []
    success_pool = []
    failure_pool = []

    for idx, row in test_df.iterrows():
        anh_goc = cv2.imread(str(ROOT / row["anh"]))
        gt_goc = cv2.imread(str(ROOT / row["mask"]), cv2.IMREAD_GRAYSCALE)
        anh = resize_anh(anh_goc, max_size=320)
        gt = cv2.resize(
            gt_goc, (anh.shape[1], anh.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        gt_bin = np.where(gt > 0, 255, 0).astype(np.uint8)

        t0 = perf_counter()
        pred_mask = phan_doan_deep(anh)
        seg_ms = (perf_counter() - t0) * 1000.0

        pred_bin = pred_mask > 0
        gt_bool = gt_bin > 0
        mask_rong = not np.any(pred_bin)

        iou = float(tinh_iou(pred_mask, gt_bin))
        dice = float(tinh_dice(pred_mask, gt_bin))
        bf1 = float(tinh_boundary_f1(pred_mask, gt_bin))
        err = float(sai_so_dien_tich(pred_mask, gt_bin)) if np.any(gt_bool) else 0.0
        tp = int(np.count_nonzero(pred_bin & gt_bool))
        fp = int(np.count_nonzero(pred_bin & (~gt_bool)))
        fn = int(np.count_nonzero((~pred_bin) & gt_bool))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        nhan_that = str(row["nhan"]).upper()
        seg_rows.append(
            {
                "id_anh": row["id_anh"],
                "anh": row["anh"],
                "nhan": nhan_that,
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "boundary_f1": round(bf1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "area_error": round(err, 4),
                "empty_mask": int(mask_rong),
                "iou_lt_030": int(iou < 0.30),
                "seg_ms": round(seg_ms, 2),
            }
        )

        if len(success_pool) < 4 and iou >= 0.88 and not mask_rong:
            success_pool.append((anh.copy(), gt_bin.copy(), pred_mask.copy(), f"{nhan_that}\nIoU={iou:.3f}"))
        if len(failure_pool) < 4 and (mask_rong or iou < 0.30):
            failure_pool.append((anh.copy(), gt_bin.copy(), pred_mask.copy(), f"{nhan_that}\nIoU={iou:.3f}"))

        # Thực nghiệm 02: pipeline phân loại độ chín hiện tại
        if mask_rong:
            pred_label = "UNCERTAIN"
            raw_label = "UNCERTAIN"
            conf = 0.0
            is_unc = True
            ly_do = "Empty YOLO11n-seg mask"
        else:
            kq_chin = _du_doan_do_chin_tu_mask(anh, pred_mask, goi_chin)
            pred_label = str(kq_chin["nhan"])
            raw_label = str(kq_chin["nhan_goc"])
            conf = float(kq_chin["do_tin_cay"])
            is_unc = bool(kq_chin["is_uncertain"])
            ly_do = str(kq_chin.get("ly_do") or "")

        rip_rows.append(
            {
                "id_anh": row["id_anh"],
                "anh": row["anh"],
                "y_true": nhan_that,
                "y_pred": pred_label,
                "y_raw": raw_label,
                "confidence": conf,
                "is_uncertain": int(is_unc),
                "empty_mask": int(mask_rong),
                "reason": ly_do,
            }
        )

    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv(OUT_DIR / "yolo_seg_test.csv", index=False)

    # Đánh giá thêm trên 161 ảnh gốc Laboro Test (không có GT mask, đo detection rate & latency)
    raw_imgs = sorted((ROOT / "data/raw/laboro_tomato/test").glob("*.jpg"))
    raw_non_empty = 0
    raw_times = []
    for p in raw_imgs:
        im = resize_anh(cv2.imread(str(p)), max_size=320)
        t0 = perf_counter()
        m_raw = phan_doan_deep(im)
        raw_times.append((perf_counter() - t0) * 1000.0)
        if np.any(m_raw):
            raw_non_empty += 1

    seg_summary = {
        "crop_test": {
            "n_crops": int(len(seg_df)),
            "n_images": int(seg_df["id_anh"].nunique()),
            "iou_mean": round(float(seg_df["iou"].mean()), 4),
            "iou_median": round(float(seg_df["iou"].median()), 4),
            "iou_ci95": _cluster_bootstrap_ci(seg_df, "id_anh", lambda d: d["iou"].mean()),
            "dice_mean": round(float(seg_df["dice"].mean()), 4),
            "dice_median": round(float(seg_df["dice"].median()), 4),
            "boundary_f1_mean": round(float(seg_df["boundary_f1"].mean()), 4),
            "precision_mean": round(float(seg_df["precision"].mean()), 4),
            "recall_mean": round(float(seg_df["recall"].mean()), 4),
            "area_error_mean": round(float(seg_df["area_error"].mean()), 4),
            "success_rate_non_empty": round(1.0 - float(seg_df["empty_mask"].mean()), 4),
            "empty_mask_rate": round(float(seg_df["empty_mask"].mean()), 4),
            "empty_mask_count": int(seg_df["empty_mask"].sum()),
            "iou_lt_030_rate": round(float(seg_df["iou_lt_030"].mean()), 4),
            "iou_lt_030_count": int(seg_df["iou_lt_030"].sum()),
            "time_mean_ms": round(float(seg_df["seg_ms"].mean()), 2),
            "time_median_ms": round(float(seg_df["seg_ms"].median()), 2),
            "time_p95_ms": round(float(np.percentile(seg_df["seg_ms"], 95)), 2),
            "by_class": {
                cls: {
                    "n": int((seg_df["nhan"] == cls).sum()),
                    "iou_mean": round(float(seg_df.loc[seg_df["nhan"] == cls, "iou"].mean()), 4),
                    "dice_mean": round(float(seg_df.loc[seg_df["nhan"] == cls, "dice"].mean()), 4),
                    "empty_rate": round(float(seg_df.loc[seg_df["nhan"] == cls, "empty_mask"].mean()), 4),
                }
                for cls in LABELS
            },
        },
        "raw_test": {
            "n_images": int(len(raw_imgs)),
            "non_empty_mask_count": int(raw_non_empty),
            "non_empty_rate": round(raw_non_empty / max(1, len(raw_imgs)), 4),
            "time_mean_ms": round(float(np.mean(raw_times)), 2),
            "time_median_ms": round(float(np.median(raw_times)), 2),
            "time_p95_ms": round(float(np.percentile(raw_times, 95)), 2),
        },
    }
    (OUT_DIR / "yolo_seg_test_summary.json").write_text(
        json.dumps(seg_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _ve_luoi_anh(success_pool, CHART_DIR / "yolo_seg_success.png", "Minh họa phân đoạn YOLO11n-seg thành công")
    _ve_luoi_anh(failure_pool, CHART_DIR / "yolo_seg_failures.png", "Minh họa trường hợp YOLO11n-seg thất bại (IoU < 0.30 / Mask rỗng)")

    # Tổng hợp Thực nghiệm 02
    rip_df = pd.DataFrame(rip_rows)
    rip_df.to_csv(OUT_DIR / "end_to_end_ripeness_test_preds.csv", index=False)

    # Nhóm chấp nhận (!is_uncertain)
    acc_df = rip_df[rip_df["is_uncertain"] == 0].reset_index(drop=True)
    # Toàn bộ mẫu: mẫu UNCERTAIN coi như dự đoán sai (dùng nhãn "UNCERTAIN" != 3 lớp thật)
    all_acc = float((rip_df["y_true"] == rip_df["y_pred"]).mean())
    acc_only_acc = float(accuracy_score(acc_df["y_true"], acc_df["y_pred"]))
    acc_only_bal = float(balanced_accuracy_score(acc_df["y_true"], acc_df["y_pred"]))
    acc_only_f1 = float(f1_score(acc_df["y_true"], acc_df["y_pred"], labels=LABELS, average="macro", zero_division=0))
    acc_only_wf1 = float(f1_score(acc_df["y_true"], acc_df["y_pred"], labels=LABELS, average="weighted", zero_division=0))

    # Nếu tính trên toàn bộ 1996 mẫu bằng y_pred (trong đó UNCERTAIN là dự đoán ngoài 3 lớp -> F1 tính theo labels=LABELS)
    all_macro_f1 = float(f1_score(rip_df["y_true"], rip_df["y_pred"], labels=LABELS, average="macro", zero_division=0))
    all_weighted_f1 = float(f1_score(rip_df["y_true"], rip_df["y_pred"], labels=LABELS, average="weighted", zero_division=0))
    all_bal_acc = float(
        np.mean(
            [
                float((rip_df.loc[rip_df["y_true"] == c, "y_pred"] == c).mean())
                for c in LABELS
            ]
        )
    )
    rep_all = classification_report(
        rip_df["y_true"], rip_df["y_pred"], labels=LABELS, output_dict=True, zero_division=0
    )
    rep_acc = classification_report(
        acc_df["y_true"], acc_df["y_pred"], labels=LABELS, output_dict=True, zero_division=0
    )
    cm_acc = confusion_matrix(acc_df["y_true"], acc_df["y_pred"], labels=LABELS)
    _ve_cm(
        cm_acc,
        CHART_DIR / "confusion_matrix_end_to_end_ripeness.png",
        f"Confusion Matrix Độ chín End-to-End (Chấp nhận n={len(acc_df)}/{len(rip_df)})",
    )

    # Đối chiếu với dự đoán cũ trên mask HYBRID_OR_GC (nếu cùng thứ tự image_path)
    old_pipe = goi_chin["model"]
    from backend.vision.features import FEATURE_COLUMNS
    X_old = old_test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    old_preds = old_pipe.predict(X_old)
    old_map = dict(zip(old_test_df["image_path"], zip(old_test_df["ripeness_label"], old_preds)))
    reg_counts = {"total_compared": 0, "old_correct_now_wrong_or_unc": 0, "by_class": {}}
    for _, r in rip_df.iterrows():
        if r["anh"] in old_map:
            reg_counts["total_compared"] += 1
            yt, op = old_map[r["anh"]]
            if op == yt and r["y_pred"] != yt:
                reg_counts["old_correct_now_wrong_or_unc"] += 1
                reg_counts["by_class"][yt] = reg_counts["by_class"].get(yt, 0) + 1

    rip_summary = {
        "n_total": int(len(rip_df)),
        "n_accepted": int(len(acc_df)),
        "uncertain_count": int(rip_df["is_uncertain"].sum()),
        "uncertain_rate": round(float(rip_df["is_uncertain"].mean()), 4),
        "empty_mask_count": int(rip_df["empty_mask"].sum()),
        "empty_mask_rate": round(float(rip_df["empty_mask"].mean()), 4),
        "all_samples": {
            "accuracy": round(all_acc, 4),
            "accuracy_ci95": _cluster_bootstrap_ci(
                rip_df, "id_anh", lambda d: (d["y_true"] == d["y_pred"]).mean()
            ),
            "balanced_accuracy": round(all_bal_acc, 4),
            "macro_f1": round(all_macro_f1, 4),
            "macro_f1_ci95": _cluster_bootstrap_ci(
                rip_df,
                "id_anh",
                lambda d: f1_score(d["y_true"], d["y_pred"], labels=LABELS, average="macro", zero_division=0),
            ),
            "weighted_f1": round(all_weighted_f1, 4),
            "per_class": {
                c: {
                    "precision": round(float(rep_all[c]["precision"]), 4),
                    "recall": round(float(rep_all[c]["recall"]), 4),
                    "f1": round(float(rep_all[c]["f1-score"]), 4),
                    "support": int(rep_all[c]["support"]),
                }
                for c in LABELS
            },
        },
        "accepted_samples": {
            "accuracy": round(acc_only_acc, 4),
            "balanced_accuracy": round(acc_only_bal, 4),
            "macro_f1": round(acc_only_f1, 4),
            "macro_f1_ci95": _cluster_bootstrap_ci(
                acc_df,
                "id_anh",
                lambda d: f1_score(d["y_true"], d["y_pred"], labels=LABELS, average="macro", zero_division=0),
            ),
            "weighted_f1": round(acc_only_wf1, 4),
            "confusion_matrix": cm_acc.tolist(),
            "per_class": {
                c: {
                    "precision": round(float(rep_acc[c]["precision"]), 4),
                    "recall": round(float(rep_acc[c]["recall"]), 4),
                    "f1": round(float(rep_acc[c]["f1-score"]), 4),
                    "support": int(rep_acc[c]["support"]),
                }
                for c in LABELS
            },
        },
        "regression_vs_old_mask": reg_counts,
    }
    (OUT_DIR / "end_to_end_ripeness_test.json").write_text(
        json.dumps(rip_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE EXP 1 & 2")


if __name__ == "__main__":
    main()
