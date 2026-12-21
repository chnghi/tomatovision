from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.metrics import (
    sai_so_dien_tich,
    tinh_boundary_f1,
    tinh_dice,
    tinh_iou,
)
from backend.vision.pipeline import _du_doan_do_chin_tu_mask, nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh
from backend.vision.segmentation import lay_vung_lon_nhat

LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "reports/charts"
PRETRAINED_PT = ROOT / "models/yolo11n-seg.pt"
FINETUNED_PT = ROOT / "models/yolo11n-seg-tomato.pt"
DATA_YAML = ROOT / "data/yolo_seg_tomato/data.yaml"


def _phan_doan_yolo(
    model: YOLO,
    img: np.ndarray,
    ignore_cls0: bool,
    imgsz: int = 320,
    conf: float = 0.25,
) -> np.ndarray:
    cao, rong = img.shape[:2]
    thiet_bi = 0 if torch.cuda.is_available() else "cpu"
    res = model.predict(img, conf=conf, imgsz=imgsz, device=thiet_bi, verbose=False)
    if not res or res[0].masks is None:
        return np.zeros((cao, rong), dtype=np.uint8)

    r = res[0]
    masks_data = r.masks.data.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
    dt_min = 0.01 * cao * rong

    mask_tot = None
    dt_max = 0
    for i, m in enumerate(masks_data):
        if ignore_cls0 and i < len(cls_ids) and cls_ids[i] == 0:
            continue
        m_bin = cv2.resize(
            (m > 0.5).astype(np.uint8) * 255,
            (rong, cao),
            interpolation=cv2.INTER_NEAREST,
        )
        dt = int(np.count_nonzero(m_bin))
        if dt >= dt_min and dt > dt_max:
            dt_max = dt
            mask_tot = m_bin

    if mask_tot is None or not np.any(mask_tot):
        return np.zeros((cao, rong), dtype=np.uint8)
    mask_sach = lay_vung_lon_nhat(mask_tot)
    return mask_sach if np.any(mask_sach) else np.zeros((cao, rong), dtype=np.uint8)


def _cluster_ci(df: pd.DataFrame, group_col: str, fn, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    grouped = {g: sub for g, sub in df.groupby(group_col)}
    vals = []
    for _ in range(n_boot):
        chon = rng.choice(groups, size=len(groups), replace=True)
        mau = pd.concat([grouped[g] for g in chon], ignore_index=True)
        vals.append(float(fn(mau)))
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))


def _danh_gia_seg_tren_df(
    model: YOLO,
    df: pd.DataFrame,
    ignore_cls0: bool,
    save_vis_prefix: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    rows = []
    succ_pool, fail_pool = [], []

    # Warmup
    a0 = resize_anh(cv2.imread(str(ROOT / df.loc[0, "anh"])), max_size=320)
    _phan_doan_yolo(model, a0, ignore_cls0=ignore_cls0)

    for _, r in df.iterrows():
        anh = resize_anh(cv2.imread(str(ROOT / r["anh"])), max_size=320)
        gt_raw = cv2.imread(str(ROOT / r["mask"]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt_raw, (anh.shape[1], anh.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_bin = np.where(gt > 0, 255, 0).astype(np.uint8)

        t0 = perf_counter()
        pred = _phan_doan_yolo(model, anh, ignore_cls0=ignore_cls0)
        ms = (perf_counter() - t0) * 1000.0

        pb = pred > 0
        gb = gt_bin > 0
        empty = not np.any(pb)
        iou = float(tinh_iou(pred, gt_bin))
        dice = float(tinh_dice(pred, gt_bin))
        bf1 = float(tinh_boundary_f1(pred, gt_bin))
        err = float(sai_so_dien_tich(pred, gt_bin)) if np.any(gb) else 0.0
        tp = int(np.count_nonzero(pb & gb))
        fp = int(np.count_nonzero(pb & (~gb)))
        fn = int(np.count_nonzero((~pb) & gb))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        nhan = str(r["nhan"]).upper()

        rows.append(
            {
                "id_anh": r["id_anh"],
                "anh": r["anh"],
                "nhan": nhan,
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "boundary_f1": round(bf1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "area_error": round(err, 4),
                "empty_mask": int(empty),
                "iou_lt_030": int(iou < 0.30),
                "seg_ms": round(ms, 2),
            }
        )

        if save_vis_prefix:
            if len(succ_pool) < 4 and not empty and iou >= 0.88:
                succ_pool.append((anh.copy(), gt_bin.copy(), pred.copy(), f"{nhan}\nIoU={iou:.3f}"))
            if len(fail_pool) < 4 and (empty or iou < 0.30):
                fail_pool.append((anh.copy(), gt_bin.copy(), pred.copy(), f"{nhan}\nIoU={iou:.3f}"))

    res_df = pd.DataFrame(rows)
    if save_vis_prefix:
        _ve_luoi(succ_pool, CHART_DIR / f"{save_vis_prefix}_success.png", "Phân đoạn thành công (YOLO11n-seg Fine-tuned)")
        _ve_luoi(fail_pool, CHART_DIR / f"{save_vis_prefix}_failures.png", "Trường hợp thất bại / IoU < 0.30 (YOLO11n-seg Fine-tuned)")

    summary = {
        "n_crops": int(len(res_df)),
        "n_images": int(res_df["id_anh"].nunique()),
        "iou_mean": round(float(res_df["iou"].mean()), 4),
        "iou_median": round(float(res_df["iou"].median()), 4),
        "iou_ci95": _cluster_ci(res_df, "id_anh", lambda d: d["iou"].mean()),
        "dice_mean": round(float(res_df["dice"].mean()), 4),
        "dice_median": round(float(res_df["dice"].median()), 4),
        "boundary_f1_mean": round(float(res_df["boundary_f1"].mean()), 4),
        "precision_mean": round(float(res_df["precision"].mean()), 4),
        "recall_mean": round(float(res_df["recall"].mean()), 4),
        "area_error_mean": round(float(res_df["area_error"].mean()), 4),
        "empty_mask_rate": round(float(res_df["empty_mask"].mean()), 4),
        "empty_mask_count": int(res_df["empty_mask"].sum()),
        "iou_lt_030_rate": round(float(res_df["iou_lt_030"].mean()), 4),
        "iou_lt_030_count": int(res_df["iou_lt_030"].sum()),
        "time_median_ms": round(float(res_df["seg_ms"].median()), 2),
        "time_p95_ms": round(float(np.percentile(res_df["seg_ms"], 95)), 2),
        "by_class": {
            c: {
                "n": int((res_df["nhan"] == c).sum()),
                "iou_mean": round(float(res_df.loc[res_df["nhan"] == c, "iou"].mean()), 4),
                "dice_mean": round(float(res_df.loc[res_df["nhan"] == c, "dice"].mean()), 4),
                "empty_rate": round(float(res_df.loc[res_df["nhan"] == c, "empty_mask"].mean()), 4),
            }
            for c in LABELS
        },
    }
    return summary, res_df


def _ve_luoi(items: list, out_path: Path, title: str) -> None:
    if not items:
        return
    fig, axes = plt.subplots(len(items), 3, figsize=(10.5, 3.0 * len(items)), dpi=150)
    if len(items) == 1:
        axes = np.expand_dims(axes, axis=0)
    cols = ["Ảnh đầu vào (320px)", "Ground-Truth Mask", "Mask YOLO Fine-tuned"]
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


def _danh_gia_ripeness(model: YOLO, df: pd.DataFrame, goi_chin: dict, cm_out: Path | None = None) -> tuple[dict, pd.DataFrame]:
    rows = []
    times_total = []
    for _, r in df.iterrows():
        anh = resize_anh(cv2.imread(str(ROOT / r["anh"])), max_size=320)
        t0 = perf_counter()
        mask = _phan_doan_yolo(model, anh, ignore_cls0=False)
        empty = not np.any(mask)
        if empty:
            pred, raw, conf, unc = "UNCERTAIN", "UNCERTAIN", 0.0, True
        else:
            kq = _du_doan_do_chin_tu_mask(anh, mask, goi_chin)
            pred = str(kq["nhan"])
            raw = str(kq["nhan_goc"])
            conf = float(kq["do_tin_cay"])
            unc = bool(kq["is_uncertain"])
        times_total.append((perf_counter() - t0) * 1000.0)
        rows.append(
            {
                "id_anh": r["id_anh"],
                "anh": r["anh"],
                "y_true": str(r["nhan"]).upper(),
                "y_pred": pred,
                "y_raw": raw,
                "confidence": conf,
                "is_uncertain": int(unc),
                "empty_mask": int(empty),
            }
        )

    rdf = pd.DataFrame(rows)
    acc_df = rdf[rdf["is_uncertain"] == 0].reset_index(drop=True)
    all_acc = float((rdf["y_true"] == rdf["y_pred"]).mean())
    all_bal = float(np.mean([float((rdf.loc[rdf["y_true"] == c, "y_pred"] == c).mean()) for c in LABELS]))
    all_f1 = float(f1_score(rdf["y_true"], rdf["y_pred"], labels=LABELS, average="macro", zero_division=0))
    all_wf1 = float(f1_score(rdf["y_true"], rdf["y_pred"], labels=LABELS, average="weighted", zero_division=0))
    rep_all = classification_report(rdf["y_true"], rdf["y_pred"], labels=LABELS, output_dict=True, zero_division=0)

    acc_only_acc = float(accuracy_score(acc_df["y_true"], acc_df["y_pred"])) if len(acc_df) else 0.0
    acc_only_bal = float(balanced_accuracy_score(acc_df["y_true"], acc_df["y_pred"])) if len(acc_df) else 0.0
    acc_only_f1 = float(f1_score(acc_df["y_true"], acc_df["y_pred"], labels=LABELS, average="macro", zero_division=0)) if len(acc_df) else 0.0
    cm = confusion_matrix(acc_df["y_true"], acc_df["y_pred"], labels=LABELS)

    if cm_out is not None:
        fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(LABELS)), labels=LABELS, rotation=15, ha="right")
        ax.set_yticks(range(len(LABELS)), labels=LABELS)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thực tế")
        ax.set_title(f"Confusion Matrix Độ chín Phase 2 (Test n={len(acc_df)}/{len(rdf)})", fontsize=11)
        ng = cm.max() / 2.0 if cm.size else 0.0
        rs = cm.sum(axis=1, keepdims=True)
        for i in range(3):
            for j in range(3):
                pct = (cm[i, j] / rs[i, 0] * 100.0) if rs[i, 0] > 0 else 0.0
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color="white" if cm[i, j] > ng else "black", fontsize=9, fontweight="bold")
        fig.tight_layout()
        fig.savefig(cm_out, dpi=150)
        plt.close(fig)

    return {
        "n_total": int(len(rdf)),
        "n_accepted": int(len(acc_df)),
        "uncertain_rate": round(float(rdf["is_uncertain"].mean()), 4),
        "empty_mask_rate": round(float(rdf["empty_mask"].mean()), 4),
        "time_median_ms": round(float(np.median(times_total)), 2),
        "time_p95_ms": round(float(np.percentile(times_total, 95)), 2),
        "all_samples": {
            "accuracy": round(all_acc, 4),
            "accuracy_ci95": _cluster_ci(rdf, "id_anh", lambda d: (d["y_true"] == d["y_pred"]).mean()),
            "balanced_accuracy": round(all_bal, 4),
            "macro_f1": round(all_f1, 4),
            "macro_f1_ci95": _cluster_ci(rdf, "id_anh", lambda d: f1_score(d["y_true"], d["y_pred"], labels=LABELS, average="macro", zero_division=0)),
            "weighted_f1": round(all_wf1, 4),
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
            "confusion_matrix": cm.tolist(),
        },
    }, rdf


def _ve_so_sanh_charts(pre_val: dict, ft_val: dict) -> None:
    metrics_k = ["IoU Mean", "IoU Median", "Dice Mean", "Mask rỗng", "IoU < 0.30"]
    v_pre = [pre_val["iou_mean"], pre_val["iou_median"], pre_val["dice_mean"], pre_val["empty_mask_rate"], pre_val["iou_lt_030_rate"]]
    v_ft = [ft_val["iou_mean"], ft_val["iou_median"], ft_val["dice_mean"], ft_val["empty_mask_rate"], ft_val["iou_lt_030_rate"]]

    x = np.arange(len(metrics_k))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    b1 = ax.bar(x - w / 2, v_pre, w, label="Pretrained COCO (yolo11n-seg.pt)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, v_ft, w, label="Fine-tuned Tomato (yolo11n-seg-tomato.pt)", color="#16a34a")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x, labels=metrics_k)
    ax.set_ylabel("Giá trị (0–1)")
    ax.set_title("Đối chứng phân đoạn Validation: Pretrained COCO vs Fine-tuned Tomato")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "yolo_comparison_metrics.png", dpi=150)
    plt.close(fig)

    # Tỷ lệ bỏ sót theo độ chín
    x2 = np.arange(len(LABELS))
    m_pre = [pre_val["by_class"][c]["empty_rate"] * 100.0 for c in LABELS]
    m_ft = [ft_val["by_class"][c]["empty_rate"] * 100.0 for c in LABELS]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    b1 = ax.bar(x2 - w / 2, m_pre, w, label="Pretrained COCO", color="#ef4444")
    b2 = ax.bar(x2 + w / 2, m_ft, w, label="Fine-tuned Tomato", color="#2563eb")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x2, labels=LABELS)
    ax.set_ylabel("Tỷ lệ mask rỗng (%)")
    ax.set_title("Tỷ lệ bỏ sót theo nhóm độ chín trên tập Validation (n=1.224)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "yolo_miss_rate_by_ripeness.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    obj_df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    val_df = obj_df[obj_df["split"] == "val"].reset_index(drop=True)
    test_df = obj_df[obj_df["split"] == "test"].reset_index(drop=True)

    m_pre = YOLO(str(PRETRAINED_PT))
    m_ft = YOLO(str(FINETUNED_PT))

    # 1. Đối chứng phân đoạn trên Validation (crop)
    pre_val_sum, _ = _danh_gia_seg_tren_df(m_pre, val_df, ignore_cls0=True)
    ft_val_sum, ft_val_df = _danh_gia_seg_tren_df(m_ft, val_df, ignore_cls0=False, save_vis_prefix="yolo_p2")
    ft_val_df.to_csv(OUT_DIR / "yolo_p2_val_crops.csv", index=False)

    # 2. Đánh giá Mask mAP trên 129 ảnh gốc Validation cho mô hình fine-tuned
    thiet_bi = 0 if torch.cuda.is_available() else "cpu"
    val_map = m_ft.val(data=str(DATA_YAML), split="val", imgsz=640, device=thiet_bi, workers=0, verbose=False)
    ft_raw_val_map = {
        "mask_map50": round(float(val_map.seg.map50), 4),
        "mask_map50_95": round(float(val_map.seg.map), 4),
        "mask_precision": round(float(val_map.seg.mp), 4),
        "mask_recall": round(float(val_map.seg.mr), 4),
    }

    # So sánh tỷ lệ phát hiện trên 129 ảnh gốc Validation (Pretrained vs Fine-tuned)
    val_raw_imgs = sorted((ROOT / "data/yolo_seg_tomato/images/val").glob("*"))
    pre_raw_hit, ft_raw_hit = 0, 0
    for p in val_raw_imgs:
        im = resize_anh(cv2.imread(str(p)), max_size=320)
        if np.any(_phan_doan_yolo(m_pre, im, ignore_cls0=True)):
            pre_raw_hit += 1
        if np.any(_phan_doan_yolo(m_ft, im, ignore_cls0=False)):
            ft_raw_hit += 1

    seg_compare = {
        "val_crops_pretrained": pre_val_sum,
        "val_crops_finetuned": ft_val_sum,
        "val_raw_129_images": {
            "pretrained_non_empty_count": pre_raw_hit,
            "pretrained_non_empty_rate": round(pre_raw_hit / len(val_raw_imgs), 4),
            "finetuned_non_empty_count": ft_raw_hit,
            "finetuned_non_empty_rate": round(ft_raw_hit / len(val_raw_imgs), 4),
            "finetuned_yolo_val_map": ft_raw_val_map,
        },
    }
    (OUT_DIR / "yolo_model_comparison.json").write_text(
        json.dumps(seg_compare, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _ve_so_sanh_charts(pre_val_sum, ft_val_sum)

    # 3. Kiểm định phân loại độ chín Phase 2 (Val trước, sau đó Test)
    cac_mh = nap_cac_mo_hinh()
    goi_chin = cac_mh["ripeness"]
    rip_val_sum, _ = _danh_gia_ripeness(m_ft, val_df, goi_chin)
    rip_test_sum, rip_test_df = _danh_gia_ripeness(
        m_ft, test_df, goi_chin, cm_out=CHART_DIR / "confusion_matrix_ripeness_phase2.png"
    )
    rip_test_df.to_csv(OUT_DIR / "end_to_end_ripeness_phase2_test_preds.csv", index=False)

    # Đánh giá phân đoạn Test cho mô hình fine-tuned (1.996 crops) để đối chiếu Phase 1
    ft_test_sum, _ = _danh_gia_seg_tren_df(m_ft, test_df, ignore_cls0=False)

    phase2_res = {
        "ripeness_val": rip_val_sum,
        "ripeness_test": rip_test_sum,
        "seg_test_finetuned": ft_test_sum,
    }
    (OUT_DIR / "end_to_end_ripeness_phase2.json").write_text(
        json.dumps(phase2_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE PHASE 2 EVAL")


if __name__ == "__main__":
    main()
