from __future__ import annotations

import hashlib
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

from backend.vision.deep_quality import DEFAULT_DEEP_QUALITY_PATH, du_doan_chat_luong_deep
from backend.vision.deep_seg import DEFAULT_YOLO_SEG_PATH, phan_doan_deep
from backend.vision.defects import khu_choi_inpaint
from backend.vision.metrics import tinh_boundary_f1, tinh_dice, tinh_iou
from backend.vision.pipeline import _du_doan_do_chin_tu_mask, nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh
from backend.vision.ripeness import DEFAULT_MODEL_PATH

LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "reports/charts"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(8192), b""):
            h.update(ch)
    return h.hexdigest()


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


def _eval_laboro_test_frozen(cac_mh: dict) -> dict:
    obj_df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    test_df = obj_df[obj_df["split"] == "test"].reset_index(drop=True)
    goi_chin = cac_mh["ripeness"]

    # Warmup
    a0 = resize_anh(cv2.imread(str(ROOT / test_df.loc[0, "anh"])), max_size=320)
    m0 = phan_doan_deep(a0)
    if np.any(m0):
        _du_doan_do_chin_tu_mask(a0, m0, goi_chin)

    rows = []
    for _, r in test_df.iterrows():
        anh = resize_anh(cv2.imread(str(ROOT / r["anh"])), max_size=320)
        gt_raw = cv2.imread(str(ROOT / r["mask"]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt_raw, (anh.shape[1], anh.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_bin = np.where(gt > 0, 255, 0).astype(np.uint8)

        t0 = perf_counter()
        mask = phan_doan_deep(anh)
        empty = not np.any(mask)
        if empty:
            pred, unc = "UNCERTAIN", True
        else:
            anh_sach = khu_choi_inpaint(anh, mask)
            kq = _du_doan_do_chin_tu_mask(anh, mask, goi_chin, anh_sach=anh_sach)
            pred = str(kq["nhan"])
            unc = bool(kq["is_uncertain"])
        ms = (perf_counter() - t0) * 1000.0

        rows.append(
            {
                "id_anh": r["id_anh"],
                "y_true": str(r["nhan"]).upper(),
                "y_pred": pred,
                "is_uncertain": int(unc),
                "empty_mask": int(empty),
                "iou": float(tinh_iou(mask, gt_bin)),
                "dice": float(tinh_dice(mask, gt_bin)),
                "boundary_f1": float(tinh_boundary_f1(mask, gt_bin)),
                "ms": ms,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "final_frozen_laboro_test.csv", index=False)

    acc_df = df[df["is_uncertain"] == 0].reset_index(drop=True)
    all_acc = float((df["y_true"] == df["y_pred"]).mean())
    all_bal = float(np.mean([float((df.loc[df["y_true"] == c, "y_pred"] == c).mean()) for c in LABELS]))
    all_f1 = float(f1_score(df["y_true"], df["y_pred"], labels=LABELS, average="macro", zero_division=0))
    all_wf1 = float(f1_score(df["y_true"], df["y_pred"], labels=LABELS, average="weighted", zero_division=0))
    rep_all = classification_report(df["y_true"], df["y_pred"], labels=LABELS, output_dict=True, zero_division=0)

    acc_only_acc = float(accuracy_score(acc_df["y_true"], acc_df["y_pred"]))
    acc_only_bal = float(balanced_accuracy_score(acc_df["y_true"], acc_df["y_pred"]))
    acc_only_f1 = float(f1_score(acc_df["y_true"], acc_df["y_pred"], labels=LABELS, average="macro", zero_division=0))
    cm = confusion_matrix(acc_df["y_true"], acc_df["y_pred"], labels=LABELS)

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(3), labels=LABELS, rotation=15, ha="right")
    ax.set_yticks(range(3), labels=LABELS)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(f"Confusion Matrix Độ chín Cuối cùng (Chấp nhận n={len(acc_df)}/{len(df)})", fontsize=11)
    ng = cm.max() / 2.0
    rs = cm.sum(axis=1, keepdims=True)
    for i in range(3):
        for j in range(3):
            pct = (cm[i, j] / rs[i, 0] * 100.0) if rs[i, 0] > 0 else 0.0
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color="white" if cm[i, j] > ng else "black", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "final_ripeness_confusion_matrix.png", dpi=150)
    plt.close(fig)

    return {
        "n_total": int(len(df)),
        "n_images": int(df["id_anh"].nunique()),
        "n_accepted": int(len(acc_df)),
        "uncertain_rate": round(float(df["is_uncertain"].mean()), 4),
        "empty_mask_rate": round(float(df["empty_mask"].mean()), 4),
        "empty_mask_count": int(df["empty_mask"].sum()),
        "segmentation": {
            "iou_mean": round(float(df["iou"].mean()), 4),
            "iou_median": round(float(df["iou"].median()), 4),
            "iou_ci95": _cluster_ci(df, "id_anh", lambda d: d["iou"].mean()),
            "dice_mean": round(float(df["dice"].mean()), 4),
            "dice_median": round(float(df["dice"].median()), 4),
            "boundary_f1_mean": round(float(df["boundary_f1"].mean()), 4),
        },
        "ripeness_all_samples": {
            "accuracy": round(all_acc, 4),
            "accuracy_ci95": _cluster_ci(df, "id_anh", lambda d: (d["y_true"] == d["y_pred"]).mean()),
            "balanced_accuracy": round(all_bal, 4),
            "macro_f1": round(all_f1, 4),
            "macro_f1_ci95": _cluster_ci(df, "id_anh", lambda d: f1_score(d["y_true"], d["y_pred"], labels=LABELS, average="macro", zero_division=0)),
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
        "ripeness_accepted_samples": {
            "accuracy": round(acc_only_acc, 4),
            "balanced_accuracy": round(acc_only_bal, 4),
            "macro_f1": round(acc_only_f1, 4),
            "confusion_matrix": cm.tolist(),
        },
        "latency_seg_plus_ripeness_ms": {
            "median": round(float(df["ms"].median()), 2),
            "p95": round(float(np.percentile(df["ms"], 95)), 2),
        },
    }


def _eval_quality_end_to_end_val_videos(cac_mh: dict) -> dict:
    goi_deep = cac_mh["deep_quality"]
    vids = [
        ("Fresh", "fresh_08", ROOT / "raw_videos/fresh/fresh_08.mp4"),
        ("Rotten", "rotten_07", ROOT / "raw_videos/rotten/rotten_07.mp4"),
    ]
    total_frames = 0
    rejected = 0
    y_true, y_pred = [], []
    per_vid = {}

    for lbl, vname, vp in vids:
        cap = cv2.VideoCapture(str(vp))
        f_idx = 0
        v_tot = 0
        v_rej = 0
        v_ok = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f_idx % 8 == 0:
                v_tot += 1
                total_frames += 1
                anh = resize_anh(frame, max_size=320)
                mask = phan_doan_deep(anh)
                if not np.any(mask) or int(np.count_nonzero(mask)) < 25:
                    v_rej += 1
                    rejected += 1
                else:
                    kq = du_doan_chat_luong_deep(anh, mask, model_bundle=goi_deep)
                    y_true.append(lbl)
                    y_pred.append(str(kq["nhan"]))
                    if kq["nhan"] == lbl:
                        v_ok += 1
            f_idx += 1
        cap.release()
        per_vid[vname] = {
            "true_label": lbl,
            "sampled_frames": v_tot,
            "rejected_empty_mask": v_rej,
            "accepted_frames": v_tot - v_rej,
            "correct_on_accepted": v_ok,
            "accuracy_on_all_frames": round(v_ok / max(1, v_tot), 4),
            "accuracy_on_accepted": round(v_ok / max(1, v_tot - v_rej), 4),
        }

    acc_accepted = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    if not y_true:
        return {"skipped": "Legacy 2-video Val files not present locally", "n_frames": 0}
    f1_accepted = float(f1_score(y_true, y_pred, labels=["Fresh", "Rotten"], average="macro", zero_division=0))
    acc_all = sum(v["correct_on_accepted"] for v in per_vid.values()) / max(1, total_frames)

    return {
        "n_videos": 2,
        "total_sampled_frames": total_frames,
        "rejected_empty_mask": rejected,
        "rejected_rate": round(rejected / max(1, total_frames), 4),
        "accepted_frames": len(y_true),
        "accuracy_all_frames": round(acc_all, 4),
        "accuracy_accepted_frames": round(acc_accepted, 4),
        "macro_f1_accepted_frames": round(f1_accepted, 4),
        "per_video": per_vid,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    cac_mh = nap_cac_mo_hinh()
    test_res = _eval_laboro_test_frozen(cac_mh)
    val_vid_res = _eval_quality_end_to_end_val_videos(cac_mh)

    out = {
        "checkpoints": {
            "yolo_seg": {
                "path": str(DEFAULT_YOLO_SEG_PATH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(DEFAULT_YOLO_SEG_PATH),
                "size_mb": round(DEFAULT_YOLO_SEG_PATH.stat().st_size / (1024 * 1024), 2),
            },
            "ripeness": {
                "path": str(DEFAULT_MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(DEFAULT_MODEL_PATH),
                "size_mb": round(DEFAULT_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
            },
            "deep_quality": {
                "path": str(DEFAULT_DEEP_QUALITY_PATH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(DEFAULT_DEEP_QUALITY_PATH),
                "size_mb": round(DEFAULT_DEEP_QUALITY_PATH.stat().st_size / (1024 * 1024), 2),
            },
        },
        "laboro_test_frozen": test_res,
        "quality_val_videos_end_to_end": val_vid_res,
    }
    (OUT_DIR / "final_freeze_evaluation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
