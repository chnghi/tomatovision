"""Evaluate frozen FULL, HYBRID_OR, and HYBRID_OR_GC on the Laboro Test split."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.vision.features import phan_doan_hybrid_or, phan_doan_hybrid_or_grabcut
from backend.vision.metrics import (
    sai_so_dien_tich,
    tinh_boundary_f1,
    tinh_dice,
    tinh_iou,
)

matplotlib.use("Agg")


def paired_cluster_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster bootstrap (by id_anh) for mean(A) - mean(B)."""
    merged = df_a[["id_anh", "object_image", metric]].merge(
        df_b[["id_anh", "object_image", metric]],
        on=["id_anh", "object_image"],
        suffixes=("_a", "_b"),
    )
    merged["diff"] = merged[f"{metric}_a"] - merged[f"{metric}_b"]
    cluster_groups = [g["diff"].to_numpy() for _, g in merged.groupby("id_anh")]
    n_clusters = len(cluster_groups)
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_clusters, size=n_clusters)
        sample = np.concatenate([cluster_groups[i] for i in idxs])
        diffs[b] = float(np.mean(sample))

    obs_diff = float(merged["diff"].mean())
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_one_sided = float(np.mean(diffs <= 0.0))
    return {
        "obs_diff": round(obs_diff, 4),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "p_value_vs_zero": round(p_one_sided, 4),
    }


def save_seg_grid(
    rows: pd.DataFrame,
    title: str,
    out_path: Path,
    root: Path,
) -> None:
    if rows.empty:
        return
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(11, 2.7 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, r in enumerate(rows.itertuples(index=False)):
        img = cv2.cvtColor(cv2.imread(str(root / r.object_image)), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(str(root / r.gt_mask), cv2.IMREAD_GRAYSCALE)
        m_or = phan_doan_hybrid_or(cv2.imread(str(root / r.object_image)))
        m_gc = phan_doan_hybrid_or_grabcut(cv2.imread(str(root / r.object_image)))

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{Path(r.object_image).name}\n({r.nhan})", fontsize=8)
        axes[i, 1].imshow(gt, cmap="gray")
        axes[i, 1].set_title("Ground Truth", fontsize=8)
        axes[i, 2].imshow(m_or, cmap="gray")
        axes[i, 2].set_title(f"HYBRID_OR\nIoU={r.iou_or:.3f}", fontsize=8)
        axes[i, 3].imshow(m_gc, cmap="gray")
        axes[i, 3].set_title(f"HYBRID_OR_GC\nIoU={r.iou_gc:.3f}", fontsize=8)
        for j in range(4):
            axes[i, j].axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data/splits/laboro_objects.csv")
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    records = []
    for idx, row in enumerate(test_df.itertuples(index=False), start=1):
        img = cv2.imread(str(root / row.anh))
        gt = cv2.imread(str(root / row.mask), cv2.IMREAD_GRAYSCALE)

        methods = {
            "FULL": (lambda im: np.full(im.shape[:2], 255, dtype=np.uint8)),
            "HYBRID_OR": phan_doan_hybrid_or,
            "HYBRID_OR_GC": phan_doan_hybrid_or_grabcut,
        }

        for name, fn in methods.items():
            t0 = perf_counter()
            pred = fn(img)
            ms = (perf_counter() - t0) * 1000.0
            mg, gg = pred > 0, gt > 0
            tp = float(np.sum(mg & gg))
            prec = tp / float(np.sum(mg)) if np.any(mg) else 0.0
            rec = tp / float(np.sum(gg)) if np.any(gg) else 0.0
            records.append(
                {
                    "id_anh": row.id_anh,
                    "object_image": row.anh,
                    "gt_mask": row.mask,
                    "nhan": row.nhan,
                    "method": name,
                    "iou": tinh_iou(pred, gt),
                    "dice": tinh_dice(pred, gt),
                    "boundary_f1": tinh_boundary_f1(pred, gt, 2),
                    "area_error": sai_so_dien_tich(pred, gt),
                    "precision": prec,
                    "recall": rec,
                    "time_ms": ms,
                }
            )
        if idx % 500 == 0 or idx == len(test_df):
            print(f"[{idx}/{len(test_df)}]")

    res_df = pd.DataFrame(records)
    out_csv = root / "outputs/segmentation_test.csv"
    res_df.to_csv(out_csv, index=False)

    summary = (
        res_df.groupby("method")[
            ["iou", "dice", "boundary_f1", "area_error", "precision", "recall", "time_ms"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== Test Split Segmentation Summary (N=1,996) ===")
    print(summary.to_string())

    by_class = (
        res_df.groupby(["method", "nhan"])[
            ["iou", "dice", "boundary_f1", "area_error", "precision", "recall"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== By Ripeness Class ===")
    print(by_class.to_string())

    # Tail & failure analysis
    tail_stats = {}
    for m in ("FULL", "HYBRID_OR", "HYBRID_OR_GC"):
        sub = res_df[res_df["method"] == m]
        tail_stats[m] = {
            "iou_p5": round(float(np.percentile(sub["iou"], 5)), 4),
            "iou_p10": round(float(np.percentile(sub["iou"], 10)), 4),
            "iou_p25": round(float(np.percentile(sub["iou"], 25)), 4),
            "iou_median": round(float(np.median(sub["iou"])), 4),
            "catastrophic_lt_0.30": int((sub["iou"] < 0.30).sum()),
            "poor_lt_0.50": int((sub["iou"] < 0.50).sum()),
            "time_median_ms": round(float(np.median(sub["time_ms"])), 2),
            "time_p95_ms": round(float(np.percentile(sub["time_ms"], 95)), 2),
        }
    print("\n=== Lower-Tail & Failure Stats ===")
    print(json.dumps(tail_stats, indent=2))

    df_or = res_df[res_df["method"] == "HYBRID_OR"]
    df_gc = res_df[res_df["method"] == "HYBRID_OR_GC"]
    df_full = res_df[res_df["method"] == "FULL"]

    bootstrap = {
        "HYBRID_OR_GC_vs_HYBRID_OR": {
            metric: paired_cluster_bootstrap(df_gc, df_or, metric)
            for metric in ("iou", "dice", "boundary_f1", "area_error")
        },
        "HYBRID_OR_GC_vs_FULL": {
            metric: paired_cluster_bootstrap(df_gc, df_full, metric)
            for metric in ("iou", "dice", "boundary_f1", "area_error")
        },
    }
    print("\n=== Paired Cluster Bootstrap (161 image clusters, 1000 resamples) ===")
    print(json.dumps(bootstrap, indent=2))

    # Save JSON summary
    json_out = {
        "n_crops": int(len(test_df)),
        "n_original_images": int(test_df["id_anh"].nunique()),
        "summary_mean": summary.to_dict(orient="index"),
        "by_class_mean": {
            f"{m}_{c}": vals for (m, c), vals in by_class.iterrows()
        },
        "tail_and_latency": tail_stats,
        "paired_cluster_bootstrap": bootstrap,
    }
    (root / "outputs/segmentation_test_summary.json").write_text(
        json.dumps(json_out, indent=2, default=lambda o: o.to_dict() if hasattr(o, "to_dict") else str(o)),
        encoding="utf-8",
    )

    # Visualizations: top 3 successes & 3 worst failures of HYBRID_OR_GC
    paired = df_gc[["id_anh", "object_image", "gt_mask", "nhan", "iou"]].merge(
        df_or[["id_anh", "object_image", "iou"]],
        on=["id_anh", "object_image"],
        suffixes=("_gc", "_or"),
    )
    succ = paired.sort_values("iou_gc", ascending=False).groupby("nhan").head(1)
    fail = paired.sort_values("iou_gc", ascending=True).head(3)
    save_seg_grid(succ, "Test Segmentation Success Cases (HYBRID_OR_GC)", root / "outputs/seg_test_success.png", root)
    save_seg_grid(fail, "Test Segmentation Failure Cases (HYBRID_OR_GC)", root / "outputs/seg_test_failures.png", root)


if __name__ == "__main__":
    main()
