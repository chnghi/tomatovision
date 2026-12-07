"""Pilot & full benchmark of segmentation improvements over HYBRID_OR."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from backend.vision.metrics import (
    sai_so_dien_tich,
    tinh_boundary_f1,
    tinh_dice,
    tinh_iou,
)
from backend.vision.segmentation import (
    lam_sach_mask,
    lay_vung_lon_nhat,
    phan_doan_hsv,
    phan_doan_lab,
    phan_doan_watershed,
)


def hybrid_or(img: np.ndarray) -> np.ndarray:
    m04 = lam_sach_mask(phan_doan_hsv(img))
    ws = phan_doan_watershed(img, 6, 2, "bgr")
    return cv2.bitwise_or(m04, ws)


def hybrid_or_grabcut(img: np.ndarray, iters: int = 2, clean: bool = True) -> np.ndarray:
    m04 = lam_sach_mask(phan_doan_hsv(img))
    ws = phan_doan_watershed(img, 6, 2, "bgr")
    union = cv2.bitwise_or(m04, ws)
    inter = cv2.bitwise_and(m04, ws)

    h, w = img.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[union > 0] = cv2.GC_PR_FGD

    # Border 2px as sure background where union is 0
    border = np.zeros((h, w), dtype=bool)
    border[:2, :] = True
    border[-2:, :] = True
    border[:, :2] = True
    border[:, -2:] = True
    gc_mask[border & (union == 0)] = cv2.GC_BGD

    if np.count_nonzero(inter) >= 16:
        gc_mask[inter > 0] = cv2.GC_FGD
    else:
        cy, cx = h // 2, w // 2
        r = max(2, min(h, w) // 12)
        gc_mask[cy - r : cy + r, cx - r : cx + r] = cv2.GC_FGD

    # Ensure both FG and BG exist for grabCut
    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return union

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc_mask, None, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK)

    out = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    if clean and np.any(out):
        out = lay_vung_lon_nhat(lam_sach_mask(out, n=3))
    return out if np.any(out) else union


def hybrid_or_largest(img: np.ndarray) -> np.ndarray:
    union = hybrid_or(img)
    out = lay_vung_lon_nhat(lam_sach_mask(union, n=3))
    return out if np.any(out) else union


def lab_hsv_grabcut(img: np.ndarray, iters: int = 2) -> np.ndarray:
    m_hsv = lam_sach_mask(phan_doan_hsv(img))
    m_lab = lam_sach_mask(phan_doan_lab(img))
    ws = phan_doan_watershed(img, 6, 2, "bgr")
    union = cv2.bitwise_or(cv2.bitwise_or(m_hsv, m_lab), ws)
    inter = cv2.bitwise_and(cv2.bitwise_and(m_hsv, m_lab), ws)

    h, w = img.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[union > 0] = cv2.GC_PR_FGD
    if np.count_nonzero(inter) >= 16:
        gc_mask[inter > 0] = cv2.GC_FGD
    else:
        cy, cx = h // 2, w // 2
        r = max(2, min(h, w) // 12)
        gc_mask[cy - r : cy + r, cx - r : cx + r] = cv2.GC_FGD

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return union

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc_mask, None, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK)

    out = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    if np.any(out):
        out = lay_vung_lon_nhat(lam_sach_mask(out, n=3))
    return out if np.any(out) else union


def precision_recall(mask: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    m = mask > 0
    g = gt > 0
    tp = float(np.sum(m & g))
    fp = float(np.sum(m & ~g))
    fn = float(np.sum(~m & g))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return prec, rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--out", type=str, default="outputs/segmentation_benchmark.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data/splits/laboro_objects.csv")
    sub = df[df["split"] == args.split].copy()
    if args.limit > 0 and args.limit < len(sub):
        # Stratified sample
        parts = [
            g.sample(n=max(1, round(args.limit * len(g) / len(sub))), random_state=42)
            for _, g in sub.groupby("nhan")
        ]
        sub = pd.concat(parts, ignore_index=True)

    methods = {
        "HYBRID_OR": hybrid_or,
        "HYBRID_OR_LARGEST": hybrid_or_largest,
        "HYBRID_OR_GC2": lambda im: hybrid_or_grabcut(im, iters=2, clean=True),
        "LAB_HSV_GC2": lambda im: lab_hsv_grabcut(im, iters=2),
    }

    records = []
    for i, row in enumerate(sub.itertuples(index=False), start=1):
        img = cv2.imread(str(root / row.anh))
        gt = cv2.imread(str(root / row.mask), cv2.IMREAD_GRAYSCALE)
        for name, fn in methods.items():
            t0 = perf_counter()
            pred = fn(img)
            elapsed_ms = (perf_counter() - t0) * 1000.0
            prec, rec = precision_recall(pred, gt)
            records.append(
                {
                    "id_anh": row.id_anh,
                    "nhan": row.nhan,
                    "method": name,
                    "iou": tinh_iou(pred, gt),
                    "dice": tinh_dice(pred, gt),
                    "boundary_f1": tinh_boundary_f1(pred, gt, 2),
                    "area_error": sai_so_dien_tich(pred, gt),
                    "precision": prec,
                    "recall": rec,
                    "time_ms": elapsed_ms,
                }
            )
        if i % 100 == 0 or i == len(sub):
            print(f"[{i}/{len(sub)}]")

    res_df = pd.DataFrame(records)
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_path, index=False)

    summary = (
        res_df.groupby("method")[
            ["iou", "dice", "boundary_f1", "area_error", "precision", "recall", "time_ms"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== Segmentation Comparison ===")
    print(summary)
    print("\n=== Unripe IoU Comparison ===")
    print(
        res_df[res_df["nhan"] == "unripe"]
        .groupby("method")[["iou", "dice", "boundary_f1", "area_error"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    main()
