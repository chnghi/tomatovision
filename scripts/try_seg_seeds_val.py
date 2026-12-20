"""So sánh các seed Watershed/LAB khác nhau với GrabCut trên Validation Laboro (mỗi crop thứ 3)."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.metrics import sai_so_dien_tich, tinh_boundary_f1, tinh_dice, tinh_iou
from backend.vision.segmentation import (
    lam_sach_mask,
    lay_vung_lon_nhat,
    phan_doan_hsv,
    phan_doan_lab,
    phan_doan_watershed,
    phan_doan_watershed_dt,
)

GOC = Path(__file__).resolve().parents[1]


def chay_gc(img: np.ndarray, m1: np.ndarray, m2: np.ndarray, max_dim: int = 140, iters: int = 2) -> np.ndarray:
    h, w = img.shape[:2]
    ty_le = min(1.0, max_dim / max(h, w))
    nho = cv2.resize(img, (max(16, int(w * ty_le)), max(16, int(h * ty_le))), interpolation=cv2.INTER_AREA) if ty_le < 1.0 else img
    a, b = m1(nho), m2(nho)
    hop, giao = cv2.bitwise_or(a, b), cv2.bitwise_and(a, b)
    cn, rn = nho.shape[:2]
    gc = np.full((cn, rn), cv2.GC_PR_BGD, dtype=np.uint8)
    gc[hop > 0] = cv2.GC_PR_FGD
    vien = np.zeros((cn, rn), dtype=bool)
    vien[:2, :] = vien[-2:, :] = vien[:, :2] = vien[:, -2:] = True
    gc[vien & (hop == 0)] = cv2.GC_BGD
    if np.count_nonzero(giao) >= 12:
        gc[giao > 0] = cv2.GC_FGD
    else:
        cy, cx = cn // 2, rn // 2
        bk = max(2, min(cn, rn) // 10)
        gc[cy - bk : cy + bk, cx - bk : cx + bk] = cv2.GC_FGD
    if np.any((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)) and np.any((gc == cv2.GC_BGD) | (gc == cv2.GC_PR_BGD)):
        cv2.setRNGSeed(42)
        cv2.grabCut(nho, gc, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), iters, cv2.GC_INIT_WITH_MASK)
        kq = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        kq = lay_vung_lon_nhat(lam_sach_mask(kq, n=3)) if np.any(kq) else hop
        if not np.any(kq):
            kq = hop
    else:
        kq = hop
    return cv2.resize(kq, (w, h), interpolation=cv2.INTER_NEAREST) if ty_le < 1.0 else kq


def main() -> None:
    df = pd.read_csv(GOC / "data/splits/laboro_objects.csv")
    df = df[df["split"] == "val"].iloc[::3]
    ung_vien = {
        "BASE(HSV+WS_BGR)": phan_doan_hybrid_or_grabcut,
        "HSV+WS_DT_HSV": lambda im: chay_gc(im, lambda x: lam_sach_mask(phan_doan_hsv(x)), lambda x: phan_doan_watershed_dt(x, source="hsv")),
        "LAB+WS_BGR": lambda im: chay_gc(im, lambda x: lam_sach_mask(phan_doan_lab(x)), lambda x: phan_doan_watershed(x, 6, 2, "bgr")),
        "LAB+WS_DT_LAB": lambda im: chay_gc(im, lambda x: lam_sach_mask(phan_doan_lab(x)), lambda x: phan_doan_watershed_dt(x, source="lab")),
    }
    kq = []
    for r in df.itertuples(index=False):
        im = cv2.imread(str(GOC / r.anh))
        gt = cv2.imread(str(GOC / r.mask), cv2.IMREAD_GRAYSCALE)
        for ten, fn in ung_vien.items():
            t0 = perf_counter()
            p = fn(im)
            ms = (perf_counter() - t0) * 1000
            kq.append({"seed": ten, "iou": tinh_iou(p, gt), "dice": tinh_dice(p, gt),
                       "bf1": tinh_boundary_f1(p, gt, 2), "area_err": sai_so_dien_tich(p, gt), "ms": ms})
    t = pd.DataFrame(kq).groupby("seed", sort=False).mean().round(4)
    out = "\n".join(["# Thử seed Watershed/LAB với GrabCut (Validation, mỗi crop thứ 3)", "", f"N = {len(df)} crop.", "", "```", t.to_string(), "```"]) + "\n"
    (GOC / "reports/segmentation_seeds_val.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
