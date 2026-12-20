"""Thử các biến thể HYBRID_OR_GC trên tập Validation Laboro (không dùng Test để chọn).

Mỗi biến thể chỉ đổi một yếu tố so với cấu hình chốt (max_dim=140, iters=2).
Dùng 1/3 số crop Validation (mỗi crop thứ 3) để chạy nhanh.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.metrics import sai_so_dien_tich, tinh_boundary_f1, tinh_dice, tinh_iou

GOC = Path(__file__).resolve().parents[1]


def hull(m: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cs:
        cv2.fillPoly(out, [cv2.convexHull(np.vstack(cs))], 255)
    return out


def mo(m: np.ndarray, r: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, k)


def co(m: np.ndarray, r: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(m, k)


BASE = lambda im: phan_doan_hybrid_or_grabcut(im)  # noqa: E731
BIEN_THE = {
    "BASE(140,2)": BASE,
    "dim200": lambda im: phan_doan_hybrid_or_grabcut(im, max_dim=200),
    "dim280": lambda im: phan_doan_hybrid_or_grabcut(im, max_dim=280),
    "iters5": lambda im: phan_doan_hybrid_or_grabcut(im, iters=5),
    "base+hull": lambda im: hull(BASE(im)),
    "base+open3": lambda im: mo(BASE(im), 3),
    "base+erode1": lambda im: co(BASE(im), 1),
    "base+erode2": lambda im: co(BASE(im), 2),
}


def main() -> None:
    df = pd.read_csv(GOC / "data/splits/laboro_objects.csv")
    df = df[df["split"] == "val"].iloc[::3]
    kq = []
    for r in df.itertuples(index=False):
        im = cv2.imread(str(GOC / r.anh))
        gt = cv2.imread(str(GOC / r.mask), cv2.IMREAD_GRAYSCALE)
        for ten, f in BIEN_THE.items():
            t0 = perf_counter()
            p = f(im)
            ms = (perf_counter() - t0) * 1000
            kq.append({"bien_the": ten, "iou": tinh_iou(p, gt), "dice": tinh_dice(p, gt),
                       "bf1": tinh_boundary_f1(p, gt, 2), "area_err": sai_so_dien_tich(p, gt), "ms": ms})
    t = pd.DataFrame(kq).groupby("bien_the", sort=False).mean().round(4)
    print(f"N={len(df)} crop Validation\n", t.to_string())
    out = ["# Thử cải tiến phân đoạn (Validation, mỗi crop thứ 3)", "", f"N = {len(df)} crop.", "", "```", t.to_string(), "```"]
    (GOC / "reports/segmentation_variants_val.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
