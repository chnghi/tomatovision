
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from backend.vision.segmentation import (
    phan_doan_hsv,
    lam_sach_mask,
    phan_doan_watershed
)

from backend.vision.metrics import tinh_iou


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]


with open(
    "reports/generated/watershed_val.csv",
    encoding="utf-8-sig"
) as f:
    results = list(csv.DictReader(f))


ws_rows = [
    a for a in results
    if a["phuong_phap"] == "WS_6_2"
]

if len(ds) != len(ws_rows):
    raise ValueError("So luong du lieu khong khop")


# Ghép theo thu tu ghi CSV, kiem tra khoa
samples = []

for mau, kq in zip(ds, ws_rows):
    if (
        mau["id_anh"] != kq["id_anh"]
        or mau["nhan"] != kq["nhan"]
    ):
        raise ValueError("Thu tu du lieu khong khop")

    samples.append((mau, kq))


# Chon anh tot nhat, trung vi, kem nhat
selected = []

for nhan in ["unripe", "semi_ripe", "ripe"]:
    group = [
        a for a in samples
        if a[0]["nhan"] == nhan
    ]

    group.sort(key=lambda a: float(a[1]["iou"]))

    selected.extend([
        group[0],
        group[len(group) // 2],
        group[-1]
    ])


fig, axes = plt.subplots(
    len(selected), 6,
    figsize=(16, 24),
    squeeze=False
)

for i, (mau, kq) in enumerate(selected):

    img = cv2.imread(mau["anh"])
    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if img is None or gt is None:
        raise ValueError(mau["anh"])

    full = np.full_like(gt, 255)

    m04 = lam_sach_mask(
        phan_doan_hsv(img)
    )

    ws = phan_doan_watershed(
        img, fg_pct=6, bg_pct=2
    )

    # Overlay: xanh la = GT, do = WS
    overlay = cv2.cvtColor(
        img, cv2.COLOR_BGR2RGB
    )

    c_gt, _ = cv2.findContours(
        gt, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    c_ws, _ = cv2.findContours(
        ws, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay, c_gt, -1, (0, 255, 0), 1
    )

    cv2.drawContours(
        overlay, c_ws, -1, (255, 0, 0), 1
    )

    views = [
        ("Anh goc", cv2.cvtColor(
            img, cv2.COLOR_BGR2RGB
        )),
        ("Ground Truth", gt),
        (f"FULL: {tinh_iou(full, gt):.3f}", full),
        (f"M04: {tinh_iou(m04, gt):.3f}", m04),
        (f"WS_6_2: {tinh_iou(ws, gt):.3f}", ws),
        ("Overlay: GT xanh, WS do", overlay)
    ]

    for j, (title, image) in enumerate(views):
        axes[i, j].imshow(
            image,
            cmap="gray" if image.ndim == 2 else None,
            vmin=0 if image.ndim == 2 else None,
            vmax=255 if image.ndim == 2 else None
        )

        if i == 0:
            axes[i, j].set_title(title, fontsize=10)

        axes[i, j].axis("off")

    axes[i, 0].set_ylabel(
        f"{mau['nhan']}\n"
        f"WS IoU={float(kq['iou']):.3f}",
        fontsize=10
    )


plt.tight_layout()

out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

plt.savefig(
    out / "preview_watershed.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
