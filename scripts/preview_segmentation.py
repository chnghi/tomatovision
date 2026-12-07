import csv
import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from backend.vision.preprocess import resize_anh
from backend.vision.segmentation import (
    phan_doan_hsv,
    phan_doan_lab,
    lam_sach_mask
)
from backend.vision.metrics import tinh_iou


with open(
    "data/splits/laboro_images.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]

random.seed(42)
ds = random.sample(ds, 6)

fig, ax = plt.subplots(
    6, 6, figsize=(15, 15),
    constrained_layout=True
)

for i, mau in enumerate(ds):
    with Image.open(mau["anh"]) as f:
        rgb = ImageOps.exif_transpose(f).convert("RGB")
        img = cv2.cvtColor(
            np.array(rgb), cv2.COLOR_RGB2BGR
        )

    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if gt is None or img.shape[:2] != gt.shape:
        raise ValueError(mau["id_anh"])

    img = resize_anh(img, 640)
    h, w = img.shape[:2]

    gt = cv2.resize(
        gt, (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    hsv = phan_doan_hsv(img)
    lab = phan_doan_lab(img)

    m04 = lam_sach_mask(hsv)
    m05 = lam_sach_mask(lab)

    ds_hien_thi = [
        ("Anh goc", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
        ("Ground Truth", gt),
        (f"HSV: {tinh_iou(hsv, gt):.2f}", hsv),
        (f"LAB: {tinh_iou(lab, gt):.2f}", lab),
        (f"M04: {tinh_iou(m04, gt):.2f}", m04),
        (f"M05: {tinh_iou(m05, gt):.2f}", m05)
    ]

    for j, (title, anh) in enumerate(ds_hien_thi):
        ax[i, j].imshow(
            anh, cmap="gray", vmin=0, vmax=255
        )
        ax[i, j].set_title(title)
        ax[i, j].axis("off")

out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

plt.savefig(
    out / "preview_segmentation.png",
    dpi=200
)

plt.show()