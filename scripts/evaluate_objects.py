import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.vision.preprocess import doc_anh

from backend.vision.segmentation import (
    phan_doan_hsv,
    phan_doan_lab,
    lam_sach_mask,
    phan_doan_ca_chua
)

from backend.vision.metrics import tinh_iou, tinh_dice


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]


pp = {
    "FULL": lambda img: np.full(
        img.shape[:2], 255, dtype=np.uint8
    ),
    "M02": phan_doan_hsv,
    "M03": phan_doan_lab,
    "M04": lambda img: lam_sach_mask(phan_doan_hsv(img)),
    "M05": lambda img: lam_sach_mask(phan_doan_lab(img)),
    "M04_L": lambda img: phan_doan_ca_chua(img, "hsv"),
    "M05_L": lambda img: phan_doan_ca_chua(img, "lab")
}

ket_qua = []

for i, mau in enumerate(ds, 1):
    img = doc_anh(mau["anh"])
    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if gt is None or img.shape[:2] != gt.shape:
        raise ValueError(mau["anh"])

    if not np.any(gt):
        raise ValueError("Mask rong: " + mau["mask"])

    for ten, ham in pp.items():
        start = perf_counter()
        mask = ham(img)
        tg = perf_counter() - start

        ket_qua.append({
            "id_anh": mau["id_anh"],
            "anh": mau["anh"],
            "nhan": mau["nhan"],
            "phuong_phap": ten,
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "time_ms": tg * 1000
        })

    if i % 100 == 0 or i == len(ds):
        print(f"[{i}/{len(ds)}]")


out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "objects_val.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(ket_qua[0].keys())
    )

    writer.writeheader()
    writer.writerows(ket_qua)


for nhan in ["all", "unripe", "semi_ripe", "ripe"]:
    print(f"\n=== {nhan.upper()} ===")

    print(f"{'PP':<10} {'N':>5} {'IoU':>10} "
          f"{'Dice':>10} {'ms':>10}")

    for ten in pp:
        kq = [
            a for a in ket_qua
            if a["phuong_phap"] == ten
            and (nhan == "all" or a["nhan"] == nhan)
        ]

        if not kq:
            continue

        iou = np.mean([a["iou"] for a in kq])
        dice = np.mean([a["dice"] for a in kq])
        tg = np.mean([a["time_ms"] for a in kq])

        print(f"{ten:<10} {len(kq):>5} "
              f"{iou:>10.4f} {dice:>10.4f} {tg:>10.2f}")

print("\nDa luu objects_val.csv")