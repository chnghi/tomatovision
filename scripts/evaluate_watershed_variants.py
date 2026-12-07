
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.vision.segmentation import (
    phan_doan_watershed,
    phan_doan_hsv,
    lam_sach_mask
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


configs = [
    ("WS_BGR_6_2", "bgr", 6, 2),
    ("WS_LAB_6_2", "lab", 6, 2),
    ("WS_GL_6_2", "gradient_l", 6, 2),
    ("WS_GLAB_6_2", "gradient_lab", 6, 2),
    ("WS_GL_8_2", "gradient_l", 8, 2),
    ("WS_GLAB_8_2", "gradient_lab", 8, 2)
]

ket_qua = []

for i, mau in enumerate(ds, 1):
    img = cv2.imread(mau["anh"])
    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if img is None or gt is None:
        raise ValueError(mau["anh"])

    if img.shape[:2] != gt.shape or not np.any(gt):
        raise ValueError("Anh va mask khong hop le")

    full = np.full_like(gt, 255)

    start = perf_counter()

    m04 = lam_sach_mask(phan_doan_hsv(img))

    m04_time = (perf_counter() - start) * 1000

    ds_pp = [
        ("FULL", full, 0.0),
        ("M04", m04, m04_time)
    ]

    for ten, mode, fg, bg in configs:
        start = perf_counter()

        mask = phan_doan_watershed(
            img,
            fg_pct=fg,
            bg_pct=bg,
            image_mode=mode
        )

        elapsed = (perf_counter() - start) * 1000

        ds_pp.append((ten, mask, elapsed))

    for ten, mask, elapsed in ds_pp:
        ket_qua.append({
            "id_anh": mau["id_anh"],
            "nhan": mau["nhan"],
            "phuong_phap": ten,
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "time_ms": elapsed
        })

    if i % 100 == 0 or i == len(ds):
        print(f"[{i}/{len(ds)}]")


out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "watershed_variants_val.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id_anh", "nhan", "phuong_phap",
            "iou", "dice", "time_ms"
        ]
    )
    writer.writeheader()
    writer.writerows(ket_qua)


methods = ["FULL", "M04"] + [
    c[0] for c in configs
]

groups = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

for group, condition in groups.items():
    print(f"\n=== {group} ===")
    print(f"{'PP':<15} {'N':>6} {'IoU':>10} {'Dice':>10} {'ms':>10}")

    for method in methods:
        rows = [
            a for a in ket_qua
            if a["phuong_phap"] == method and condition(a)
        ]

        if not rows:
            continue

        print(
            f"{method:<15} {len(rows):>6} "
            f"{np.mean([a['iou'] for a in rows]):>10.4f} "
            f"{np.mean([a['dice'] for a in rows]):>10.4f} "
            f"{np.mean([a['time_ms'] for a in rows]):>10.2f}"
        )

print("\nDa luu watershed_variants_val.csv")
