
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.vision.segmentation import (
    phan_doan_hsv,
    lam_sach_mask,
    phan_doan_watershed
)

from backend.vision.metrics import (
    tinh_iou,
    tinh_dice,
    tinh_boundary_f1,
    sai_so_dien_tich
)


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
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

    # M04
    start = perf_counter()
    m04 = lam_sach_mask(phan_doan_hsv(img))
    time_m04 = (perf_counter() - start) * 1000

    # WS_BGR
    start = perf_counter()
    ws = phan_doan_watershed(
        img, 6, 2, "bgr"
    )
    time_ws = (perf_counter() - start) * 1000

    # Hybrid
    start = perf_counter()

    intersection = cv2.bitwise_and(m04, ws)
    union = cv2.bitwise_or(m04, ws)

    time_hybrid = (perf_counter() - start) * 1000

    methods = {
        "FULL": (
            np.full_like(gt, 255), 0.0
        ),
        "M04": (m04, time_m04),
        "WS_BGR": (ws, time_ws),
        "HYBRID_AND": (intersection, time_hybrid),
        "HYBRID_OR": (union, time_hybrid)
    }

    for ten, (mask, elapsed) in methods.items():

        ket_qua.append({
            "id_anh": mau["id_anh"],
            "object_image": mau["anh"],
            "nhan": mau["nhan"],
            "phuong_phap": ten,
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "boundary_f1": tinh_boundary_f1(mask, gt, 2),
            "area_error": sai_so_dien_tich(mask, gt),
            "time_ms": elapsed
        })

    if i % 100 == 0 or i == len(ds):
        print(f"[{i}/{len(ds)}]")


out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "hybrid_val.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id_anh", "object_image", "nhan",
            "phuong_phap", "iou", "dice",
            "boundary_f1", "area_error", "time_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(ket_qua)


groups = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

methods = [
    "FULL", "M04", "WS_BGR",
    "HYBRID_AND", "HYBRID_OR"
]

for group, condition in groups.items():

    print(f"\n=== {group} ===")

    print(
        f"{'PP':<14} {'N':>5} "
        f"{'IoU':>8} {'Dice':>8} "
        f"{'BF1':>8} {'AE%':>8}"
    )

    for method in methods:

        rows = [
            a for a in ket_qua
            if a["phuong_phap"] == method
            and condition(a)
        ]

        print(
            f"{method:<14} {len(rows):>5} "
            f"{np.mean([a['iou'] for a in rows]):>8.4f} "
            f"{np.mean([a['dice'] for a in rows]):>8.4f} "
            f"{np.mean([a['boundary_f1'] for a in rows]):>8.4f} "
            f"{np.mean([a['area_error'] for a in rows])*100:>7.2f}%"
        )

print("\nDa luu hybrid_val.csv")
