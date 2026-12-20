
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.vision.segmentation import (
    phan_doan_watershed,
    phan_doan_watershed_dt,
    phan_doan_hsv,
    lam_sach_mask
)

from backend.vision.metrics import (
    tinh_iou,
    tinh_dice
)


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]


configs = [
    ("DT_HSV_30", "hsv", 0.30),
    ("DT_HSV_40", "hsv", 0.40),
    ("DT_HSV_50", "hsv", 0.50),
    ("DT_LAB_30", "lab", 0.30),
    ("DT_LAB_40", "lab", 0.40),
    ("DT_LAB_50", "lab", 0.50)
]


ket_qua = []


for i, mau in enumerate(ds, 1):

    img = cv2.imread(mau["anh"])

    gt = cv2.imread(
        mau["mask"],
        cv2.IMREAD_GRAYSCALE
    )

    if img is None or gt is None:
        raise ValueError(
            "Khong doc duoc: " + mau["id_anh"]
        )

    if img.shape[:2] != gt.shape:
        raise ValueError(
            "Anh va mask khong khop: " + mau["id_anh"]
        )

    if not np.any(gt):
        raise ValueError("Ground Truth rong")

    # Baseline FULL
    full = np.full_like(gt, 255)

    # Baseline M04
    start = perf_counter()

    m04 = lam_sach_mask(
        phan_doan_hsv(img)
    )

    time_m04 = (perf_counter() - start) * 1000

    # Watershed BGR
    start = perf_counter()

    ws_bgr = phan_doan_watershed(
        img,
        fg_pct=6,
        bg_pct=2,
        image_mode="bgr"
    )

    time_bgr = (perf_counter() - start) * 1000

    # Watershed LAB
    start = perf_counter()

    ws_lab = phan_doan_watershed(
        img,
        fg_pct=6,
        bg_pct=2,
        image_mode="lab"
    )

    time_lab = (perf_counter() - start) * 1000

    ds_pp = [
        ("FULL", full, 0.0),
        ("M04", m04, time_m04),
        ("WS_BGR_6_2", ws_bgr, time_bgr),
        ("WS_LAB_6_2", ws_lab, time_lab)
    ]

    # Distance Transform Watershed
    for ten, source, ratio in configs:

        start = perf_counter()

        mask = phan_doan_watershed_dt(
            img,
            source=source,
            dist_ratio=ratio,
            kernel_size=3
        )

        elapsed = (perf_counter() - start) * 1000

        ds_pp.append(
            (ten, mask, elapsed)
        )

    # Tinh metric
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


# Luu CSV
out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "distance_watershed_val.csv").open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id_anh",
            "nhan",
            "phuong_phap",
            "iou",
            "dice",
            "time_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(ket_qua)


# Tong hop ket qua
groups = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

methods = [
    "FULL",
    "M04",
    "WS_BGR_6_2",
    "WS_LAB_6_2"
] + [a[0] for a in configs]


for group, condition in groups.items():

    print(f"\n=== {group} ===")

    print(
        f"{'PP':<16} {'N':>6} "
        f"{'IoU':>10} {'Dice':>10} {'ms':>10}"
    )

    for method in methods:

        rows = [
            a for a in ket_qua
            if a["phuong_phap"] == method
            and condition(a)
        ]

        if not rows:
            continue

        iou = np.mean([
            a["iou"] for a in rows
        ])

        dice = np.mean([
            a["dice"] for a in rows
        ])

        elapsed = np.mean([
            a["time_ms"] for a in rows
        ])

        print(
            f"{method:<16} {len(rows):>6} "
            f"{iou:>10.4f} "
            f"{dice:>10.4f} "
            f"{elapsed:>10.2f}"
        )


print("\nDa luu distance_watershed_val.csv")
