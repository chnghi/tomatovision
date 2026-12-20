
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

from backend.vision.metrics import (
    tinh_iou, tinh_dice
)


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]


cau_hinh = [
    ("WS_4_2", 4, 2),
    ("WS_6_2", 6, 2),
    ("WS_4_3", 4, 3),
    ("WS_6_3", 6, 3)
]

ket_qua = []


for i, mau in enumerate(ds, 1):
    img = cv2.imread(mau["anh"])
    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if img is None or gt is None:
        raise ValueError("Khong doc duoc anh hoac mask")

    if img.shape[:2] != gt.shape:
        raise ValueError("Anh va mask khong khop")

    if not np.any(gt):
        raise ValueError("Ground Truth rong")

    # FULL baseline
    full = np.full_like(gt, 255)

    ket_qua.append({
        "id_anh": mau["id_anh"],
        "nhan": mau["nhan"],
        "phuong_phap": "FULL",
        "iou": tinh_iou(full, gt),
        "dice": tinh_dice(full, gt),
        "time_ms": 0
    })

    # M04 baseline
    start = perf_counter()

    m04 = lam_sach_mask(
        phan_doan_hsv(img)
    )

    tg = (perf_counter() - start) * 1000

    ket_qua.append({
        "id_anh": mau["id_anh"],
        "nhan": mau["nhan"],
        "phuong_phap": "M04",
        "iou": tinh_iou(m04, gt),
        "dice": tinh_dice(m04, gt),
        "time_ms": tg
    })

    # Watershed
    for ten, fg, bg in cau_hinh:
        start = perf_counter()

        mask = phan_doan_watershed(
            img,
            fg_pct=fg,
            bg_pct=bg
        )

        tg = (perf_counter() - start) * 1000

        ket_qua.append({
            "id_anh": mau["id_anh"],
            "nhan": mau["nhan"],
            "phuong_phap": ten,
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "time_ms": tg
        })

    if i % 100 == 0 or i == len(ds):
        print(f"[{i}/{len(ds)}]")


out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "watershed_val.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id_anh", "nhan",
            "phuong_phap", "iou",
            "dice", "time_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(ket_qua)


nhom = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

phuong_phap = [
    "FULL", "M04",
    "WS_4_2", "WS_6_2",
    "WS_4_3", "WS_6_3"
]


for ten_nhom, dk in nhom.items():
    print(f"\n=== {ten_nhom} ===")

    print(
        f"{'PP':<10} {'N':>6} "
        f"{'IoU':>10} {'Dice':>10} {'ms':>10}"
    )

    for ten in phuong_phap:
        kq = [
            a for a in ket_qua
            if a["phuong_phap"] == ten and dk(a)
        ]

        if not kq:
            continue

        iou = np.mean([a["iou"] for a in kq])
        dice = np.mean([a["dice"] for a in kq])
        tg = np.mean([a["time_ms"] for a in kq])

        print(
            f"{ten:<10} {len(kq):>6} "
            f"{iou:>10.4f} {dice:>10.4f} {tg:>10.2f}"
        )


print("\nDa luu watershed_val.csv")
