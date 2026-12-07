
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.vision.segmentation import (
    phan_doan_hsv,
    lam_sach_mask,
    phan_doan_watershed,
    phan_doan_watershed_dt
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


def chay_m04(img):
    return lam_sach_mask(phan_doan_hsv(img))


def chay_ws_bgr(img):
    return phan_doan_watershed(
        img, 6, 2, "bgr"
    )


def chay_ws_lab(img):
    return phan_doan_watershed(
        img, 6, 2, "lab"
    )


def chay_dt_hsv(img):
    return phan_doan_watershed_dt(
        img, source="hsv", dist_ratio=0.30
    )


phuong_phap = {
    "FULL": lambda img: np.full(
        img.shape[:2], 255, dtype=np.uint8
    ),
    "M04": chay_m04,
    "WS_BGR_6_2": chay_ws_bgr,
    "WS_LAB_6_2": chay_ws_lab,
    "DT_HSV_30": chay_dt_hsv
}


ket_qua = []

for i, mau in enumerate(ds, 1):

    img = cv2.imread(mau["anh"])
    gt = cv2.imread(
        mau["mask"],
        cv2.IMREAD_GRAYSCALE
    )

    if img is None or gt is None:
        raise ValueError(
            "Khong doc duoc anh: " + mau["id_anh"]
        )

    if img.shape[:2] != gt.shape:
        raise ValueError(
            "Anh va mask khong khop: " + mau["id_anh"]
        )

    if not np.any(gt):
        raise ValueError("Ground Truth rong")

    gt = np.where(gt > 0, 255, 0).astype(np.uint8)

    for ten, ham in phuong_phap.items():

        start = perf_counter()
        mask = ham(img)
        elapsed = (perf_counter() - start) * 1000

        if mask.shape != gt.shape:
            raise ValueError("Mask dau ra sai kich thuoc")

        mask = np.where(
            mask > 0, 255, 0
        ).astype(np.uint8)

        ket_qua.append({
            "id_anh": mau["id_anh"],
            "object_image": mau["anh"],
            "nhan": mau["nhan"],
            "phuong_phap": ten,
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "boundary_f1": tinh_boundary_f1(
                mask, gt, tolerance=2
            ),
            "area_error": sai_so_dien_tich(mask, gt),
            "time_ms": elapsed
        })

    if i % 100 == 0 or i == len(ds):
        print(f"[{i}/{len(ds)}]")



# Luu ket qua tung anh
out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

csv_path = out / "shape_quality_val.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id_anh",
            "object_image",
            "nhan",
            "phuong_phap",
            "iou",
            "dice",
            "boundary_f1",
            "area_error",
            "time_ms"
        ]
    )

    # Ghi ten cot
    writer.writeheader()

    # Ghi toan bo ket qua
    writer.writerows(ket_qua)

print(f"\nDa luu {len(ket_qua)} dong vao {csv_path}")



# Tong hop
nhom = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}


for ten_nhom, dieu_kien in nhom.items():

    print(f"\n=== {ten_nhom} ===")

    print(
        f"{'PP':<15} {'N':>5} "
        f"{'IoU':>8} {'Dice':>8} "
        f"{'BF1':>8} {'AE%':>8} {'ms':>8}"
    )

    for ten in phuong_phap:

        rows = [
            a for a in ket_qua
            if a["phuong_phap"] == ten
            and dieu_kien(a)
        ]

        if not rows:
            continue

        iou = np.mean([a["iou"] for a in rows])
        dice = np.mean([a["dice"] for a in rows])
        bf1 = np.mean([a["boundary_f1"] for a in rows])
        ae = np.mean([a["area_error"] for a in rows])
        tg = np.mean([a["time_ms"] for a in rows])

        print(
            f"{ten:<15} {len(rows):>5} "
            f"{iou:>8.4f} {dice:>8.4f} "
            f"{bf1:>8.4f} {ae*100:>7.2f}% "
            f"{tg:>8.2f}"
        )


print("\nDa luu shape_quality_val.csv")
