
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.vision.segmentation import (
    phan_vung_moc_lab,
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


nguong = [
    15, 20, 25, 30, 35, 40,
    45, 50, 60, 70, 80, 100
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
        raise ValueError("Anh va mask khong cung kich thuoc")

    if not np.any(gt):
        raise ValueError("Ground Truth rong")

    h, w = img.shape[:2]

    # Kiem tra Seed Point
    x, y = w // 2, h // 2
    seed_ok = int(gt[y, x] > 0)

    # Baseline FULL
    full = np.full_like(gt, 255)

    ket_qua.append({
        "id_anh": mau["id_anh"],
        "nhan": mau["nhan"],
        "seed_ok": seed_ok,
        "phuong_phap": "FULL",
        "iou": tinh_iou(full, gt),
        "dice": tinh_dice(full, gt),
        "time_ms": 0
    })

    # Baseline M04
    start = perf_counter()

    m04 = lam_sach_mask(
        phan_doan_hsv(img)
    )

    tg = (perf_counter() - start) * 1000

    ket_qua.append({
        "id_anh": mau["id_anh"],
        "nhan": mau["nhan"],
        "seed_ok": seed_ok,
        "phuong_phap": "M04",
        "iou": tinh_iou(m04, gt),
        "dice": tinh_dice(m04, gt),
        "time_ms": tg
    })

    # Region Growing voi cac nguong
    for T in nguong:
        start = perf_counter()

        mask = phan_vung_moc_lab(img, T=T)

        tg = (perf_counter() - start) * 1000

        ket_qua.append({
            "id_anh": mau["id_anh"],
            "nhan": mau["nhan"],
            "seed_ok": seed_ok,
            "phuong_phap": f"RG_LAB_{T}",
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "time_ms": tg
        })

    if i % 100 == 0 or i == len(ds):
        print(f"[{i}/{len(ds)}]")


# Luu ket qua
out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "region_growing_val.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id_anh", "nhan", "seed_ok",
            "phuong_phap", "iou", "dice", "time_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(ket_qua)


# Tong hop ket qua
nhom = {
    "ALL": lambda a: True,
    "SEED_HIT": lambda a: a["seed_ok"] == 1,
    "SEED_MISS": lambda a: a["seed_ok"] == 0
}

phuong_phap = [
    "FULL", "M04"
] + [f"RG_LAB_{T}" for T in nguong]


for ten_nhom, dieu_kien in nhom.items():
    print(f"\n=== {ten_nhom} ===")

    print(
        f"{'PP':<12} {'N':>6} "
        f"{'IoU':>10} {'Dice':>10} {'ms':>10}"
    )

    for ten in phuong_phap:
        kq = [
            a for a in ket_qua
            if a["phuong_phap"] == ten
            and dieu_kien(a)
        ]

        if not kq:
            continue

        iou = np.mean([a["iou"] for a in kq])
        dice = np.mean([a["dice"] for a in kq])
        tg = np.mean([a["time_ms"] for a in kq])

        print(
            f"{ten:<12} {len(kq):>6} "
            f"{iou:>10.4f} {dice:>10.4f} {tg:>10.2f}"
        )


# Ty le Seed Point theo nhan
print("\n=== SEED POINT ===")

for nhan in ["unripe", "semi_ripe", "ripe"]:
    mau = [a for a in ds if a["nhan"] == nhan]

    hit = sum(
        1 for a in ket_qua
        if a["nhan"] == nhan
        and a["phuong_phap"] == "FULL"
        and a["seed_ok"] == 1
    )

    print(
        f"{nhan}: {hit}/{len(mau)} "
        f"({hit / len(mau) * 100:.2f}%)"
    )


print("\nDa luu region_growing_val.csv")
