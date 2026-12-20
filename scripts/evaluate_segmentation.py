import csv
from pathlib import Path
from collections import Counter
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.vision.preprocess import resize_anh

from backend.vision.segmentation import (
    phan_nguong_otsu,
    phan_doan_hsv,
    phan_doan_lab,
    lam_sach_mask,
    lay_vung_lon_nhat
)

from backend.vision.metrics import tinh_iou, tinh_dice


def doc_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def doc_du_lieu(mau):
    with Image.open(mau["anh"]) as f:
        rgb = ImageOps.exif_transpose(f).convert("RGB")
        img = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)

    gt = cv2.imread(mau["mask"], cv2.IMREAD_GRAYSCALE)

    if gt is None or img.shape[:2] != gt.shape:
        raise ValueError(f"Anh va mask khong khop: {mau['id_anh']}")

    img = resize_anh(img, 640)
    h, w = img.shape[:2]

    gt = cv2.resize(
        gt, (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    gt = np.where(gt > 0, 255, 0).astype(np.uint8)

    if not np.any(gt):
        raise ValueError(f"Mask rong: {mau['id_anh']}")

    return img, gt


def otsu_xam(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = phan_nguong_otsu(gray)
    return mask


def hsv_hinh_thai(img):
    return lam_sach_mask(phan_doan_hsv(img))


def lab_hinh_thai(img):
    return lam_sach_mask(phan_doan_lab(img))


pp = {
    "M01": otsu_xam,
    "M02": phan_doan_hsv,
    "M03": phan_doan_lab,
    "M04": hsv_hinh_thai,
    "M05": lab_hinh_thai,
    "M04_L": lambda img: lay_vung_lon_nhat(hsv_hinh_thai(img)),
    "M05_L": lambda img: lay_vung_lon_nhat(lab_hinh_thai(img))
}

ds_anh = doc_csv("data/splits/laboro_images.csv")
ds_qua = doc_csv("data/splits/laboro_objects.csv")

so_qua = Counter(
    (a["split"], a["id_anh"]) for a in ds_qua
)

ds = [a for a in ds_anh if a["split"] == "val"]

ket_qua = []

for i, mau in enumerate(ds, 1):
    img, gt = doc_du_lieu(mau)

    sl = so_qua[(mau["split"], mau["id_anh"])]

    for ten, ham in pp.items():
        start = perf_counter()

        mask = ham(img)

        tg = perf_counter() - start

        ket_qua.append({
            "id_anh": mau["id_anh"],
            "so_qua": sl,
            "phuong_phap": ten,
            "iou": tinh_iou(mask, gt),
            "dice": tinh_dice(mask, gt),
            "time_ms": tg * 1000
        })

    print(f"[{i}/{len(ds)}] {mau['id_anh']} - {sl} qua")


out_dir = Path("reports/generated")
out_dir.mkdir(parents=True, exist_ok=True)

with (out_dir / "segmentation_val.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=[
        "id_anh", "so_qua", "phuong_phap",
        "iou", "dice", "time_ms"
    ])

    writer.writeheader()
    writer.writerows(ket_qua)


nhom = {
    "Tat ca": lambda a: True,
    "Mot qua": lambda a: a["so_qua"] == 1,
    "Nhieu qua": lambda a: a["so_qua"] > 1
}

for ten_nhom, dk in nhom.items():
    print(f"\n=== {ten_nhom.upper()} ===")

    print(f"{'PP':<10} {'N':>5} {'IoU':>10} "
          f"{'Dice':>10} {'ms':>10}")

    for ten in pp:
        kq = [
            a for a in ket_qua
            if a["phuong_phap"] == ten and dk(a)
        ]

        if not kq:
            continue

        iou = np.mean([a["iou"] for a in kq])
        dice = np.mean([a["dice"] for a in kq])
        tg = np.mean([a["time_ms"] for a in kq])

        print(f"{ten:<10} {len(kq):>5} "
              f"{iou:>10.4f} {dice:>10.4f} {tg:>10.2f}")

print("\nDa luu segmentation_val.csv")