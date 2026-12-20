from pathlib import Path
from PIL import Image, ImageOps
import cv2
import numpy as np
import csv

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw"
splits = goc / "data/splits"


def doc_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def phash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("L").resize(
            (32, 32), Image.Resampling.LANCZOS
        )
        anh = np.array(img, dtype=np.float32)

    dct = cv2.dct(anh)
    vung = dct[:8, :8].flatten()

    nguong = np.median(vung[1:])
    bits = vung > nguong
    bits[0] = False

    ma = 0
    for bit in bits:
        ma = (ma << 1) | int(bit)

    return ma


manifest = doc_csv(splits / "manifest.csv")
review = doc_csv(splits / "quality_review.csv")

mot_trai = {
    a["duong_dan"] for a in review
    if a["so_trai"] == "1"
}

quality = [
    a for a in manifest
    if a["bai_toan"] == "quality_grading"
    and a["trang_thai"] == "cho_kiem_tra"
    and a["duong_dan"] in mot_trai
]

fruits = [
    a for a in manifest
    if a["bai_toan"] == "tomato_fruits"
    and a["trang_thai"] == "ung_vien"
]

nguong = 6

for ten, ds in [
    ("quality", quality),
    ("fruits", fruits)
]:
    print(f"\n===== {ten.upper()} =====")
    print("So anh:", len(ds))

    hashes = [
        phash(raw / a["duong_dan"]) for a in ds
    ]

    cap = []

    for i in range(len(ds)):
        for j in range(i + 1, len(ds)):
            d = (hashes[i] ^ hashes[j]).bit_count()

            if d <= nguong:
                cap.append([
                    ds[i]["duong_dan"],
                    ds[j]["duong_dan"],
                    ds[i]["nhan"],
                    ds[j]["nhan"],
                    d
                ])

    cap.sort(key=lambda a: a[-1])

    with (splits / f"{ten}_near_duplicates.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "anh_1", "anh_2", "nhan_1",
            "nhan_2", "khoang_cach"
        ])
        writer.writerows(cap)

    print("So cap gan trung:", len(cap))
    print("So cap khac nhan:", sum(
        a[2] != a[3] for a in cap
    ))