from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageOps
import numpy as np
import cv2
import csv

goc = Path(__file__).resolve().parents[1]
splits = goc / "data/splits"


def doc_csv(ten):
    with (splits / ten).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def phash(anh):
    anh = anh.convert("L").resize(
        (32, 32), Image.Resampling.LANCZOS
    )

    dct = cv2.dct(np.array(anh, dtype=np.float32))
    vung = dct[:8, :8].flatten()

    bits = vung > np.median(vung[1:])
    bits[0] = False

    ma = 0
    for bit in bits:
        ma = (ma << 1) | int(bit)

    return ma


ds_anh = doc_csv("laboro_images.csv")
ds_qua = doc_csv("laboro_objects.csv")

manifest = {
    a["duong_dan"]: a
    for a in doc_csv("manifest.csv")
}

anh_goc = {a["id_anh"]: a for a in ds_anh}
loi = []
hashes = []
sha = defaultdict(set)

assert len(ds_anh) == len(anh_goc) == 804
assert len(ds_qua) == 9777

# Kiem tra anh goc va mask
for a in ds_anh:
    with Image.open(goc / a["anh"]) as img:
        img = ImageOps.exif_transpose(img)

        with Image.open(goc / a["mask"]) as mask:
            if img.size != mask.size:
                loi.append(a["anh"])

        hashes.append(phash(img))

    path = Path(a["anh"]).relative_to("data/raw").as_posix()
    sha[manifest[path]["sha256"]].add(a["split"])

# Kiem tra anh tung qua
for a in ds_qua:
    if a["split"] != anh_goc[a["id_anh"]]["split"]:
        loi.append(a["anh"])

    with Image.open(goc / a["anh"]) as img:
        with Image.open(goc / a["mask"]) as mask:
            if img.size != mask.size or not mask.getbbox():
                loi.append(a["anh"])

# Kiem tra gan trung giua cac tap
gan_trung = []

for i, a in enumerate(ds_anh):
    for j in range(i + 1, len(ds_anh)):
        b = ds_anh[j]

        if a["split"] == b["split"]:
            continue

        d = (hashes[i] ^ hashes[j]).bit_count()

        if d <= 6:
            gan_trung.append([
                a["anh"], b["anh"],
                a["split"], b["split"], d
            ])

with (splits / "laboro_cross_split_review.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "anh_1", "anh_2",
        "split_1", "split_2", "khoang_cach"
    ])
    writer.writerows(gan_trung)

print("===== KIEM TRA LABORO =====")
print("So anh goc:", len(ds_anh))
print("So doi tuong:", len(ds_qua))
print("Phan chia anh:", dict(Counter(
    a["split"] for a in ds_anh
)))
print("Phan chia qua:", dict(Counter(
    a["split"] for a in ds_qua
)))
print("So loi:", len(loi))
print("Trung SHA-256 khac tap:", sum(
    len(v) > 1 for v in sha.values()
))
print("Cap nghi ngo gan trung khac tap:", len(gan_trung))

for p in loi[:10]:
    print("Loi:", p)