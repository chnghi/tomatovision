from pathlib import Path
from PIL import Image, ImageOps
import cv2
import numpy as np
import csv

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw"
splits = goc / "data/splits"

out = splits / "quality_cross_split_checked.csv"


def doc_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


ds = doc_csv(splits / "quality_cross_split_review.csv")
da_duyet = set()

if out.exists():
    for a in doc_csv(out):
        da_duyet.add(tuple(sorted([
            a["anh_1"], a["anh_2"]
        ])))


def doc_anh(path):
    with Image.open(raw / path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((580, 450))
        return cv2.cvtColor(
            np.array(img), cv2.COLOR_RGB2BGR
        )


def hien_thi(a):
    khung = np.full((540, 1200, 3), 240, dtype=np.uint8)

    for i in [1, 2]:
        anh = doc_anh(a[f"anh_{i}"])
        h, w = anh.shape[:2]

        x = (i - 1) * 600 + (600 - w) // 2
        y = 40 + (450 - h) // 2

        khung[y:y+h, x:x+w] = anh

        text = f"{a[f'nhan_{i}']} - {a[f'split_{i}']}"

        cv2.putText(
            khung, text, ((i - 1) * 600 + 20, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 0), 2
        )

    cv2.putText(
        khung,
        "1: Lien quan | 2: Khac nhau | 0: Khong ro | Q: Thoat",
        (20, 525),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 0, 0), 2
    )

    cv2.imshow("Review Cross Split", khung)


moi = not out.exists()

with out.open("a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "anh_1", "anh_2", "ket_qua"
    ])

    if moi:
        writer.writeheader()

    for a in ds:
        cap = tuple(sorted([a["anh_1"], a["anh_2"]]))

        if cap in da_duyet:
            continue

        print("\nAnh 1:", a["anh_1"])
        print("Anh 2:", a["anh_2"])
        print("Hamming:", a["khoang_cach"])

        hien_thi(a)

        while True:
            phim = cv2.waitKey(0) & 0xFF

            if phim in [ord("1"), ord("2"), ord("0"),
                        ord("q"), 27]:
                break

        if phim in [ord("q"), 27]:
            break

        writer.writerow({
            "anh_1": a["anh_1"],
            "anh_2": a["anh_2"],
            "ket_qua": chr(phim)
        })

        f.flush()
        da_duyet.add(cap)

        print(f"Da duyet: {len(da_duyet)}/{len(ds)}")

cv2.destroyAllWindows()
print("Da luu ket qua")