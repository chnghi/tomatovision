from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import csv
import random

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw"
splits = goc / "data/splits"
out = goc / "outputs"
out.mkdir(exist_ok=True)

random.seed(42)

for ten in ["quality", "fruits"]:
    with (splits / f"{ten}_near_duplicates.csv").open(
        encoding="utf-8-sig"
    ) as f:
        ds = list(csv.DictReader(f))

    mau = []

    # Lay mau theo tung muc khoang cach
    for d in range(7):
        cap = [
            a for a in ds
            if int(a["khoang_cach"]) == d
        ]
        mau.extend(random.sample(cap, min(3, len(cap))))

    fig, axes = plt.subplots(
        len(mau), 2,
        figsize=(8, len(mau) * 2.5),
        squeeze=False
    )

    for i, a in enumerate(mau):
        for j in range(2):
            k = j + 1
            path = raw / a[f"anh_{k}"]

            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                img.thumbnail((400, 400))
                axes[i, j].imshow(img.convert("RGB"))

            axes[i, j].set_title(
                f"{a[f'nhan_{k}']} | "
                f"d={a['khoang_cach']}"
            )
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.savefig(out / f"{ten}_duplicates.jpg", dpi=120)
    plt.close()

    print(f"Da luu {ten}_duplicates.jpg")