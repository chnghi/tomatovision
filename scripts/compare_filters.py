from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt

from backend.vision.preprocess import (
    doc_anh, resize_anh, loc_anh_mau,
    loc_tb, loc_gauss, loc_trung_vi
)

root = Path("data/raw/tomato_fruits/Three Classes")
nhan = ["Ripe", "Unripe", "Reject"]

fig, ax = plt.subplots(3, 4, figsize=(12, 9))

for i, ten in enumerate(nhan):
    files = sorted(
        p for p in (root / ten).rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    img = resize_anh(doc_anh(files[0]), 320)

    bo_loc = [
        ("Mean", loc_tb),
        ("Gaussian", loc_gauss),
        ("Median", loc_trung_vi)
    ]

    ds = [("Anh goc", img)]

    for ten_loc, ham in bo_loc:
        start = perf_counter()
        out = loc_anh_mau(img, ham)
        tg = perf_counter() - start

        print(f"{ten} - {ten_loc}: {tg:.3f}s")
        ds.append((ten_loc, out))

    for j, (title, anh) in enumerate(ds):
        ax[i, j].imshow(cv2.cvtColor(anh, cv2.COLOR_BGR2RGB))
        ax[i, j].set_title(f"{ten} - {title}")
        ax[i, j].axis("off")

plt.tight_layout()

out_dir = Path("reports/generated")
out_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(out_dir / "compare_filters.png", dpi=200)
plt.show()