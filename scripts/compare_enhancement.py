from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt

from backend.vision.preprocess import (
    doc_anh, resize_anh, histogram,
    can_bang_hist_mau, clahe_mau
)

root = Path("data/raw/tomato_fruits/Three Classes")
nhan = ["Ripe", "Unripe", "Reject"]

fig, ax = plt.subplots(6, 3, figsize=(12, 15))

for i, ten in enumerate(nhan):
    files = sorted(
        p for p in (root / ten).rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    img = resize_anh(doc_anh(files[0]), 320)

    ds = [("Anh goc", img)]

    for title, ham in [
        ("Histogram Equalization", can_bang_hist_mau),
        ("CLAHE", clahe_mau)
    ]:
        start = perf_counter()
        out = ham(img)
        tg = perf_counter() - start

        print(f"{ten} - {title}: {tg:.4f}s")
        ds.append((title, out))

    for j, (title, anh) in enumerate(ds):
        ax[i * 2, j].imshow(
            cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
        )
        ax[i * 2, j].set_title(f"{ten} - {title}")
        ax[i * 2, j].axis("off")

        # Histogram kenh L
        lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)
        l = lab[:, :, 0]
        hist = histogram(l)

        ax[i * 2 + 1, j].plot(hist, color="black")
        ax[i * 2 + 1, j].set_xlim(0, 255)
        ax[i * 2 + 1, j].set_xlabel("Muc sang")
        ax[i * 2 + 1, j].set_ylabel("So pixel")

plt.tight_layout()

out_dir = Path("reports/generated")
out_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    out_dir / "compare_enhancement.png", dpi=200
)

plt.show()