from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import numpy as np
import csv
import random

goc = Path(__file__).resolve().parents[1]

with (goc / "data/splits/laboro_objects.csv").open(
    encoding="utf-8-sig"
) as f:
    ds = list(csv.DictReader(f))

random.seed(42)
cac_nhan = ["ripe", "semi_ripe", "unripe"]

fig, axes = plt.subplots(3, 3, figsize=(10, 10))

for i, nhan in enumerate(cac_nhan):
    mau = random.choice([
        a for a in ds
        if a["nhan"] == nhan and a["split"] == "train"
    ])

    img = Image.open(goc / mau["anh"]).convert("RGB")
    mask = Image.open(goc / mau["mask"]).convert("L")

    anh = np.array(img)
    m = np.array(mask)

    # Giu lai vung qua
    qua = anh.copy()
    qua[m == 0] = 0

    axes[i, 0].imshow(anh)
    axes[i, 0].set_title(nhan)

    axes[i, 1].imshow(m, cmap="gray")
    axes[i, 1].set_title("Mask")

    axes[i, 2].imshow(qua)
    axes[i, 2].set_title("Anh tach nen")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.show()