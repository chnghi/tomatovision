from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import csv

goc = Path(__file__).resolve().parents[1]

with (goc / "data/splits/laboro_images.csv").open(
    encoding="utf-8-sig"
) as f:
    ds = list(csv.DictReader(f))

mau = next(a for a in ds if a["anh"].endswith("IMG_1166.jpg"))

with Image.open(goc / mau["anh"]) as img:
    anh = ImageOps.exif_transpose(img).convert("RGB")

mask = Image.open(goc / mau["mask"]).convert("L")

print("Kich thuoc anh:", anh.size)
print("Kich thuoc mask:", mask.size)

fig, ax = plt.subplots(1, 3, figsize=(15, 6))

ax[0].imshow(anh)
ax[0].set_title("Anh sau chinh EXIF")

ax[1].imshow(mask, cmap="gray")
ax[1].set_title("Mask")

ax[2].imshow(anh)
ax[2].contour(mask, levels=[127], colors="yellow")
ax[2].set_title("Kiem tra duong bao")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()