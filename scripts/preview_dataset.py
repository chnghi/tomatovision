from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import random
import json

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw"
out = goc / "outputs"
out.mkdir(exist_ok=True)

random.seed(42)

cac_lop = [
    ("Reject", "tomato_fruits/Three Classes/Reject"),
    ("Ripe", "tomato_fruits/Three Classes/Ripe"),
    ("Unripe", "tomato_fruits/Three Classes/Unripe"),
    ("Immature", "tomato_maturity_quality/maturity_detection/Original Dataset/Immature"),
    ("Mature", "tomato_maturity_quality/maturity_detection/Original Dataset/Mature"),
    ("Fresh", "tomato_maturity_quality/quality_grading/Original Dataset/Fresh"),
    ("Rotten", "tomato_maturity_quality/quality_grading/Original Dataset/Rotten")
]

duoi = {".jpg", ".jpeg", ".png", ".bmp"}

# Xem anh mau tung lop
fig, axes = plt.subplots(len(cac_lop), 3, figsize=(12, 18))

for i, (nhan, path) in enumerate(cac_lop):
    ds = sorted(p for p in (raw / path).iterdir()
                if p.suffix.lower() in duoi)

    for j, p in enumerate(random.sample(ds, 3)):
        with Image.open(p) as img:
            img = img.convert("RGB")
            img.thumbnail((640, 640))
            axes[i, j].imshow(img)

        axes[i, j].set_title(f"{nhan} - {p.name}")
        axes[i, j].axis("off")

plt.tight_layout()
plt.savefig(out / "dataset_samples.jpg", dpi=150)
plt.close()

# Xem polygon cua Laboro
laboro = raw / "laboro_tomato"
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for i, tap in enumerate(["train", "test"]):
    data = json.loads(
        (laboro / f"annotations/{tap}.json").read_text(encoding="utf-8")
    )

    info = random.choice(data["images"])
    img = Image.open(laboro / tap / info["file_name"]).convert("RGB")

    w, h = img.size
    img.thumbnail((1000, 1000))

    sx = img.width / w
    sy = img.height / h

    anh_nhan = img.copy()
    draw = ImageDraw.Draw(anh_nhan)

    for a in data["annotations"]:
        if a["image_id"] != info["id"]:
            continue

        for poly in a["segmentation"]:
            diem = [
                (poly[k] * sx, poly[k + 1] * sy)
                for k in range(0, len(poly), 2)
            ]
            draw.polygon(diem, outline="yellow", width=3)

    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f"{tap} - Anh goc")

    axes[i, 1].imshow(anh_nhan)
    axes[i, 1].set_title(f"{tap} - Polygon")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(out / "laboro_samples.jpg", dpi=150)
plt.close()

print("Da luu anh mau trong outputs/")