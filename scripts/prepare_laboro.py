from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image, ImageDraw, ImageOps
from sklearn.model_selection import train_test_split
import json
import csv
import math

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw/laboro_tomato"
out = goc / "data/processed/laboro"

nhan = {
    "fully_ripened": "ripe",
    "half_ripened": "semi_ripe",
    "green": "unripe"
}

ds_anh = []
ds_qua = []

for tap in ["train", "test"]:
    data = json.loads(
        (raw / f"annotations/{tap}.json").read_text(encoding="utf-8")
    )

    lop = {c["id"]: c["name"] for c in data["categories"]}
    nhom = defaultdict(list)

    for a in data["annotations"]:
        nhom[a["image_id"]].append(a)

    # Chia validation tu train, giu nguyen test
    val = set()

    if tap == "train":
        ids = sorted(img["id"] for img in data["images"])
        _, ids_val = train_test_split(
            ids, test_size=0.2, random_state=42
        )
        val = set(ids_val)

    for info in data["images"]:
        id_anh = info["id"]
        split = "val" if id_anh in val else tap
        ma_anh = f"{tap}_{id_anh}"

        # Chinh huong anh theo EXIF
        with Image.open(raw / tap / info["file_name"]) as img_goc:
           img = ImageOps.exif_transpose(img_goc).convert("RGB")
        w, h = img.size

        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"Sai kich thuoc: {info['file_name']}")

        folder = out / split

        for ten in ["images", "masks", "full_masks"]:
            (folder / ten).mkdir(parents=True, exist_ok=True)

        mask_full = Image.new("L", img.size)
        draw_full = ImageDraw.Draw(mask_full)

        for a in nhom[id_anh]:
            ten_lop = lop[a["category_id"]]
            ten_nhan = nhan[ten_lop.split("_", 1)[1]]

            x, y, bw, bh = a["bbox"]
            x1 = max(0, math.floor(x))
            y1 = max(0, math.floor(y))
            x2 = min(w, math.ceil(x + bw))
            y2 = min(h, math.ceil(y + bh))

            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Bbox loi: {ma_anh}_{a['id']}")

            crop = img.crop((x1, y1, x2, y2))
            mask = Image.new("L", crop.size)
            draw = ImageDraw.Draw(mask)

            for poly in a["segmentation"]:
                diem = list(zip(poly[::2], poly[1::2]))

                draw_full.polygon(diem, fill=255)
                draw.polygon(
                    [(x - x1, y - y1) for x, y in diem],
                    fill=255
                )

            # Giam kich thuoc, giu ti le
            crop.thumbnail((320, 320))
            mask = mask.resize(crop.size, Image.Resampling.NEAREST)

            if not mask.getbbox():
                raise ValueError(f"Mask rong: {ma_anh}_{a['id']}")

            ten = f"{ma_anh}_{a['id']}.png"
            p_anh = folder / "images" / ten
            p_mask = folder / "masks" / ten

            crop.save(p_anh)
            mask.save(p_mask)

            ds_qua.append([
                ma_anh, split, ten_lop, ten_nhan,
                p_anh.relative_to(goc).as_posix(),
                p_mask.relative_to(goc).as_posix()
            ])

        p_full = folder / "full_masks" / f"{ma_anh}.png"
        mask_full.save(p_full)

        ds_anh.append([
            ma_anh, split,
            f"data/raw/laboro_tomato/{tap}/{info['file_name']}",
            p_full.relative_to(goc).as_posix()
        ])


def luu_csv(ten, header, ds):
    with (goc / "data/splits" / ten).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(ds)


luu_csv("laboro_images.csv",
        ["id_anh", "split", "anh", "mask"], ds_anh)

luu_csv("laboro_objects.csv",
        ["id_anh", "split", "nhan_goc", "nhan", "anh", "mask"], ds_qua)

print("So anh:", len(ds_anh))
print("So qua:", len(ds_qua))

for k, sl in sorted(Counter((a[1], a[3]) for a in ds_qua).items()):
    print(*k, ":", sl)

print("Da xu ly Laboro Tomato")
