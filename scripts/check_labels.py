from pathlib import Path
from collections import Counter
import json

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw/laboro_tomato"

for tap in ["train", "test"]:
    with (raw / f"annotations/{tap}.json").open(encoding="utf-8") as f:
        data = json.load(f)

    ids = {img["id"] for img in data["images"]}
    nhan = {c["id"]: c["name"] for c in data["categories"]}

    thieu_anh = []
    loi_nhan = []
    loai_mask = Counter()

    for img in data["images"]:
        if not (raw / tap / img["file_name"]).is_file():
            thieu_anh.append(img["file_name"])

    for a in data["annotations"]:
        if a["image_id"] not in ids or a["category_id"] not in nhan:
            loi_nhan.append(a["id"])

        mask = a.get("segmentation")

        if not mask:
            loai_mask["Thieu mask"] += 1
        elif isinstance(mask, list):
            loai_mask["Polygon"] += 1
        elif isinstance(mask, dict):
            loai_mask["RLE"] += 1
        else:
            loai_mask["Khac"] += 1

    print(f"\n===== {tap.upper()} =====")
    print("So anh:", len(data["images"]))
    print("So doi tuong:", len(data["annotations"]))
    print("Anh bi thieu:", len(thieu_anh))
    print("Nhan loi tham chieu:", len(loi_nhan))
    print("Loai mask:", dict(loai_mask))
    print("Cac lop:", nhan)
    print("Vi du nhan:", data["annotations"][0])