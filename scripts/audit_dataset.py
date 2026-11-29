from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib
import json

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw"

duoi_anh = {".jpg", ".jpeg", ".png", ".bmp"}
anh_loi = []
ma_hash = defaultdict(list)

# Kiem tra tung dataset
for ds in sorted(raw.iterdir()):
    if not ds.is_dir():
        continue

    ds_anh = [
        p for p in ds.rglob("*")
        if p.is_file() and p.suffix.lower() in duoi_anh
    ]

    kich_thuoc = Counter()

    for p in ds_anh:
        try:
            with Image.open(p) as img:
                img.load()
                kich_thuoc[img.size] += 1

            with p.open("rb") as f:
                ma = hashlib.file_digest(f, "sha256").hexdigest()

            ma_hash[ma].append(str(p.relative_to(raw)))

        except Exception as e:
            anh_loi.append((str(p.relative_to(raw)), str(e)))

    print(f"\nDataset: {ds.name}")
    print("So anh:", len(ds_anh))
    print("Kich thuoc pho bien:", kich_thuoc.most_common(5))

# Kiem tra anh trung noi dung
trung = [ds for ds in ma_hash.values() if len(ds) > 1]

print("\n===== ANH TRUNG LAP =====")
print("So nhom anh trung:", len(trung))
print("So ban sao du:", sum(len(ds) - 1 for ds in trung))

for ds in trung[:5]:
    print(ds)

# Kiem tra anh loi
print("\n===== ANH LOI =====")
print("So anh loi:", len(anh_loi))

for p, loi in anh_loi:
    print(p, loi)

# Kiem tra nhan Laboro
print("\n===== NHAN LABORO =====")

for p in sorted((raw / "laboro_tomato/annotations").glob("*.json")):
    with p.open(encoding="utf-8") as f:
        data = json.load(f)

    print(f"\nFile: {p.name}")
    print("So anh:", len(data["images"]))
    print("So doi tuong:", len(data["annotations"]))

    dem = Counter(a["category_id"] for a in data["annotations"])

    for c in data["categories"]:
        print(c["name"], ":", dem[c["id"]])