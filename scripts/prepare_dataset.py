from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import csv

goc = Path(__file__).resolve().parents[1]
raw = goc / "data/raw"
out = goc / "data/splits"
out.mkdir(exist_ok=True)

duoi = {".jpg", ".jpeg", ".png", ".bmp"}
ds = []
nhom = defaultdict(list)

for p in sorted(raw.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in duoi:
        continue

    path = p.relative_to(raw)
    nguon = path.parts[0]

    with p.open("rb") as f:
        ma = hashlib.file_digest(f, "sha256").hexdigest()

    dong = {
        "nguon": nguon,
        "bai_toan": nguon,
        "duong_dan": path.as_posix(),
        "nhan_goc": p.parent.name,
        "nhan": p.parent.name.lower(),
        "sha256": ma,
        "nhom_nguon": "",
        "split": "",
        "trang_thai": "ung_vien",
        "ly_do": ""
    }

    if nguon == "laboro_tomato":
        dong["bai_toan"] = "laboro"
        dong["nhan_goc"] = ""
        dong["nhan"] = ""
        dong["nhom_nguon"] = path.as_posix()
        dong["split"] = (
            "test" if path.parts[1] == "test" else "train_pool"
        )

    elif nguon == "tomato_fruits":
        if "Two Classes" in path.parts:
            dong["trang_thai"] = "loai"
            dong["ly_do"] = "Khong dung Two Classes"

    elif nguon == "tomato_maturity_quality":
        dong["bai_toan"] = path.parts[1]

        if "Augment Dataset" in path.parts:
            dong["trang_thai"] = "loai"
            dong["ly_do"] = "Anh tang cuong"

    ds.append(dong)

    if dong["trang_thai"] == "ung_vien":
        nhom[(dong["bai_toan"], ma)].append(dong)

# Loai trung va xung dot nhan
for cac_anh in nhom.values():
    if len({a["nhan"] for a in cac_anh}) > 1:
        for a in cac_anh:
            a["trang_thai"] = "loai"
            a["ly_do"] = "Xung dot nhan"
    else:
        for a in cac_anh[1:]:
            a["trang_thai"] = "loai"
            a["ly_do"] = "Trung SHA-256"

# Quality can kiem tra so trai trong anh
for a in ds:
    if (a["bai_toan"] == "quality_grading"
            and a["trang_thai"] == "ung_vien"):
        a["trang_thai"] = "cho_kiem_tra"

with (out / "manifest.csv").open(
        "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=ds[0].keys())
    writer.writeheader()
    writer.writerows(ds)

# Thong ke
dem = Counter(
    (a["bai_toan"], a["nhan"], a["trang_thai"])
    for a in ds
)

for k, sl in sorted(dem.items()):
    print(*k, ":", sl)

print("\nTong so tep:", len(ds))
print("Da tao data/splits/manifest.csv")
