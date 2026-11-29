from pathlib import Path
from collections import defaultdict, Counter
import csv
import re

goc = Path(__file__).resolve().parents[1]
splits = goc / "data/splits"

NGUONG = 2


def doc_csv(ten):
    with (splits / ten).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# Lay anh mot trai da duyet
ds = [
    a for a in doc_csv("quality_review.csv")
    if a["so_trai"] == "1"
]

cha = {a["duong_dan"]: a["duong_dan"] for a in ds}


# Tim nhom goc
def tim(x):
    while cha[x] != x:
        cha[x] = cha[cha[x]]
        x = cha[x]
    return x


# Gop hai nhom
def gop(a, b):
    goc_a = tim(a)
    goc_b = tim(b)

    if goc_a != goc_b:
        cha[goc_b] = goc_a


# Nhom theo ngay chup
ngay_chup = defaultdict(list)
thieu_ngay = []

for a in ds:
    path = a["duong_dan"]
    ten = Path(path).stem
    kq = re.search(r"(20\d{6})", ten)

    if kq:
        ngay_chup[kq.group(1)].append(path)
    else:
        thieu_ngay.append(path)

for cac_anh in ngay_chup.values():
    for p in cac_anh[1:]:
        gop(cac_anh[0], p)


# Gop cac cap co pHash rat gan nhau
so_cap = 0

for a in doc_csv("quality_near_duplicates.csv"):
    if int(a["khoang_cach"]) > NGUONG:
        continue

    p1 = a["anh_1"]
    p2 = a["anh_2"]

    if p1 in cha and p2 in cha:
        gop(p1, p2)
        so_cap += 1
# Gop 10 anh khong co ngay, ten tep gan nhau
if thieu_ngay:
    for p in thieu_ngay[1:]:
        gop(thieu_ngay[0], p)

# Tao danh sach nhom
nhom = defaultdict(list)

for a in ds:
    nhom[tim(a["duong_dan"])].append(a)

# Sap xep nhom theo kich thuoc
cac_nhom = sorted(
    nhom.values(), key=len, reverse=True
)


# Thong ke
print("===== THONG KE =====")
print("Tong so anh:", len(ds))
print("Phan bo nhan:", dict(Counter(a["nhan"] for a in ds)))
print("So ngay chup:", len(ngay_chup))
print("Anh khong co ngay:", len(thieu_ngay))
print("Nguong Hamming:", NGUONG)
print("So cap pHash duoc xem xet:", so_cap)
print("So nhom sau khi gop:", len(nhom))

print("\n===== ANH KHONG CO NGAY =====")

for path in thieu_ngay:
    print(path)

print("\n===== 10 NHOM LON NHAT =====")

for i, cac_anh in enumerate(cac_nhom[:10], 1):
    dem = Counter(a["nhan"] for a in cac_anh)
    ty_le = len(cac_anh) / len(ds) * 100

    print(
        f"Nhom {i}: {len(cac_anh)} anh "
        f"({ty_le:.2f}%) - {dict(dem)}"
    )


# Luu ket qua
with (splits / "quality_groups.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "duong_dan",
        "nhan",
        "group_id"
    ])

    for i, cac_anh in enumerate(cac_nhom, 1):
        for a in cac_anh:
            writer.writerow([
                a["duong_dan"],
                a["nhan"],
                f"Q{i:04d}"
            ])

print("\nDa tao quality_groups.csv")