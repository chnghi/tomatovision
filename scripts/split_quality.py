from pathlib import Path
from collections import defaultdict, Counter
import csv
import random

goc = Path(__file__).resolve().parents[1]
splits = goc / "data/splits"

random.seed(42)

cac_tap = ["train", "val", "test"]
ty_le = [0.7, 0.15, 0.15]
cac_nhan = ["fresh", "rotten"]


def doc_csv(ten):
    with (splits / ten).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


ds = doc_csv("quality_groups.csv")
nhom = defaultdict(list)

for a in ds:
    nhom[a["group_id"]].append(a)

tong = Counter(a["nhan"] for a in ds)
ma_nhom = sorted(nhom)

# So anh moi lop trong tung nhom
phan_bo = {
    k: Counter(a["nhan"] for a in nhom[k])
    for k in ma_nhom
}

tot_nhat = None
diem_min = float("inf")

# Thu 10000 cach chia, chon cach can doi nhat
for _ in range(10000):
    lua_chon = random.choices(
        cac_tap, weights=ty_le, k=len(ma_nhom)
    )

    dem = {tap: Counter() for tap in cac_tap}

    for k, tap in zip(ma_nhom, lua_chon):
        dem[tap].update(phan_bo[k])

    # Moi tap phai co du hai lop
    if any(
        dem[tap][n] == 0
        for tap in cac_tap
        for n in cac_nhan
    ):
        continue

    diem = 0

    for tap, tl in zip(cac_tap, ty_le):
        for n in cac_nhan:
            muc_tieu = tong[n] * tl
            diem += (
                (dem[tap][n] - muc_tieu) / muc_tieu
            ) ** 2

    if diem < diem_min:
        diem_min = diem
        tot_nhat = dict(zip(ma_nhom, lua_chon))

if tot_nhat is None:
    raise ValueError("Khong tim duoc cach chia phu hop")

# Gan split cho tung anh
for a in ds:
    a["split"] = tot_nhat[a["group_id"]]

# Kiem tra trung duong dan va SHA-256
manifest = {
    a["duong_dan"]: a
    for a in doc_csv("manifest.csv")
}

assert len({a["duong_dan"] for a in ds}) == len(ds)

ma_hash = defaultdict(set)

for a in ds:
    info = manifest[a["duong_dan"]]
    assert info["nhan"] == a["nhan"]

    ma_hash[info["sha256"]].add(a["split"])

assert all(len(v) == 1 for v in ma_hash.values())

# Thong ke ket qua
print("===== KET QUA CHIA DU LIEU =====")

for tap in cac_tap:
    mau = [a for a in ds if a["split"] == tap]
    dem = Counter(a["nhan"] for a in mau)

    print(f"\n{tap.upper()}")
    print("So anh:", len(mau))
    print(f"Ty le: {len(mau) / len(ds) * 100:.2f}%")
    print("Fresh:", dem["fresh"])
    print("Rotten:", dem["rotten"])
    print("So nhom:", len({
        a["group_id"] for a in mau
    }))

# Luu ban chia du lieu du kien
with (splits / "quality_split_draft.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=[
        "duong_dan", "nhan", "group_id", "split"
    ])
    writer.writeheader()
    writer.writerows(ds)

# Kiem tra cap gan trung nam khac tap
tap_anh = {
    a["duong_dan"]: a["split"] for a in ds
}

nghi_ngo = []

for a in doc_csv("quality_near_duplicates.csv"):
    p1, p2 = a["anh_1"], a["anh_2"]

    if p1 not in tap_anh or p2 not in tap_anh:
        continue

    if tap_anh[p1] != tap_anh[p2]:
        a["split_1"] = tap_anh[p1]
        a["split_2"] = tap_anh[p2]
        nghi_ngo.append(a)

with (splits / "quality_cross_split_review.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=[
        "anh_1", "anh_2", "nhan_1", "nhan_2",
        "khoang_cach", "split_1", "split_2"
    ])
    writer.writeheader()
    writer.writerows(nghi_ngo)

print("\n===== KIEM TRA =====")
print("Tong so anh:", len(ds))
print("So nhom:", len(nhom))
print("Trung duong dan: 0")
print("Trung SHA-256 giua cac tap: 0")
print("Cap gan trung khac tap:", len(nghi_ngo))
print("Da tao quality_split_draft.csv")
print("Da tao quality_cross_split_review.csv")