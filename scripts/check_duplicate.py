from pathlib import Path
from collections import Counter, defaultdict
import hashlib

raw = Path("data/raw")
duoi = {".jpg", ".jpeg", ".png", ".bmp"}

nhom = defaultdict(list)
dem = Counter()

for p in raw.rglob("*"):
    if p.is_file() and p.suffix.lower() in duoi:
        with p.open("rb") as f:
            ma = hashlib.file_digest(f, "sha256").hexdigest()

        nhom[ma].append(p)
        dem[p.parent] += 1

print("===== TRUNG TRONG TUNG THU MUC =====")

for thu_muc, tong in sorted(dem.items()):
    rieng = sum(
        any(p.parent == thu_muc for p in ds)
        for ds in nhom.values()
    )

    print(thu_muc.relative_to(raw))
    print(f"  Tong: {tong} | Khac nhau: {rieng} | Trung: {tong - rieng}")

print("\n===== TRUNG GIUA TWO VA THREE CLASSES =====")

trung = 0

for ds in nhom.values():
    two = any("Two Classes" in p.parts for p in ds)
    three = any("Three Classes" in p.parts for p in ds)

    if two and three:
        trung += 1

print("So noi dung trung:", trung)

print("\n===== LABORO TRAIN / TEST =====")

trung = 0

for ds in nhom.values():
    train = any(p.parent == raw / "laboro_tomato/train" for p in ds)
    test = any(p.parent == raw / "laboro_tomato/test" for p in ds)

    if train and test:
        trung += 1

print("So noi dung trung:", trung)