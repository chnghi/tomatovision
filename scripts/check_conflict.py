from pathlib import Path
from collections import defaultdict
import hashlib

raw = Path("data/raw")

cac_tap = [
    "tomato_fruits/Three Classes",
    "tomato_fruits/Two Classes",
    "tomato_maturity_quality/maturity_detection/Original Dataset",
    "tomato_maturity_quality/quality_grading/Original Dataset"
]

for tap in cac_tap:
    nhom = defaultdict(list)

    for p in (raw / tap).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            with p.open("rb") as f:
                ma = hashlib.file_digest(f, "sha256").hexdigest()

            nhom[ma].append(p)

    xung_dot = [
        ds for ds in nhom.values()
        if len({p.parent.name for p in ds}) > 1
    ]

    print(f"\nDataset: {tap}")
    print("So nhom xung dot:", len(xung_dot))

    for ds in xung_dot[:5]:
        print([str(p.relative_to(raw)) for p in ds])