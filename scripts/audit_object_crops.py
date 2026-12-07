
import csv
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]


ket_qua = []

for mau in ds:
    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if gt is None:
        raise ValueError("Khong doc duoc mask: " + mau["mask"])

    fg = gt > 0
    h, w = fg.shape

    if not np.any(fg):
        continue

    top = bool(np.any(fg[0, :]))
    bottom = bool(np.any(fg[-1, :]))
    left = bool(np.any(fg[:, 0]))
    right = bool(np.any(fg[:, -1]))

    bien = np.concatenate([
        fg[0, :],
        fg[-1, :],
        fg[1:-1, 0],
        fg[1:-1, -1]
    ])

    coverage = np.mean(fg)

    ket_qua.append({
        "id_anh": mau["id_anh"],
        "nhan": mau["nhan"],
        "coverage": coverage,
        "touch_top": int(top),
        "touch_bottom": int(bottom),
        "touch_left": int(left),
        "touch_right": int(right),
        "touch_sides": sum([top, bottom, left, right]),
        "touch_border": int(np.any(bien)),
        "border_ratio": np.mean(bien)
    })


out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "object_crop_audit.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(ket_qua[0].keys())
    )
    writer.writeheader()
    writer.writerows(ket_qua)


nhom = {
    "ALL": ket_qua,
    "UNRIPE": [a for a in ket_qua if a["nhan"] == "unripe"],
    "SEMI_RIPE": [a for a in ket_qua if a["nhan"] == "semi_ripe"],
    "RIPE": [a for a in ket_qua if a["nhan"] == "ripe"]
}


for ten, ds_nhom in nhom.items():
    n = len(ds_nhom)

    print(f"\n=== {ten} ===")
    print("So mau:", n)

    print(
        "GT coverage trung binh:",
        f"{np.mean([a['coverage'] for a in ds_nhom]):.4f}"
    )

    print(
        "GT coverage median:",
        f"{np.median([a['coverage'] for a in ds_nhom]):.4f}"
    )

    print(
        "Mask cham bien:",
        sum(a["touch_border"] for a in ds_nhom),
        f"({np.mean([a['touch_border'] for a in ds_nhom])*100:.2f}%)"
    )

    print(
        "So canh tiep xuc trung binh:",
        f"{np.mean([a['touch_sides'] for a in ds_nhom]):.2f}"
    )

    print(
        "Ti le pixel GT tren bien:",
        f"{np.mean([a['border_ratio'] for a in ds_nhom]):.4f}"
    )


print("\nDa luu object_crop_audit.csv")
