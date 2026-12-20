
import csv
from pathlib import Path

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
        raise ValueError(mau["mask"])

    fg = gt > 0
    h, w = fg.shape

    # Kich thuoc vung goc: 8% canh ngan
    k = max(2, round(min(h, w) * 0.08))

    goc = {
        "tl": fg[:k, :k],
        "tr": fg[:k, w-k:],
        "bl": fg[h-k:, :k],
        "br": fg[h-k:, w-k:]
    }

    ty_le = {
        ten: float(np.mean(v))
        for ten, v in goc.items()
    }

    # Vung trung tam 10% kich thuoc anh
    dx = max(2, round(w * 0.10))
    dy = max(2, round(h * 0.10))

    x1 = max(0, w // 2 - dx // 2)
    x2 = min(w, x1 + dx)
    y1 = max(0, h // 2 - dy // 2)
    y2 = min(h, y1 + dy)

    center = fg[y1:y2, x1:x2]

    ket_qua.append({
        "id_anh": mau["id_anh"],
        "nhan": mau["nhan"],
        "tl": ty_le["tl"],
        "tr": ty_le["tr"],
        "bl": ty_le["bl"],
        "br": ty_le["br"],
        "safe_1": sum(v <= 0.01 for v in ty_le.values()),
        "safe_5": sum(v <= 0.05 for v in ty_le.values()),
        "center_ratio": float(np.mean(center)),
        "seed_hit": int(fg[h // 2, w // 2])
    })


out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "watershed_marker_audit.csv").open(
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

    for g in ["tl", "tr", "bl", "br"]:
        safe = sum(a[g] <= 0.01 for a in ds_nhom)

        print(
            f"Goc {g.upper()}: "
            f"{safe}/{n} "
            f"({safe/n*100:.2f}%)"
        )

    print(
        "Trung binh so goc sach (<=1%):",
        f"{np.mean([a['safe_1'] for a in ds_nhom]):.2f}/4"
    )

    print(
        "So mau co ca 4 goc sach:",
        sum(a["safe_1"] == 4 for a in ds_nhom)
    )

    print(
        "Trung binh ti le doi tuong tai vung trung tam:",
        f"{np.mean([a['center_ratio'] for a in ds_nhom]):.4f}"
    )

    print(
        "Ti le Seed Point nam trong GT:",
        f"{np.mean([a['seed_hit'] for a in ds_nhom])*100:.2f}%"
    )


print("\nDa luu watershed_marker_audit.csv")
