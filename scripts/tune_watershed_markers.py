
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


center_sizes = [4, 6, 8, 10]
corner_sizes = [2, 3, 4, 5, 8]

ket_qua = []

for i, mau in enumerate(ds, 1):
    gt = cv2.imread(
        mau["mask"], cv2.IMREAD_GRAYSCALE
    )

    if gt is None:
        raise ValueError(mau["mask"])

    fg = gt > 0
    h, w = fg.shape
    canh = min(h, w)

    for cp in center_sizes:
        kc = max(1, round(canh * cp / 100))

        x1 = (w - kc) // 2
        y1 = (h - kc) // 2

        center = fg[y1:y1+kc, x1:x1+kc]
        fg_purity = float(np.mean(center))

        for bp in corner_sizes:
            kb = max(1, round(canh * bp / 100))

            corners = {
                "tl": fg[:kb, :kb],
                "tr": fg[:kb, w-kb:],
                "bl": fg[h-kb:, :kb],
                "br": fg[h-kb:, w-kb:]
            }

            bg_purity = {
                name: float(1 - np.mean(region))
                for name, region in corners.items()
            }

            min_bg = min(bg_purity.values())

            ket_qua.append({
                "id_anh": mau["id_anh"],
                "nhan": mau["nhan"],
                "center_pct": cp,
                "corner_pct": bp,
                "fg_purity": fg_purity,
                "bg_tl": bg_purity["tl"],
                "bg_tr": bg_purity["tr"],
                "bg_bl": bg_purity["bl"],
                "bg_br": bg_purity["br"],
                "min_bg_purity": min_bg,
                "strict_99": int(
                    fg_purity >= 0.99 and min_bg >= 0.99
                ),
                "relaxed_98": int(
                    fg_purity >= 0.98 and min_bg >= 0.99
                )
            })

out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

with (out / "watershed_marker_tuning.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(ket_qua[0].keys())
    )
    writer.writeheader()
    writer.writerows(ket_qua)


print("\n=== MARKER PURITY AUDIT ===")
print("Tong so anh:", len(ds))

for cp in center_sizes:
    print(f"\nFOREGROUND CENTER {cp}%")

    print(
        f"{'CORNER':>10} "
        f"{'STRICT 99%':>14} "
        f"{'RELAXED 98%':>14}"
    )

    for bp in corner_sizes:
        nhom = [
            a for a in ket_qua
            if a["center_pct"] == cp
            and a["corner_pct"] == bp
        ]

        strict = sum(a["strict_99"] for a in nhom)
        relaxed = sum(a["relaxed_98"] for a in nhom)

        print(
            f"{bp:>9}% "
            f"{strict:>10}/{len(ds)} "
            f"{relaxed:>10}/{len(ds)}"
        )


print("\n=== THEO NHAN ===")

for nhan in ["unripe", "semi_ripe", "ripe"]:
    mau = [
        a for a in ket_qua
        if a["nhan"] == nhan
        and a["center_pct"] == 6
        and a["corner_pct"] == 3
    ]

    print(
        f"{nhan}: "
        f"Strict={sum(a['strict_99'] for a in mau)}/{len(mau)}, "
        f"Relaxed={sum(a['relaxed_98'] for a in mau)}/{len(mau)}"
    )


print("\nDa luu watershed_marker_tuning.csv")
