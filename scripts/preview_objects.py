import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from backend.vision.segmentation import (
    phan_doan_hsv,
    phan_doan_lab,
    lam_sach_mask
)

from backend.vision.metrics import tinh_iou


with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    ds = {
        a["anh"]: a
        for a in csv.DictReader(f)
        if a["split"] == "val"
    }


with open(
    "reports/generated/objects_val.csv",
    encoding="utf-8-sig"
) as f:
    ket_qua = list(csv.DictReader(f))


m04 = [
    a for a in ket_qua
    if a["phuong_phap"] == "M04"
]

mau = []

for nhan in ["unripe", "semi_ripe", "ripe"]:
    nhom = [
        a for a in m04
        if a["nhan"] == nhan
    ]

    nhom.sort(key=lambda a: float(a["iou"]))

    mau.extend(nhom[:2])
    mau.append(nhom[-1])


fig, ax = plt.subplots(
    len(mau), 6,
    figsize=(15, 22),
    squeeze=False
)

for i, kq in enumerate(mau):
    info = ds[kq["anh"]]

    img = cv2.imread(info["anh"])
    gt = cv2.imread(info["mask"], cv2.IMREAD_GRAYSCALE)

    hsv = phan_doan_hsv(img)
    lab = phan_doan_lab(img)

    m04 = lam_sach_mask(hsv)
    m05 = lam_sach_mask(lab)

    ds_anh = [
        ("Anh goc", cv2.cvtColor(
            img, cv2.COLOR_BGR2RGB
        )),
        ("Ground Truth", gt),
        (f"HSV: {tinh_iou(hsv, gt):.3f}", hsv),
        (f"LAB: {tinh_iou(lab, gt):.3f}", lab),
        (f"M04: {tinh_iou(m04, gt):.3f}", m04),
        (f"M05: {tinh_iou(m05, gt):.3f}", m05)
    ]

    for j, (ten, anh) in enumerate(ds_anh):
        ax[i, j].imshow(
            anh,
            cmap="gray" if anh.ndim == 2 else None
        )

        if i == 0:
            ax[i, j].set_title(ten)

        ax[i, j].axis("off")

    ax[i, 0].set_ylabel(
        f"{kq['nhan']}\nM04 IoU={float(kq['iou']):.3f}",
        fontsize=10
    )


plt.tight_layout()

out = Path("reports/generated")
out.mkdir(parents=True, exist_ok=True)

plt.savefig(
    out / "preview_objects.png",
    dpi=200
)

plt.show()