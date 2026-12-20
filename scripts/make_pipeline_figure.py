"""Tạo hình minh họa kết quả pipeline (ảnh gốc, mask, hình học, vùng nghi ngờ) cho báo cáo."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt

from backend.vision.pipeline import phan_tich
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH, QualityPredictor
from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

matplotlib.use("Agg")
GOC = Path(__file__).resolve().parents[1]
CAC_COT = [("original", "Ảnh đầu vào"), ("mask", "Mask"), ("segmented", "Tách nền"),
           ("geometry", "Hình học"), ("defect_overlay", "Vùng nghi ngờ")]


def chon_mau() -> list[tuple[str, str]]:
    with (GOC / "data/splits/quality_split.csv").open(encoding="utf-8-sig") as f:
        ds = [r for r in csv.DictReader(f) if r["split"].strip().lower() == "test"]
    tuoi = [r for r in ds if r["nhan"].lower() == "fresh"][0]
    hu = [r for r in ds if r["nhan"].lower() == "rotten"][0]
    return [(tuoi["duong_dan"], "Fresh"), (hu["duong_dan"], "Rotten")]


def main() -> None:
    rip, qua = RipenessPredictor(DEFAULT_MODEL_PATH), QualityPredictor(DEFAULT_QUALITY_MODEL_PATH)
    mau = chon_mau()
    fig, ax = plt.subplots(len(mau), len(CAC_COT), figsize=(13, 2.7 * len(mau)))
    for i, (dd, nhan) in enumerate(mau):
        kq = phan_tich(cv2.imread(str(GOC / "data/raw" / dd)), ripeness_predictor=rip, quality_predictor=qua)
        for j, (khoa, ten) in enumerate(CAC_COT):
            a = kq["visuals_raw"][khoa]
            ax[i, j].imshow(a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2RGB), cmap="gray")
            ax[i, j].axis("off")
            ax[i, j].set_title(ten if i == 0 else "", fontsize=10)
        ax[i, 0].text(-0.05, 0.5, nhan, transform=ax[i, 0].transAxes, rotation=90, ha="right", va="center")
    fig.tight_layout()
    (GOC / "reports/pipeline_examples.png").parent.mkdir(exist_ok=True)
    fig.savefig(GOC / "reports/pipeline_examples.png", dpi=150)
    print("ok")


if __name__ == "__main__":
    main()
