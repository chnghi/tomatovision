"""Đo độ trễ end-to-end của backend.vision.pipeline.phan_tich trên ảnh Test của Quality."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from backend.vision.pipeline import phan_tich
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH, QualityPredictor
from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

GOC = Path(__file__).resolve().parents[1]
SO_ANH = 50


def main() -> None:
    with (GOC / "data/splits/quality_split.csv").open(encoding="utf-8-sig") as f:
        ds = [r for r in csv.DictReader(f) if r["split"].strip().lower() == "test"][:SO_ANH]

    rip = RipenessPredictor(DEFAULT_MODEL_PATH)
    qua = QualityPredictor(DEFAULT_QUALITY_MODEL_PATH)
    phan_tich(cv2.imread(str(GOC / "data/raw" / ds[0]["duong_dan"])), ripeness_predictor=rip, quality_predictor=qua)  # khởi động

    tg: list[float] = []
    for r in ds:
        anh = cv2.imread(str(GOC / "data/raw" / r["duong_dan"]))
        t0 = perf_counter()
        phan_tich(anh, px_per_cm=None, ripeness_predictor=rip, quality_predictor=qua)
        tg.append((perf_counter() - t0) * 1000.0)

    dong = (
        f"# Độ trễ end-to-end của pipeline\n\n"
        f"- Mẫu: {len(tg)} ảnh Test Quality, CPU, sau 1 lần chạy khởi động.\n"
        f"- Phạm vi: `phan_tich` (phân đoạn, độ chín, hình học, vùng nghi ngờ, chất lượng); chưa gồm giải mã ảnh và mã hóa PNG của API.\n"
        f"- Trung vị: {median(tg):.1f} ms\n"
        f"- P95: {np.percentile(tg, 95):.1f} ms\n"
        f"- Lớn nhất: {max(tg):.1f} ms\n"
    )
    (GOC / "reports/pipeline_latency.md").write_text(dong, encoding="utf-8")
    print(dong)


if __name__ == "__main__":
    main()
