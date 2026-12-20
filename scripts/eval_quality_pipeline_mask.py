"""Đánh giá model chất lượng đã lưu trên Test khi mask lấy từ pipeline (HYBRID_OR_GC), không huấn luyện lại."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from backend.vision.defects import vung_nghi_loi
from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.preprocess import resize_anh
from backend.vision.quality import QualityPredictor, dac_trung_be_mat

GOC = Path(__file__).resolve().parents[1]
CLASSES = ["FRESH", "ROTTEN"]

qp = QualityPredictor(GOC / "models/quality.joblib")
with (GOC / "data/splits/quality_split.csv").open(encoding="utf-8-sig") as f:
    test = [r for r in csv.DictReader(f) if r["split"].strip().lower() == "test"]

y, p = [], []
for r in test:
    anh = resize_anh(cv2.imread(str(GOC / "data/raw" / r["duong_dan"])), max_size=320)
    mask = phan_doan_hybrid_or_grabcut(anh)
    y.append(r["nhan"].strip().upper())
    p.append(qp.predict_with_mask(anh, mask)["raw_label"].upper() if np.any(mask) else "FRESH")

cm = confusion_matrix(y, p, labels=CLASSES)
dong = [
    "# Model chất lượng (đã lưu) trên Test với mask HYBRID_OR_GC của pipeline",
    "",
    f"- Model: `{qp.model_name}`, huấn luyện bằng mask `{qp.segmentation_method}`, không huấn luyện lại.",
    f"- Accuracy: {accuracy_score(y, p):.2%}; Macro F1: {f1_score(y, p, average='macro'):.2%}; "
    f"Recall Rotten: {recall_score(y, p, pos_label='ROTTEN'):.2%}",
    f"- Ma trận nhầm lẫn (hàng thực tế Fresh, Rotten; cột dự đoán Fresh, Rotten): {cm.tolist()}",
]
(GOC / "reports/quality_pipeline_mask.md").write_text("\n".join(dong) + "\n", encoding="utf-8")
print("\n".join(dong))
