"""Đánh giá model độ chín đã lưu (models/ripeness_best_model.joblib) trên Test và ghi reports/ripeness_metrics.json.

Không huấn luyện lại: chỉ nạp model hiện có và dùng outputs/ripeness_features.csv (tạo bởi extract_features.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

GOC = Path(__file__).resolve().parents[1]

goi = joblib.load(GOC / "models/ripeness_best_model.joblib")
df = pd.read_csv(GOC / "outputs/ripeness_features.csv")
te = df[df["split"] == "test"]
y, p = te["ripeness_label"], goi["model"].predict(te[goi["feature_columns"]])

(GOC / "reports/ripeness_metrics.json").write_text(
    json.dumps(
        {
            "dataset": f"Laboro Tomato ({len(te)} crop)",
            "split": "test",
            "model_name": goi["model_name"],
            "accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro"), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y, p), 4),
            "semi_ripe_recall": round(recall_score(y, p, labels=["SEMI_RIPE"], average=None)[0], 4),
            "num_features": len(goi["feature_columns"]),
            "source": "scripts/eval_ripeness_saved.py",
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)
print(open(GOC / "reports/ripeness_metrics.json", encoding="utf-8").read())
