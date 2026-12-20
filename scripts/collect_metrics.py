"""Gom số liệu từ outputs/ và reports/ thành các JSON chuẩn mà scripts/evaluate.py đọc."""

from __future__ import annotations

import json
import re
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
R = GOC / "reports"
O = GOC / "outputs"


def ghi(ten: str, d: dict) -> None:
    (R / ten).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


seg = json.loads((O / "segmentation_test_summary.json").read_text(encoding="utf-8"))
s = seg["summary_mean"]["HYBRID_OR_GC"]
ghi("segmentation_metrics.json", {
    "dataset": f"Laboro Tomato ({seg['n_crops']} crop)", "split": "test", "method": "HYBRID_OR_GC",
    "iou": s["iou"], "dice": s["dice"], "boundary_f1": s["boundary_f1"],
    "area_error": s["area_error"], "time_ms": s["time_ms"],
    "source": "scripts/verify_segmentation_test.py",
})

# Độ chín: dùng scripts/eval_ripeness_saved.py để ghi reports/ripeness_metrics.json từ model đã lưu.

md = (R / "geometry_summary.md").read_text(encoding="utf-8")
m = re.search(r"MAE\): ([\d.]+) px \(([\d.]+)%\)", md)
ghi("geometry_metrics.json", {
    "dataset": "Laboro Validation (80 crop) + mask tổng hợp", "split": "val",
    "condition": "Hình chiếu 2D, đơn vị px",
    "metric_name": "MAE đường kính tương đương so với mask Polygon",
    "metric_value": f"{m.group(1)} px ({m.group(2)}%)",
    "source": "scripts/evaluate_geometry.py",
})
