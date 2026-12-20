import json
from pathlib import Path

import pytest

REPORTS = Path(__file__).resolve().parents[2] / "reports"


@pytest.mark.parametrize(
    "ten", ["segmentation_metrics.json", "ripeness_metrics.json", "geometry_metrics.json", "quality_metrics.json"]
)
def test_metrics_json_ton_tai_va_hop_le(ten):
    # scripts/evaluate.py đọc các tệp này; thiếu tệp thì báo cáo thực nghiệm ghi "Chưa có số liệu".
    assert isinstance(json.loads((REPORTS / ten).read_text(encoding="utf-8")), dict)
