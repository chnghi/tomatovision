"""Script tổng hợp kết quả thực nghiệm toàn hệ thống TomatoVision (TV-09).

Nguyên tắc:
- Chỉ tổng hợp số liệu thực tế từ các tệp báo cáo đã sinh ra trong `reports/`
  và `data/splits/`; KHÔNG huấn luyện lại trên Test và KHÔNG tự điền số nếu thiếu.
- Tách bạch rõ từng bài toán: Phân đoạn, Hình học, Độ chín (Laboro),
  Chất lượng bề mặt (Quality Grading) và Khoanh vùng nghi ngờ khuyết tật.
- Xuất hai tệp thống nhất:
  - `reports/experiment_metrics.csv`
  - `reports/experiment_results.md`
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

GOC = Path(__file__).resolve().parents[1]
REPORTS_DIR = GOC / "reports"
QUALITY_JSON = REPORTS_DIR / "quality_metrics.json"
RIPENESS_CANDIDATES = (
    REPORTS_DIR / "ripeness_metrics.json",
    REPORTS_DIR / "ripeness_test_metrics.json",
)
SEG_CANDIDATES = (
    REPORTS_DIR / "segmentation_metrics.json",
    REPORTS_DIR / "segmentation_test_metrics.json",
)
GEOMETRY_CANDIDATES = (
    REPORTS_DIR / "geometry_metrics.json",
)

COT_CSV = [
    "module",
    "bai_toan",
    "nguon_du_lieu",
    "split",
    "dieu_kien",
    "mo_hinh",
    "metric_chinh",
    "gia_tri",
    "ghi_chu",
]


def _doc_json_dau_tien(ds_duong_dan: tuple[Path, ...]) -> tuple[Path | None, dict[str, Any] | None]:
    for p in ds_duong_dan:
        if p.exists():
            return p, json.loads(p.read_text(encoding="utf-8"))
    return None, None


def thu_thap_so_lieu() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Thu thập số liệu thật từ các tệp báo cáo hiện có trong reports/."""
    dong_csv: list[dict[str, Any]] = []
    trang_thai: dict[str, Any] = {}

    # 1. TV-02 Phân đoạn
    p_seg, d_seg = _doc_json_dau_tien(SEG_CANDIDATES)
    if d_seg is not None:
        trang_thai["segmentation"] = {"available": True, "source": p_seg.name, "data": d_seg}
        dong_csv.append(
            {
                "module": "TV-02",
                "bai_toan": "Phân đoạn trái cà chua",
                "nguon_du_lieu": d_seg.get("dataset", "Laboro Tomato"),
                "split": d_seg.get("split", "test"),
                "dieu_kien": d_seg.get("condition", "Theo tệp nguồn"),
                "mo_hinh": d_seg.get("method", "N/A"),
                "metric_chinh": "IoU / Dice",
                "gia_tri": f"{d_seg.get('iou', 'N/A')} / {d_seg.get('dice', 'N/A')}",
                "ghi_chu": f"Nguồn: {p_seg.name}",
            }
        )
    else:
        trang_thai["segmentation"] = {"available": False}
        dong_csv.append(
            {
                "module": "TV-02",
                "bai_toan": "Phân đoạn trái cà chua",
                "nguon_du_lieu": "Laboro Tomato",
                "split": "Chưa có",
                "dieu_kien": "Chưa có tệp JSON tổng hợp chuẩn",
                "mo_hinh": "Chưa có",
                "metric_chinh": "IoU / Dice",
                "gia_tri": "Chưa có số liệu",
                "ghi_chu": "Thiếu reports/segmentation_metrics.json",
            }
        )

    # 2. TV-04 Hình học
    p_geo, d_geo = _doc_json_dau_tien(GEOMETRY_CANDIDATES)
    if d_geo is not None:
        trang_thai["geometry"] = {"available": True, "source": p_geo.name, "data": d_geo}
        dong_csv.append(
            {
                "module": "TV-04",
                "bai_toan": "Kích thước và hình dạng 2D",
                "nguon_du_lieu": d_geo.get("dataset", "Synthetic / Tomato Fruits"),
                "split": d_geo.get("split", "N/A"),
                "dieu_kien": d_geo.get("condition", "Chỉ số 2D theo px"),
                "mo_hinh": "Hình học 2D",
                "metric_chinh": d_geo.get("metric_name", "Sai số hình học"),
                "gia_tri": str(d_geo.get("metric_value", "N/A")),
                "ghi_chu": f"Nguồn: {p_geo.name}",
            }
        )
    else:
        trang_thai["geometry"] = {"available": False}
        dong_csv.append(
            {
                "module": "TV-04",
                "bai_toan": "Kích thước và hình dạng 2D",
                "nguon_du_lieu": "Tomato Fruits / Mask chuẩn",
                "split": "Chưa có",
                "dieu_kien": "Chưa hiệu chuẩn cm",
                "mo_hinh": "Chưa có",
                "metric_chinh": "Circularity / Eccentricity / Solidity",
                "gia_tri": "Chưa có số liệu",
                "ghi_chu": "Thiếu reports/geometry_metrics.json",
            }
        )

    # 3. TV-05 Độ chín
    p_rip, d_rip = _doc_json_dau_tien(RIPENESS_CANDIDATES)
    if d_rip is not None:
        trang_thai["ripeness"] = {"available": True, "source": p_rip.name, "data": d_rip}
        dong_csv.append(
            {
                "module": "TV-05",
                "bai_toan": "Phân loại độ chín (3 lớp)",
                "nguon_du_lieu": d_rip.get("dataset", "Laboro Tomato"),
                "split": d_rip.get("split", "test"),
                "dieu_kien": d_rip.get("condition", "Theo tệp nguồn"),
                "mo_hinh": d_rip.get("model_name", "N/A"),
                "metric_chinh": "Accuracy / Macro-F1",
                "gia_tri": f"{d_rip.get('accuracy', 'N/A')} / {d_rip.get('macro_f1', 'N/A')}",
                "ghi_chu": f"Nguồn: {p_rip.name}",
            }
        )
    else:
        trang_thai["ripeness"] = {"available": False}
        dong_csv.append(
            {
                "module": "TV-05",
                "bai_toan": "Phân loại độ chín (3 lớp)",
                "nguon_du_lieu": "Laboro Tomato",
                "split": "Chưa có",
                "dieu_kien": "Chưa có tệp JSON tổng hợp chuẩn",
                "mo_hinh": "Chưa có",
                "metric_chinh": "Accuracy / Macro-F1",
                "gia_tri": "Chưa có số liệu",
                "ghi_chu": "Thiếu reports/ripeness_metrics.json",
            }
        )

    # 4. TV-07 Khoanh vùng nghi ngờ khuyết tật + TV-08 SVM chất lượng
    if QUALITY_JSON.exists():
        dq = json.loads(QUALITY_JSON.read_text(encoding="utf-8"))
        trang_thai["quality"] = {"available": True, "source": QUALITY_JSON.name, "data": dq}
        sel = dq["selected_model"]
        tm = sel["test_metrics"]
        vm = sel["val_metrics"]
        defects_val = dq.get("defects_val_summary", {})

        dong_csv.append(
            {
                "module": "TV-07",
                "bai_toan": "Khoanh vùng nghi ngờ khuyết tật",
                "nguon_du_lieu": dq["dataset"],
                "split": "val (định tính, không có GT mask)",
                "dieu_kien": f"mask={dq['segmentation_method']}, max_size={dq['max_size']}",
                "mo_hinh": "HSV/Lab + Laplacian cục bộ",
                "metric_chinh": "Tỷ lệ nghi ngờ trung vị Fresh vs Rotten",
                "gia_tri": (
                    f"{defects_val.get('FRESH', {}).get('median_pct', 'N/A')}% vs "
                    f"{defects_val.get('ROTTEN', {}).get('median_pct', 'N/A')}%"
                ),
                "ghi_chu": "Không có mask lỗi chuẩn nên không tính IoU/Dice vùng lỗi",
            }
        )
        dong_csv.append(
            {
                "module": "TV-08",
                "bai_toan": "Phân loại chất lượng (Fresh/Rotten)",
                "nguon_du_lieu": dq["dataset"],
                "split": f"val (n={dq['counts']['val']['total']})",
                "dieu_kien": f"seed={dq['seed']}, split={dq['split_source']}",
                "mo_hinh": sel["model_name"],
                "metric_chinh": "Accuracy / Macro-F1 / Recall Rotten",
                "gia_tri": (
                    f"{vm['accuracy']*100:.2f}% / {vm['macro_f1']*100:.2f}% / "
                    f"{vm['recall_rotten']*100:.2f}%"
                ),
                "ghi_chu": f"Chọn mô hình trên Validation ({sel['num_features']} đặc trưng)",
            }
        )
        dong_csv.append(
            {
                "module": "TV-08",
                "bai_toan": "Phân loại chất lượng (Fresh/Rotten)",
                "nguon_du_lieu": dq["dataset"],
                "split": f"test (n={dq['counts']['test']['total']})",
                "dieu_kien": f"seed={dq['seed']}, khóa mô hình từ Val",
                "mo_hinh": sel["model_name"],
                "metric_chinh": "Accuracy / Macro-F1 / Recall Rotten",
                "gia_tri": (
                    f"{tm['accuracy']*100:.2f}% / {tm['macro_f1']*100:.2f}% / "
                    f"{tm['recall_rotten']*100:.2f}%"
                ),
                "ghi_chu": (
                    f"Sai {dq['misclassified_test_count']}/{dq['counts']['test']['total']} mẫu; "
                    f"thời gian TB {dq['avg_total_inference_ms']:.2f} ms/ảnh"
                ),
            }
        )
    else:
        trang_thai["quality"] = {"available": False}
        dong_csv.append(
            {
                "module": "TV-08",
                "bai_toan": "Phân loại chất lượng (Fresh/Rotten)",
                "nguon_du_lieu": "Quality Grading - Original",
                "split": "Chưa có",
                "dieu_kien": "Chưa chạy scripts/train_quality.py",
                "mo_hinh": "Chưa có",
                "metric_chinh": "Accuracy / Macro-F1 / Recall Rotten",
                "gia_tri": "Chưa có số liệu",
                "ghi_chu": "Thiếu reports/quality_metrics.json",
            }
        )

    return dong_csv, trang_thai


def xuat_bao_cao(dong_csv: list[dict[str, Any]], trang_thai: dict[str, Any]) -> None:
    """Ghi reports/experiment_metrics.csv và reports/experiment_results.md."""
    REPORTS_DIR.mkdir(exist_ok=True)

    csv_path = REPORTS_DIR / "experiment_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COT_CSV)
        writer.writeheader()
        writer.writerows(dong_csv)

    ngay = datetime.now().strftime("%d/%m/%Y %H:%M")
    md: list[str] = [
        "# Tổng hợp kết quả thực nghiệm TomatoVision (TV-09)",
        "",
        f"Cập nhật tự động bởi `scripts/evaluate.py` lúc {ngay}.",
        "Báo cáo chỉ ghi số liệu thật đọc từ tệp kết quả của từng module; module chưa có tệp JSON chuẩn được ghi rõ là **Chưa có số liệu**.",
        "",
        "## 1. Bảng tổng hợp các module",
        "",
        "| Module | Bài toán | Nguồn dữ liệu | Split | Mô hình / Phương pháp | Chỉ số chính | Kết quả | Ghi chú |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in dong_csv:
        md.append(
            f"| {r['module']} | {r['bai_toan']} | {r['nguon_du_lieu']} | {r['split']} | "
            f"{r['mo_hinh']} | {r['metric_chinh']} | {r['gia_tri']} | {r['ghi_chu']} |"
        )

    md += ["", "## 2. Chi tiết kết quả đã có dữ liệu", ""]

    if trang_thai["quality"]["available"]:
        dq = trang_thai["quality"]["data"]
        sel = dq["selected_model"]
        tm = sel["test_metrics"]
        cm = tm["confusion_matrix"]
        md += [
            "### TV-07 & TV-08: Bề mặt và SVM chất lượng (Fresh / Rotten)",
            "",
            f"- Nguồn chia dữ liệu: `{dq['split_source']}` (seed {dq['seed']}, không dùng ảnh tăng cường).",
            f"- Mô hình chốt theo Validation: `{sel['model_name']}` ({sel['num_features']} đặc trưng).",
            f"- Kết quả Test ({dq['counts']['test']['total']} ảnh): Accuracy **{tm['accuracy']*100:.2f}%**, Macro-F1 **{tm['macro_f1']*100:.2f}%**, Recall Rotten **{tm['recall_rotten']*100:.2f}%**, Precision Rotten **{tm['precision_rotten']*100:.2f}%**.",
            f"- Confusion Matrix (hàng = thực tế [Fresh, Rotten], cột = dự đoán): `[[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]`.",
            f"- Thời gian xử lý trung bình: {dq['avg_total_inference_ms']:.2f} ms/ảnh.",
            "- Báo cáo chi tiết: [quality_results.md](quality_results.md) và [defects_analysis.md](defects_analysis.md).",
            "",
        ]

    thieu = [
        ten
        for ten, tt in (
            ("TV-02 (Phân đoạn)", trang_thai["segmentation"]),
            ("TV-04 (Hình học 2D)", trang_thai["geometry"]),
            ("TV-05 (Độ chín)", trang_thai["ripeness"]),
            ("TV-08 (Chất lượng)", trang_thai["quality"]),
        )
        if not tt["available"]
    ]
    if thieu:
        md += [
            "## 3. Các module chưa có tệp JSON tổng hợp",
            "",
            "Các module sau chưa có tệp JSON kết quả chuẩn trong `reports/` để `scripts/evaluate.py` tự động nạp:",
        ]
        for muc in thieu:
            md.append(f"- {muc}: chưa có số liệu chuẩn hóa.")
        md.append("")

    md += [
        "## 4. Quy ước và giới hạn chung",
        "",
        "- Không trộn kết quả đánh giá trên ROI chuẩn với kết quả pipeline phân đoạn tự động.",
        "- Không quy đổi kích thước sang cm/cm² khi chưa có vật chuẩn hiệu chuẩn cùng mặt phẳng.",
        "- Vùng nghi ngờ khuyết tật không có ground-truth mask nên chỉ báo cáo định tính và tỷ lệ ước tính trên phần bề mặt nhìn thấy.",
    ]

    md_path = REPORTS_DIR / "experiment_results.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Đã xuất {csv_path} và {md_path}")


def main() -> None:
    dong_csv, trang_thai = thu_thap_so_lieu()
    xuat_bao_cao(dong_csv, trang_thai)


if __name__ == "__main__":
    main()
