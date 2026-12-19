# Tổng hợp kết quả thực nghiệm TomatoVision (TV-09)

Cập nhật tự động bởi `scripts/evaluate.py` lúc 17/12/2026 15:48.
Báo cáo chỉ ghi số liệu thật đọc từ tệp kết quả của từng module; module chưa có tệp JSON chuẩn được ghi rõ là **Chưa có số liệu**.

## 1. Bảng tổng hợp các module

| Module | Bài toán | Nguồn dữ liệu | Split | Mô hình / Phương pháp | Chỉ số chính | Kết quả | Ghi chú |
|---|---|---|---|---|---|---|---|
| TV-02 | Phân đoạn trái cà chua | Laboro Tomato | Chưa có | Chưa có | IoU / Dice | Chưa có số liệu | Thiếu reports/segmentation_metrics.json |
| TV-04 | Kích thước và hình dạng 2D | Tomato Fruits / Mask chuẩn | Chưa có | Chưa có | Circularity / Eccentricity / Solidity | Chưa có số liệu | Thiếu reports/geometry_metrics.json |
| TV-05 | Phân loại độ chín (3 lớp) | Laboro Tomato | Chưa có | Chưa có | Accuracy / Macro-F1 | Chưa có số liệu | Thiếu reports/ripeness_metrics.json |
| TV-07 | Khoanh vùng nghi ngờ khuyết tật | Quality Grading - Original (single-fruit filtered) | val (định tính, không có GT mask) | HSV/Lab + Laplacian cục bộ | Tỷ lệ nghi ngờ trung vị Fresh vs Rotten | 16.82% vs 46.25% | Không có mask lỗi chuẩn nên không tính IoU/Dice vùng lỗi |
| TV-08 | Phân loại chất lượng (Fresh/Rotten) | Quality Grading - Original (single-fruit filtered) | val (n=166) | SVM_RBF_C3.0_cw-none_color_texture | Accuracy / Macro-F1 / Recall Rotten | 93.98% / 90.75% / 76.32% | Chọn mô hình trên Validation (44 đặc trưng) |
| TV-08 | Phân loại chất lượng (Fresh/Rotten) | Quality Grading - Original (single-fruit filtered) | test (n=168) | SVM_RBF_C3.0_cw-none_color_texture | Accuracy / Macro-F1 / Recall Rotten | 95.83% / 93.32% / 85.29% | Sai 7/168 mẫu; thời gian TB 22.13 ms/ảnh |

## 2. Chi tiết kết quả đã có dữ liệu

### TV-07 & TV-08: Bề mặt và SVM chất lượng (Fresh / Rotten)

- Nguồn chia dữ liệu: `data/splits/quality_split.csv` (seed 42, không dùng ảnh tăng cường).
- Mô hình chốt theo Validation: `SVM_RBF_C3.0_cw-none_color_texture` (44 đặc trưng).
- Kết quả Test (168 ảnh): Accuracy **95.83%**, Macro-F1 **93.32%**, Recall Rotten **85.29%**, Precision Rotten **93.55%**.
- Confusion Matrix (hàng = thực tế [Fresh, Rotten], cột = dự đoán): `[[132, 2], [5, 29]]`.
- Thời gian xử lý trung bình: 22.13 ms/ảnh.
- Báo cáo chi tiết: [quality_results.md](quality_results.md) và [defects_analysis.md](defects_analysis.md).

## 3. Các module chưa có tệp JSON tổng hợp

Các module sau chưa có tệp JSON kết quả chuẩn trong `reports/` để `scripts/evaluate.py` tự động nạp:
- TV-02 (Phân đoạn): chưa có số liệu chuẩn hóa.
- TV-04 (Hình học 2D): chưa có số liệu chuẩn hóa.
- TV-05 (Độ chín): chưa có số liệu chuẩn hóa.

## 4. Quy ước và giới hạn chung

- Không trộn kết quả đánh giá trên ROI chuẩn với kết quả pipeline phân đoạn tự động.
- Không quy đổi kích thước sang cm/cm² khi chưa có vật chuẩn hiệu chuẩn cùng mặt phẳng.
- Vùng nghi ngờ khuyết tật không có ground-truth mask nên chỉ báo cáo định tính và tỷ lệ ước tính trên phần bề mặt nhìn thấy.
