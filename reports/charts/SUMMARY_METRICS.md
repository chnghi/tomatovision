# Tổng hợp kết quả thực nghiệm (`reports/charts/`)

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](../FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

## 1. Đánh giá phân loại chất lượng bề mặt (`EfficientNet-B0`)

| Tiêu chí | Giá trị (`data/deep_quality_cls/val`, n=327) |
|---|---:|
| Accuracy | 0.9969 |
| Macro-F1 | 0.9969 |
| ROC-AUC | 1.0000 |
| Average Precision | 1.0000 |
| Precision / Recall / F1 (`fresh`, n=144) | 1.0000 / 0.9931 / 0.9965 |
| Precision / Recall / F1 (`rotten`, n=183) | 0.9946 / 1.0000 / 0.9973 |
| Confusion Matrix (TN, FP, FN, TP) | 143, 1, 0, 183 |

## 2. Độ trễ suy luận trung vị (ms/ảnh, `max_size=320`)

| Công đoạn | Thời gian (ms/ảnh) |
|---|---:|
| Phân đoạn (`YOLO11n-seg`) | 26.09 ms |
| Phân loại chất lượng (`EfficientNet-B0`) | 19.30 ms |
| **Tổng (Seg + Quality)** | **45.39 ms** |
