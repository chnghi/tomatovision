# Tổng hợp kết quả thực nghiệm Pure Deep Learning (`reports/charts/`)

## 1. So sánh phân loại chất lượng bề mặt (Quality: Fresh vs Rotten)

| Tiêu chí | Classic (`SVM RBF` + `HYBRID_OR+GrabCut`) | Pure Deep Learning (`EfficientNet-B0` + `YOLO11n-seg`) |
|---|---:|---:|
| Tập đánh giá | Laboro Test (n=168) | Video thực tế Val (n=327) |
| Accuracy | 0.9702 | 0.9969 |
| Macro-F1 | 0.9554 | 0.9969 |
| ROC-AUC | — | 1.0000 |
| Precision / Recall / F1 (`fresh`) | — | 1.0000 / 0.9931 / 0.9965 |
| Precision / Recall / F1 (`rotten`) | Val Recall: 0.9211 | 0.9946 / 1.0000 / 0.9973 |
| Confusion Matrix (TN, FP, FN, TP) | 130, 4, 1, 33 | 143, 1, 0, 183 |

## 2. Độ trễ suy luận trung vị (ms/ảnh, `max_size=320`)

| Công đoạn | Classic (ms/ảnh) | Pure Deep Learning (ms/ảnh) |
|---|---:|---:|
| Phân đoạn (Segmentation) | 26.40 ms | 26.09 ms |
| Phân loại chất lượng (Quality) | 35.12 ms | 19.30 ms |
| **Tổng (Seg + Quality)** | **61.51 ms** | **45.39 ms** |

## 3. Lý do chọn kiến trúc Pure Deep Learning

- **YOLO11n-seg (`models/yolo11n-seg.pt`)**: tách trực tiếp đối tượng chính khỏi nền phức tạp, bàn gỗ và bóng đổ mà không cần ngưỡng HSV thủ công hay GrabCut lặp chậm (~26.1 ms/ảnh so với ~26.4 ms/ảnh).
- **EfficientNet-B0 (`models/quality_deep_best.pt`)**: học trực tiếp đặc trưng bề mặt trên crop đã che nền đen (`mask == 0 -> 0`, padding `0.08`, `224x224`), đạt Macro-F1 **0.9969** và ROC-AUC **1.0000** mà không cần luật hậu kiểm khuyết tật thủ công.
