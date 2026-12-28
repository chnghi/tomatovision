> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# THỰC NGHIỆM ĐỐI CHỨNG MÔ HÌNH PHÂN LOẠI CHẤT LƯỢNG (`Fresh` / `Rotten`)

**Nguồn dữ liệu:** `outputs/quality_model_comparison.json`, `outputs/quality_model_comparison.csv` (`scripts/compare_quality_models.py`).  
**Checkpoint đối chứng lưu riêng:** `models/benchmark_quality/{efficientnet_b0,resnet18,mobilenetv3_small}.pt` (không ghi đè `models/quality_deep_best.pt`).

---

## 1. Rà soát dữ liệu & Thiết kế thực nghiệm công bằng

- **Tập dữ liệu (`data/deep_quality_cls/`):** `Train = 1.281` crops (`703 fresh` từ `fresh_01..07`, `578 rotten` từ `rotten_01..06`); `Val = 327` crops (`144 fresh` từ `fresh_08`, `183 rotten` từ `rotten_07`). Các frame cùng video không bị chia sang nhiều tập, nhưng **chưa có tập Test độc lập** và tập Validation chỉ gồm **2 video** (các frame liên tiếp trong video có tương quan cao).
- **Điều kiện đồng nhất cho cả 3 kiến trúc:**
  - Đầu vào: ảnh crop che nền đen $224 \times 224$, chuẩn hóa ImageNet.
  - Pretrained weights: `IMAGENET1K_V1` của `torchvision`.
  - Augmentation (chỉ trên Train): `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(20)`, `ColorJitter(0.15, 0.15, 0.1)`.
  - Siêu tham số: `epochs=15`, `batch_size=32`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `CrossEntropyLoss(label_smoothing=0.05)`, `CosineAnnealingLR(T_max=15)`, `seed=42`, chọn best checkpoint theo `Val Macro-F1` trên cùng GPU `NVIDIA GeForce RTX 5060 Laptop GPU`.

---

## 2. Bảng so sánh hiệu năng, kích thước và tốc độ (Validation `n = 327` frames / `2` videos)

| Mô hình | Tham số | Checkpoint | Thời gian train | Best Epoch | Val Acc | Val Bal. Acc | Val Macro-F1 | ROC-AUC | Suy luận Median / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EfficientNet-B0`** | `4.010.110` | `15.58 MB` | `180.12 s` | `1` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `15.83` / `21.13 ms` |
| **`ResNet18`** | `11.177.538` | `42.71 MB` | **`113.83 s`** | `4` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`5.45` / `7.15 ms`** |
| **`MobileNetV3-Small`** | **`1.519.906`** | **`5.93 MB`** | `136.47 s` | `6` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `10.94` / `15.25 ms` |

- **Chi tiết từng lớp & từng video:** Cả 3 mô hình đều đạt `Precision = 1.0000`, `Recall = 1.0000` trên cả `fresh` (`n=144`, video `fresh_08`) và `rotten` (`n=183`, video `rotten_07`), với `Confusion Matrix = [[144, 0], [0, 183]]`.

### Biểu đồ minh họa
- Accuracy & Macro-F1: [quality_model_comparison_metrics.png](charts/quality_model_comparison_metrics.png)
- Số tham số & Thời gian suy luận: [quality_model_params_latency.png](charts/quality_model_params_latency.png)
- Ma trận nhầm lẫn 3 mô hình: [quality_model_confusion_matrices.png](charts/quality_model_confusion_matrices.png)
- Đường cong huấn luyện 15 epochs: [quality_model_training_curves.png](charts/quality_model_training_curves.png)

---

## 3. Phân tích & Kết luận khoa học

1. **Hiệu năng phân loại bão hòa (Ceiling Effect):** Trên tập Validation hiện tại (`2` video), cả 3 kiến trúc đều đạt `1.0000`, cho thấy bài toán phân biệt 2 video này là quá dễ sau khi fine-tune từ ImageNet; **không thể kết luận `EfficientNet-B0` vượt trội về độ chính xác so với `ResNet18` hay `MobileNetV3-Small`** khi chưa có tập Test độc lập nhiều trái/nhiều điều kiện ánh sáng.
2. **Tốc độ suy luận trên GPU:** `ResNet18` nhanh nhất (`5.45 ms` Median) dù có nhiều tham số nhất (`11.18M`), do kiến trúc tích chập 3×3 đồng nhất được cuDNN tối ưu tốt hơn các khối depthwise separable / Squeeze-and-Excitation của `EfficientNet-B0` (`15.83 ms`) và `MobileNetV3-Small` (`10.94 ms`).
3. **Kích thước & khả năng triển khai:** `MobileNetV3-Small` gọn nhất (`5.93 MB`, `1.52M` tham số); `EfficientNet-B0` (`15.58 MB`, `4.01M` tham số) nằm ở mức cân bằng cho lưu trữ/phân phối nhẹ và đủ nhanh (`15.83 ms`, chỉ chiếm ~`8%` tổng độ trễ pipeline).
4. **Quyết định:** Giữ nguyên `models/quality_deep_best.pt` (`EfficientNet-B0`) đã được kiểm chứng hoạt động ổn định trong hệ thống hiện tại (không cần thay đổi model nếu chưa có tập Test độc lập chứng minh `ResNet18`/`MobileNetV3-Small` vượt trội hơn).
