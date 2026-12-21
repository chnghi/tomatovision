# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM CUỐI CÙNG (FINAL EXPERIMENTAL RESULTS)

Tài liệu này tổng hợp các số liệu chính thức đã đóng băng để đưa vào báo cáo Word, phân tách rạch ròi theo từng bộ dữ liệu, phạm vi đánh giá và nguồn minh chứng.

---

## 1. Tiến trình cải tiến phân đoạn (`YOLO11n-seg`) trên Laboro Test (`n = 1.996` crops, `161` ảnh gốc)

| Phiên bản mô hình phân đoạn | `IoU Mean` (95% CI) | `IoU Median` | `Dice Mean` / `Median` | `Boundary F1` | Tỷ lệ mask rỗng | Bỏ sót `UNRIPE` | Nguồn minh chứng |
|---|---:|---:|---:|---:|---:|---:|---|
| Phase 1: Pretrained COCO (`yolo11n-seg.pt`, `conf=0.25`) | `0.5466` (`[0.5153, 0.5799]`) | `0.8054` | `0.5860` / `0.8922` | `0.2992` | `31.91%` (`637`) | `37.16%` | `outputs/yolo_seg_test_summary.json` |
| Phase 2: Fine-tuned (`yolo11n-seg-tomato.pt`, `conf=0.25`) | `0.7196` (`[0.7013, 0.7373]`) | `0.8424` | `0.7803` / `0.9144` | `0.3647` | `11.17%` (`223`) | `12.69%` | `outputs/end_to_end_ripeness_phase2.json` |
| **Đóng băng cuối (`yolo11n-seg-tomato.pt`, `conf=0.20`)** | **`0.7252`** (`[0.7071, 0.7435]`) | **`0.8425`** | **`0.7873` / `0.9145`** | **`0.3674`** | **`9.97%` (`199`)** | — | `outputs/final_freeze_evaluation.json` |

---

## 2. Kết quả phân loại độ chín (`SoftVotingTop3`) trên Laboro Test (`n = 1.996` crops)

| Phiên bản đánh giá | Accuracy (Toàn bộ) | Balanced Acc (Toàn bộ) | Macro-F1 (Toàn bộ) | `UNCERTAIN` | Accuracy (Chấp nhận) | Macro-F1 (Chấp nhận) | Nguồn minh chứng |
|---|---:|---:|---:|---:|---:|---:|---|
| *Minh chứng thành phần trên mask huấn luyện cũ* | *0.9474* | *0.9093* | *0.9112* | — | — | — | `outputs/classification_metrics.json` |
| Phase 1 End-to-End (COCO, `conf=0.25`) | `0.6172` | `0.6392` | `0.7322` | `31.96%` | `0.9072` (`1.358/1.996`) | `0.8723` | `outputs/end_to_end_ripeness_test.json` |
| Phase 2 End-to-End (Fine-tuned, `conf=0.25`) | `0.8206` | `0.7966` | `0.8375` | `11.32%` | `0.9254` (`1.770/1.996`) | `0.8842` | `outputs/end_to_end_ripeness_phase2.json` |
| **Đóng băng cuối (Fine-tuned, `conf=0.20`)** | **`0.8297`** (`[0.8100, 0.8483]`) | **`0.8055`** | **`0.8410`** (`[0.8165, 0.8617]`) | **`10.12%`** | **`0.9231` (`1.794/1.996`)** | **`0.8817`** | `outputs/final_freeze_evaluation.json` |

Chi tiết 3 lớp của phiên bản đóng băng trên toàn bộ `1.996` mẫu Test (`Weighted F1 = 0.8747`):
- `UNRIPE` (`n=1.316`): Precision `0.9723`, Recall `0.8549`, F1 `0.9098`.
- `SEMI_RIPE` (`n=339`): Precision `0.7994`, Recall `0.7758`, F1 `0.7874`.
- `RIPE` (`n=341`): Precision `0.8701`, Recall `0.7859`, F1 `0.8259`.
- Biểu đồ Confusion Matrix cuối: [final_ripeness_confusion_matrix.png](charts/final_ripeness_confusion_matrix.png).

---

## 3. Kết quả phân loại chất lượng (`EfficientNet-B0`, `models/quality_deep_best.pt`)

| Phạm vi đánh giá | Dữ liệu & Số mẫu | Tỷ lệ bị loại | Accuracy | Macro-F1 | ROC-AUC | Nguồn minh chứng |
|---|---|---:|---:|---:|---:|---|
| **Trên crop chuẩn bị sẵn (`Val`)** | `data/deep_quality_cls/val` (`n=327` crops từ `2` video) | `0.0%` | `0.9969` | `0.9969` | `1.0000` | `reports/charts/quality_deep_metrics.json` |
| **End-to-End (`YOLO11n-seg-tomato` + `EfficientNet-B0`)** | 2 video gốc (`fresh_08.mp4`: `144` frames, `rotten_07.mp4`: `193` frames, tổng `337` frames) | **`0.0%` (`0/337`)** | **`0.9970`** (`336/337`) | **`0.9970`** | — | `outputs/final_freeze_evaluation.json` |

*Ghi chú đối chứng 3 backbone (`reports/QUALITY_MODEL_COMPARISON.md`):* Trên cùng tập `Val` (`327` crops), `EfficientNet-B0` (`15.83 ms`, `15.58 MB`), `ResNet18` (`5.45 ms`, `42.71 MB`) và `MobileNetV3-Small` (`10.94 ms`, `5.93 MB`) đều đạt `1.0000` (bão hòa trên Val 2 video); giữ nguyên `quality_deep_best.pt`.

---

## 4. Kết quả tối ưu hiệu năng suy luận (`n = 120` ảnh Validation)

- **Tính tương đương:** `112/112` mẫu có mask khớp `100%` nhãn và xác suất (`max_prob_diff = 0.0`, `max_feat_diff = 0.0`).
- **Thực nghiệm lịch sử trước tinh gọn (Full API, kèm encode 4 PNG + JSON; không còn là endpoint hiện tại):** `343.22 ms` $\rightarrow$ **`190.92 ms`** Median (`P95 = 265.62 ms`), nhanh gấp **`1.80x`**, đạt mục tiêu `< 300 ms`.
- **Luồng Camera thực tế qua WebSocket (`/ws/realtime`, đo 30 lượt sau 5 lượt warm-up ở `640px` JPEG 0.8 sau khi bỏ khuyết tật):** **`207.96 ms`** Median (`Mean = 213.92 ms`, `P95 = 295.94 ms`, **`4.81 FPS`**).
- **Độ trễ `YOLO11n-seg-tomato + SoftVotingTop3` trên `1.996` mẫu Test:** `122.57 ms` Median / `205.45 ms` P95 (`outputs/final_freeze_evaluation.json`).

**Lưu ý:** FPS quy đổi từ độ trễ xử lý không bao gồm toàn bộ thời gian quét 10 khung hình, mạng và giao diện.
