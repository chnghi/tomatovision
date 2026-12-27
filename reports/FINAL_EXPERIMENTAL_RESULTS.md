# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM CUỐI CÙNG (FINAL EXPERIMENTAL RESULTS)

Tài liệu này tổng hợp các số liệu chính thức đã đóng băng để đưa vào báo cáo Word, phân tách rạch ròi theo từng bộ dữ liệu, phạm vi đánh giá và nguồn minh chứng.

---

## 1. Tiến trình cải tiến phân đoạn (`YOLO11n-seg`) trên Laboro Test (`n = 1.996` crops, `161` ảnh gốc)

| Phiên bản mô hình phân đoạn | `IoU Mean` (95% CI) | `IoU Median` | `Dice Mean` / `Median` | `Boundary F1` | Tỷ lệ mask rỗng | Bỏ sót `UNRIPE` | Nguồn minh chứng |
|---|---:|---:|---:|---:|---:|---:|---|
| Phase 1: Pretrained COCO (`yolo11n-seg.pt`, `conf=0.25`) | `0.5466` (`[0.5153, 0.5799]`) | `0.8054` | `0.5860` / `0.8922` | `0.2992` | `31.91%` (`637`) | `37.16%` | `outputs/yolo_seg_test_summary.json` |
| Phase 2: Fine-tuned (`yolo11n-seg-tomato.pt`, `conf=0.25`) | `0.7196` (`[0.7013, 0.7373]`) | `0.8424` | `0.7803` / `0.9144` | `0.3647` | `11.17%` (`223`) | `12.69%` | `outputs/end_to_end_ripeness_phase2.json` |
| **Bản v2 cuối (`YOLO11n-seg v2`, `conf=0.35`, toàn bộ `1.996` crops)** | **`0.7932`** (`[0.7836, 0.8029]`) | **`0.8537`** | **`0.8669` / `0.9211`** | **`0.3971`** | **`0.75%` (`15`)** | Bỏ sót bệnh `0.50%` (`N=200`) | `outputs/final_freeze_evaluation_v2.json` |

---

## 2. Kết quả phân loại độ chín (`SoftVotingTop3`) trên Laboro Test (`n = 1.996` crops)

| Phiên bản đánh giá | Accuracy (Toàn bộ) | Balanced Acc (Toàn bộ) | Macro-F1 (Toàn bộ) | `UNCERTAIN` | Accuracy (Chấp nhận) | Macro-F1 (Chấp nhận) | Nguồn minh chứng |
|---|---:|---:|---:|---:|---:|---:|---|
| **Bản v2 chuẩn hóa (`HistGradientBoosting`, 66 đặc trưng, 2,68 MB, `max_feat_diff=0.0`)** | **`0.9499`** (mask GT chuẩn hóa 320px + khử chói v2) | — | **`0.9130`** (Val F1 `0.9157`) | — | Đối chứng `color_only`: Acc `0.9499`, Val F1 `0.9109` | — | `outputs/phase2_out/classification_metrics_v2.json` |
| Phase 1 End-to-End (COCO, `conf=0.25`) | `0.6172` | `0.6392` | `0.7322` | `31.96%` | `0.9072` (`1.358/1.996`) | `0.8723` | `outputs/end_to_end_ripeness_test.json` |
| Phase 2 End-to-End (Fine-tuned, `conf=0.25`) | `0.8206` | `0.7966` | `0.8375` | `11.32%` | `0.9254` (`1.770/1.996`) | `0.8842` | `outputs/end_to_end_ripeness_phase2.json` |
| **Đóng băng cuối v3 (`YOLO-seg v2 + SoftVote_HGB_SVM v3`, `conf=0.35`, `8,21 MB`, 76 đặc trưng)** | **`0.9188`** (`[0.9056, 0.9309]`) | **`0.8950`** | **`0.8880`** (`[0.8691, 0.9051]`) | **`0.95%`** | **`0.9277` (`1.977/1.996`)** | **`0.8914`** | `reports/evidence/final_freeze_evaluation.json` |

Chi tiết 3 lớp của phiên bản đóng băng v3 trên toàn bộ `1.996` mẫu Test (`Weighted F1 = 0.9248`, độ trễ `P50 = 69.54 ms`, `P95 = 83.35 ms`):
- `UNRIPE` (`n=1.316`): Precision `0.9834`, Recall `0.9438`, F1 `0.9632`.
- `SEMI_RIPE` (`n=339`): Precision `0.7719`, Recall `0.8584`, F1 `0.8128` (tăng rõ nhờ 10 đặc trưng 4 góc phần tư + hiệu chuẩn ngưỡng Val).
- `RIPE` (`n=341`): Precision `0.8932`, Recall `0.8827`, F1 `0.8879`.
- Biểu đồ Confusion Matrix cuối: [final_ripeness_confusion_matrix.png](charts/final_ripeness_confusion_matrix.png).

---

## 3. Kết quả phân loại chất lượng (`EfficientNet-B0`, `models/quality_deep_best.pt`)

| Phạm vi đánh giá | Dữ liệu & Số mẫu | Tỷ lệ bị loại | Accuracy | Macro-F1 | ROC-AUC | Nguồn minh chứng |
|---|---|---:|---:|---:|---:|---|
| *Bản v1 cũ — Val 2 video (bão hòa)* | *`data/deep_quality_cls/val` (`n=327` crops, 2 video)* | *`0.0%`* | *`0.9969`* | *`0.9969`* | *`1.0000`* | *`reports/charts/quality_deep_metrics.json`* |
| **Bản v3 (`320×320`, 5 nguồn che nền `YOLO-seg v2`, gồm vết nhỏ 2–3mm) — Val** | `quality_v3_320/val` (`n=1.359`: `996` Fresh, `363` Rotten) | `0.0%` | `0.9669` | `0.9578` | `0.9850` | `reports/evidence/quality_v3_metrics.json` |
| **Bản v3 (`320×320`, 5 nguồn, 0 rò rỉ) — Test độc lập @ `0,6588` (tối ưu F1 lớp Rotten trên Val)** | `quality_v3_320/test` (`1.277` mẫu hợp lệ từ `1.280` xuất: `993` Fresh, `284` Rotten) | **`0.0%`** | **`0.9624`** | **`0.9461`** | **`0.9878`** | `reports/evidence/quality_v3_metrics.json` |

Chi tiết bản v2 trên `Test độc lập` (`1.134` crops, 8 nhóm bệnh + quả xanh/chín lành, đã lọc mờ/nhỏ `<48px`, khử near-duplicate `dHash Hamming <= 4` và che nền đen YOLO):
- `Fresh` (`n=936`): Precision `0.9797`, Recall `0.9808`, F1 `0.9802` (`918` đúng, `18` báo nhầm Hư).
- `Rotten` (`n=198`): Precision `0.9086`, Recall `0.9040`, F1 `0.9063` (`179` bắt đúng, `19` bỏ sót).
- Ma trận nhầm lẫn: [quality_v2_confusion_matrix.png](../outputs/quality_v2_final/quality_v2_confusion_matrix.png).

*Đối chứng 3 backbone trên cùng bộ mới (`Val 1.189`, `Test độc lập 1.134`, nguồn `outputs/quality_backbone_comparison_v2.json`):*
- `EfficientNet-B0`: Val Macro-F1 **`0.9537`** (cao nhất trên Val — được chọn triển khai), Test Acc `96.74%`, Test Macro-F1 `0.9433`, ROC-AUC `0.9923`, P50 `10.96 ms`, `15.59 MB`.
- `ResNet18`: Val Macro-F1 `0.9486`, Test Acc `97.18%`, Test Macro-F1 `0.9518`, ROC-AUC `0.9945`, P50 `3.66 ms`, `42.71 MB`.
- `MobileNetV3-Small`: Val Macro-F1 `0.9422`, Test Acc `97.35%`, Test Macro-F1 `0.9541`, ROC-AUC `0.9956`, P50 `6.87 ms`, `5.93 MB`.

---

## 4. Kết quả tối ưu hiệu năng suy luận (`n = 120` ảnh Validation)

- **Tính tương đương:** `112/112` mẫu có mask khớp `100%` nhãn và xác suất (`max_prob_diff = 0.0`, `max_feat_diff = 0.0`).
- **Thực nghiệm lịch sử trước tinh gọn (Full API, kèm encode 4 PNG + JSON; không còn là endpoint hiện tại):** `343.22 ms` $\rightarrow$ **`190.92 ms`** Median (`P95 = 265.62 ms`), nhanh gấp **`1.80x`**, đạt mục tiêu `< 300 ms`.
- **Luồng realtime cuối v3 (`/api/v1/analyze-frame`, `400 px / 160 px` + `320×320` quality, đo 30 khung sau 5 khung warm-up trên `video_tong_hop.mp4`, `outputs/v3_full_benchmark.json`):** **`126.65 ms`** Median (`P95 = 187.74 ms`, **`7.90 FPS`**).
- **Độ trễ `YOLO11n-seg-tomato + SoftVotingTop3` trên `1.996` mẫu Test:** `122.57 ms` Median / `205.45 ms` P95 (`outputs/final_freeze_evaluation.json`).

**Lưu ý:** FPS quy đổi từ độ trễ xử lý không bao gồm toàn bộ thời gian quét 10 khung hình, mạng và giao diện.
