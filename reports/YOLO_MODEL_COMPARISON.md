> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# THỰC NGHIỆM ĐỐI CHỨNG PHÂN ĐOẠN: PRETRAINED COCO vs FINE-TUNED TOMATO

**Nguồn dữ liệu:** `outputs/yolo_model_comparison.json`, `outputs/yolo_p2_val_crops.csv` (`scripts/evaluate_yolo_phase2.py`).

---

## 1. Quy tắc đánh giá công bằng giữa 2 mô hình
- **Mô hình A (`models/yolo11n-seg.pt`):** Pretrained COCO 80 lớp (không có lớp `tomato`), suy luận ở `imgsz=320, conf=0.25`, loại `cls_id == 0` (`person`). Không thể chạy `YOLO.val()` trực tiếp trên `data.yaml` 1 lớp `0: tomato` vì ID lớp không tương thích.
- **Mô hình B (`models/yolo11n-seg-tomato.pt`):** Fine-tuned 1 lớp `0: tomato`, suy luận ở cùng `imgsz=320, conf=0.25`, **không loại bỏ `cls_id == 0`** (vì `0` là `tomato`).
- Cả hai mô hình dùng chung thuật toán chọn mask (diện tích lớn nhất $\ge 1\%$ diện tích ảnh + `lay_vung_lon_nhat`) và cùng tập Validation (`1.224` crops / `129` ảnh gốc).

---

## 2. Kết quả đối chứng trên ảnh crop đơn trái Validation (`n = 1.224`, `129` ảnh gốc)

| Chỉ số | A. Pretrained COCO | B. Fine-tuned Tomato | Chênh lệch (B − A) |
|---|---:|---:|---:|
| `IoU Mean` (95% CI theo ảnh gốc) | `0.5703` (`[0.5306, 0.6108]`) | **`0.7366`** (`[0.7123, 0.7628]`) | **`+0.1663`** |
| `IoU Median` | `0.8165` | **`0.8532`** | `+0.0367` |
| `Dice Mean` / `Median` | `0.6118` / `0.8991` | **`0.7946`** / **`0.9208`** | `+0.1828` / `+0.0217` |
| `Boundary F1 Mean` | `0.3128` | **`0.3789`** | `+0.0661` |
| `Precision Mean` / `Recall Mean` | `0.6084` / `0.6334` | **`0.7844`** / **`0.8213`** | `+0.1760` / `+0.1879` |
| `Area Error Mean` | `0.4258` | **`0.2408`** | `-0.1850` (tốt hơn) |
| **Tỷ lệ mask rỗng** | **`29.25%`** (`358/1.224`) | **`9.64%`** (`118/1.224`) | **`-19.61%`** (giảm ~3 lần) |
| Tỷ lệ `IoU < 0.30` | `33.66%` (`412/1.224`) | **`12.99%`** (`159/1.224`) | **`-20.67%`** |
| Thời gian suy luận (Median / P95) | `25.71 ms` / `36.92 ms` | `25.88 ms` / `36.94 ms` | `+0.17 ms` (tương đương) |

### Tỷ lệ bỏ sót (mask rỗng) & IoU theo nhóm độ chín trên Validation

| Nhóm độ chín | `n` | Pretrained IoU Mean / Bỏ sót | Fine-tuned IoU Mean / Bỏ sót | Mức giảm bỏ sót |
|---|---:|---|---|---|
| `UNRIPE` | 756 | `0.5095` / **`36.24%`** | **`0.6935`** / **`12.30%`** | **`-23.94%`** |
| `SEMI_RIPE` | 216 | `0.6669` / `18.06%` | **`0.8045`** / **`4.17%`** | **`-13.89%`** |
| `RIPE` | 252 | `0.6698` / `17.86%` | **`0.8079`** / **`6.35%`** | **`-11.51%`** |

---

## 3. Kết quả trên ảnh gốc nhiều trái Validation (`n = 129`)
- **Tỷ lệ phát hiện được mask (`imgsz=320, conf=0.25`):**
  - Pretrained COCO: `76.74%` (`99 / 129` ảnh).
  - Fine-tuned Tomato: **`94.57%`** (`122 / 129` ảnh, tăng `+17.83%`).
- **Đánh giá chuẩn `YOLO.val(imgsz=640)` cho mô hình Fine-tuned (129 ảnh, 1.224 instances):**
  - `Mask mAP50 = 0.9223`, `Mask mAP50-95 = 0.7320`, `Mask Precision = 0.8924`, `Mask Recall = 0.8611`.

---

## 4. Biểu đồ & Minh họa trực quan
- So sánh chỉ số tổng hợp: [yolo_comparison_metrics.png](charts/yolo_comparison_metrics.png)
- Tỷ lệ bỏ sót theo độ chín: [yolo_miss_rate_by_ripeness.png](charts/yolo_miss_rate_by_ripeness.png)
- Mẫu thành công / thất bại: [yolo_p2_success.png](charts/yolo_p2_success.png), [yolo_p2_failures.png](charts/yolo_p2_failures.png)
