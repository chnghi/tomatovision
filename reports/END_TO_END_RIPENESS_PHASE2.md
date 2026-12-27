> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# KIỂM ĐỊNH PHÂN LOẠI ĐỘ CHÍN PHASE 2 (`YOLO11n-seg-tomato` + `SoftVotingTop3`)

**Nguồn dữ liệu:** `outputs/end_to_end_ripeness_phase2.json`, `outputs/end_to_end_ripeness_phase2_test_preds.csv`.  
**Lưu ý phương pháp luận:** Tập Laboro Test (`1.996` crops) đã được quan sát ở Phase 1, nên không tuyên bố đây là tập chưa từng chạm tới; tuy nhiên toàn bộ việc lựa chọn checkpoint và đóng băng pipeline Phase 2 được thực hiện trên Train/Validation trước khi chạy một lần trên Test.

---

## 1. Kết quả End-to-End trên Validation (`n = 1.224`) và Test (`n = 1.996`)

| Tập & Phạm vi đánh giá | Số mẫu | Accuracy (95% CI) | Balanced Acc | Macro F1 (95% CI) | Weighted F1 | `UNCERTAIN` / Mask rỗng | Độ trễ (Median / P95) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Validation — Toàn bộ mẫu** | 1.224 | `0.8325` (`[0.8038, 0.8621]`) | `0.8216` | `0.8514` (`[0.8274, 0.8765]`) | `0.8771` | `9.89%` / `9.64%` | `274.18 ms` / `363.72 ms` |
| **Validation — Chấp nhận** | 1.103 | `0.9238` | `0.8927` | `0.8889` | — | — | — |
| **Test — Toàn bộ mẫu (Phase 2)** | 1.996 | **`0.8206`** (`[0.8002, 0.8398]`) | **`0.7966`** | **`0.8375`** (`[0.8136, 0.8575]`) | **`0.8706`** | **`11.32%`** / **`11.17%`** | `284.43 ms` / `396.16 ms` |
| **Test — Chấp nhận (Phase 2)** | 1.770 (`88.68%`) | **`0.9254`** | **`0.8848`** | **`0.8842`** | — | — | — |
| *Test — Toàn bộ mẫu (Phase 1, COCO)* | *1.996* | *0.6172* | *0.6392* | *0.7322* | *0.7349* | *31.96% / 31.91%* | — |
| *Test — Chấp nhận (Phase 1, COCO)* | *1.358 (`68.04%`)* | *0.9072* | *0.8794* | *0.8723* | *0.9084* | — | — |

### Kết quả từng lớp trên toàn bộ `1.996` mẫu Test (Phase 2)

| Lớp | Precision | Recall (tính cả mask rỗng) | F1-score | Support |
|---|---:|---:|---:|---:|
| `UNRIPE` | `0.9738` | `0.8457` | `0.9052` | 1.316 |
| `SEMI_RIPE` | `0.8037` | `0.7729` | `0.7880` | 339 |
| `RIPE` | `0.8738` | `0.7713` | `0.8193` | 341 |

Confusion Matrix trên nhóm được chấp nhận (`n = 1.770`): [confusion_matrix_ripeness_phase2.png](charts/confusion_matrix_ripeness_phase2.png).

---

## 2. Kết quả phân đoạn của `yolo11n-seg-tomato.pt` trên Test (`n = 1.996`)
- `IoU Mean`: **`0.7196`** (`95% CI: [0.7013, 0.7373]`) — tăng **`+0.1730`** so với Phase 1 (`0.5466`).
- `IoU Median`: **`0.8424`** (`+0.0370`), `Dice Mean`: **`0.7803`** (`+0.1943`), `Dice Median`: **`0.9144`**.
- `Tỷ lệ mask rỗng`: **`11.17%`** (`223 / 1.996`), giảm **`20.74%`** so với Phase 1 (`31.91%`).
- `Tỷ lệ bỏ sót UNRIPE`: **`12.69%`** (giảm gần **3 lần** so với `37.16%` ở Phase 1).

---

## 3. Đối chiếu với mục tiêu kỳ vọng & phân tích nguyên nhân

| Mục tiêu Phase 2 | Ngưỡng kỳ vọng | Kết quả đạt được (Test) | Đạt / Chưa đạt |
|---|---:|---:|---|
| Tỷ lệ mask rỗng | $\le 5.0\%$ | `11.17%` | Chưa đạt |
| IoU Mean | $\ge 0.80$ | `0.7196` (`Median = 0.8424`) | Chưa đạt (Mean) |
| Accuracy độ chín toàn bộ mẫu | $\ge 90.0\%$ | `82.06%` (`Chấp nhận = 92.54%`) | Chưa đạt |
| Macro-F1 độ chín toàn bộ mẫu | $\ge 0.85$ | `0.8375` (`Val = 0.8514`) | Gần đạt |

**Phân tích nguyên nhân:**
1. Mô hình được fine-tune trên **ảnh gốc nhiều trái (`imgsz=640`)**, nhưng khi chạy kiểm định pipeline trên bộ crop đơn trái lại suy luận ở **`imgsz=320, conf=0.25`** (theo đúng cấu hình tốc độ cao của backend hiện tại), khiến một số crop nhỏ hoặc bị cắt sát mép không đạt ngưỡng `conf=0.25` (`223` mẫu mask rỗng).
2. Khi mô hình phát hiện được mask (`88.68%` số mẫu), chất lượng phân loại đạt **`Accuracy = 92.54%`**, `Macro-F1 = 0.8842`, vượt hẳn ngưỡng `90%` và `0.85`.
3. Không thực hiện tinh chỉnh ngưỡng `conf` / `imgsz` dựa trên tập Test để giữ tính trung thực khoa học.
