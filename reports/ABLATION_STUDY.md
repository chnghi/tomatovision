> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# THỰC NGHIỆM 03 — NGHIÊN CỨU PHÂN TÍCH ĐÓNG GÓP (ABLATION STUDY)

Tài liệu này tổng hợp 3 thực nghiệm Ablation Study nhằm đánh giá đóng góp riêng lẻ của từng nhóm đặc trưng, xử lý phản quang (`INPAINT_TELEA`) và cơ chế kết hợp mô hình (`SoftVotingTop3`).

---

## Phần A — Đóng góp của từng nhóm đặc trưng (69 đặc trưng)

### 1. Câu hỏi nghiên cứu
Mỗi nhóm đặc trưng (màu sắc, hình dạng, kết cấu gradient) đóng góp bao nhiêu vào hiệu năng phân loại độ chín cà chua của `SoftVotingTop3`?

### 2. Mục tiêu thực nghiệm
Đo sự thay đổi `Accuracy`, `Balanced Accuracy` và `Macro-F1` trên tập Validation khi lần lượt loại bỏ hoặc kết hợp từng nhóm đặc trưng mà không chạm vào tập Test.

### 3. Dữ liệu sử dụng
`outputs/ripeness_features.csv`: tập Train (`6.557` crops, `514` ảnh gốc) để fit mô hình và tập Validation (`1.224` crops, `129` ảnh gốc) để đánh giá.

### 4. Biến độc lập
Tập con đặc trưng theo phân loại chính xác từ `backend/vision/features.py`:
- **Màu sắc thuần (`62` đặc trưng):** toàn bộ `COLOR_FEATURE_COLUMNS` trừ `grad_mag_mean`, `grad_mag_std` (gồm thống kê RGB, Circular HSV, CIELAB, tỷ lệ 6 vùng màu, phân vị $a^*/b^*$, chênh lệch $R-G$, tâm–viền $a^*$, histogram $H$ và $a^*$).
- **Kết cấu/Biên (`2` đặc trưng):** `grad_mag_mean`, `grad_mag_std` (độ lớn gradient Sobel $3\times 3$).
- **Hình dạng (`5` đặc trưng, `SHAPE_FEATURE_COLUMNS`):** `area_px`, `area_ratio`, `circularity`, `aspect_ratio`, `solidity`.

### 5. Biến phụ thuộc
`Val Accuracy`, `Val Balanced Accuracy`, `Val Macro-F1`.

### 6. Điều kiện kiểm soát
Sử dụng đúng kiến trúc và siêu tham số cố định của `SoftVotingTop3` (`ExtraTrees + HistGradientBoosting + Calibrated SVM`, `RANDOM_STATE=42`), không ghi đè `models/ripeness_best_model.joblib`.

### 7. Chỉ số đánh giá
`Val Accuracy`, `Val Balanced Accuracy`, `Val Macro-F1`.

### 8. Kết quả
Nguồn: `outputs/ablation_study_results.json`, biểu đồ: [ablation_features.png](charts/ablation_features.png).

| Cấu hình đặc trưng | Số chiều | Val Accuracy | Val Balanced Acc | Val Macro-F1 |
|---|---:|---:|---:|---:|
| Chỉ hình dạng | 5 | `0.6176` | `0.3377` | `0.2672` |
| Chỉ màu sắc | 62 | `0.9322` | `0.8981` | `0.8971` |
| Màu sắc + Kết cấu | 64 | `0.9322` | `0.8975` | `0.8968` |
| Màu sắc + Hình dạng | 67 | `0.9338` | `0.8990` | `0.8988` |
| **Toàn bộ 69 đặc trưng** | **69** | **`0.9395`** | **`0.9103`** | **`0.9092`** |

### 9. Nhận xét
- Đặc trưng **hình dạng đơn lẻ (`5` chiều)** gần như không phân biệt được độ chín (`Macro-F1 = 0.2672`), xác nhận giả thuyết sinh học rằng độ chín cà chua phụ thuộc chủ yếu vào sắc tố màu sắc (`Macro-F1 = 0.8971`).
- Tuy nhiên, khi kết hợp đầy đủ cả 3 nhóm (`69` đặc trưng), `Val Macro-F1` tăng thêm **`+0.0121`** (`0.8971` $\rightarrow$ `0.9092`) và `Val Balanced Accuracy` tăng **`+0.0122`**, cho thấy kích thước tương đối và độ mịn biên/bề mặt bổ trợ tốt cho các ca ranh giới `SEMI_RIPE`.

### 10. Hạn chế và kết luận
Kết quả thực nghiệm trên tập Validation khẳng định việc giữ đủ 69 đặc trưng là có cơ sở thực nghiệm vững chắc.

---

## Phần B — Đóng góp của xử lý phản quang (`INPAINT_TELEA`)

### 1. Câu hỏi nghiên cứu
Việc khử chói bằng `khu_choi_inpaint` (`S <= 115, V >= 175`, `INPAINT_TELEA`) trước khi trích 69 đặc trưng có cải thiện độ chính xác phân loại độ chín trên tập Validation hay không?

### 2. Mục tiêu thực nghiệm
So sánh trực tiếp hai cấu hình (không khử chói vs có khử chói) trên cùng mask `YOLO11n-seg` và cùng checkpoint `SoftVotingTop3`.

### 3. Dữ liệu sử dụng
`866` crops có mask hợp lệ trong tập Validation (`data/splits/laboro_objects.csv`, tổng 1.224 crops), tách thành `807` ảnh có pixel thỏa ngưỡng chói và `59` ảnh không có pixel chói.

### 4. Biến độc lập
Bật hoặc tắt `khu_choi_inpaint(anh, mask)`.

### 5. Biến phụ thuộc
`Val Accuracy`, `Val Macro-F1`, số mẫu thay đổi nhãn dự đoán.

### 6. Điều kiện kiểm soát
Giữ nguyên mask từ `phan_doan_deep(anh)`, giữ nguyên checkpoint `models/ripeness_best_model.joblib`.

### 7. Chỉ số đánh giá
`Accuracy` và `Macro-F1` trên toàn bộ `866` mẫu và riêng từng nhóm (có chói vs không chói).

### 8. Kết quả
Nguồn: `outputs/ablation_study_results.json`.

| Nhóm ảnh Validation | Số mẫu (`n`) | Không Inpaint (Acc / Macro-F1) | Có `INPAINT_TELEA` (Acc / Macro-F1) |
|---|---:|---:|---:|
| Toàn bộ mẫu có mask | 866 | **`0.9134` / `0.8874`** | `0.9111` / `0.8837` |
| Nhóm có pixel thỏa ngưỡng chói | 807 | **`0.9170` / `0.8904`** | `0.9145` / `0.8863` |
| Nhóm không có pixel chói | 59 | `0.8644` / `0.8452` | `0.8644` / `0.8452` |

- Tổng số mẫu thay đổi nhãn giữa hai cấu hình: **`8 / 866` mẫu (`0.92%`)**.

### 9. Nhận xét
- Trên tập ảnh ngoài trời Laboro, ngưỡng `S <= 115, V >= 175` kích hoạt trên tới `807 / 866` ảnh (`93.2%`), khiến `INPAINT_TELEA` nội suy cả những vùng sáng tự nhiên không phải đốm bóng đèn, làm `Macro-F1` giảm nhẹ `0.0037` (`0.8874` $\rightarrow$ `0.8837`).
- Điều này chứng minh **xử lý phản quang không mặc định cải thiện kết quả trên mọi tập dữ liệu**: nó hữu ích trong phòng kín có đốm đèn LED gắt, nhưng cần siết chặt ngưỡng (`V` cao hơn, `S` thấp hơn) nếu áp dụng đại trà trên ảnh ngoài trời.

### 10. Hạn chế và kết luận
Do ảnh hưởng rất nhỏ (`< 0.4%` Macro-F1, `8/866` mẫu đổi nhãn), không cần loại bỏ `khu_choi_inpaint` khỏi demo trong nhà ngay lập tức, nhưng cần nêu rõ đánh đổi này trong báo cáo.

---

## Phần C — Đóng góp của Ensemble Learning (`SoftVotingTop3`)

### 1. Câu hỏi nghiên cứu
Kết hợp 3 mô hình `ExtraTrees + HistGradientBoosting + Calibrated SVM` bằng `Soft Voting` có cải thiện hiệu năng so với từng mô hình thành phần đơn lẻ hay không?

### 2. Mục tiêu & Dữ liệu sử dụng
Tận dụng kết quả đã xác minh trên cùng tập Laboro (`Train=6.557`, `Val=1.224`, `Test=1.996`) và cùng 69 đặc trưng (`outputs/model_comparison.csv`, `outputs/classification_metrics.json`), không huấn luyện lại.

### 3. Kết quả đối chiếu

| Mô hình | Val Macro-F1 | Val Bal. Acc | Test Accuracy | Test Macro-F1 | Thời gian Test (ms / 1.996 mẫu) |
|---|---:|---:|---:|---:|---:|
| `ExtraTrees` | `0.8957` | `0.8968` | `0.9359` | `0.8950` | `168.42 ms` |
| `HistGradientBoosting` | `0.8957` | `0.8959` | `0.9459` | `0.9090` | `67.84 ms` |
| `Calibrated SVM` | `0.8953` | `0.9050` | `0.9429` | `0.9057` | `383.97 ms` |
| **`SoftVotingTop3`** | **`0.9052`** | **`0.9059`** | **`0.9474`** | **`0.9112`** | **`697.23 ms`** |

### 4. Nhận xét & Kết luận
- **Khi nào cải thiện:** Trên Validation, `SoftVotingTop3` tăng `Macro-F1` lên `+0.0095` (`0.8957` $\rightarrow$ `0.9052`), và trên Test tăng lên `0.9112`, nhờ kết hợp 3 họ thuật toán có sai số không tương quan hoàn toàn (cây ngẫu nhiên, gradient boosting, biên phi tuyến RBF).
- **Khi nào không cải thiện / đánh đổi:** Chi phí suy luận tăng gấp ~10 lần so với `HistGradientBoosting` đơn lẻ (`697.23 ms` vs `67.84 ms` cho 1.996 mẫu; hoặc ~`234 ms` mỗi lượt gọi đơn lẻ do overhead của scikit-learn pipeline). Với tác vụ yêu cầu FPS cao hơn độ chính xác, `HistGradientBoosting` đơn lẻ là phương án thay thế hợp lý.
