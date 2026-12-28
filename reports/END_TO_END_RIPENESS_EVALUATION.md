> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# THỰC NGHIỆM 02 — ĐÁNH GIÁ PIPELINE PHÂN LOẠI ĐỘ CHÍN HIỆN TẠI

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

## 1. Câu hỏi nghiên cứu
Khi chạy đúng pipeline vận hành hiện tại (`YOLO11n-seg` $\rightarrow$ `INPAINT_TELEA` $\rightarrow$ 69 đặc trưng $\rightarrow$ `SoftVotingTop3`) mà **không dùng ground-truth mask**, hiệu năng phân loại độ chín trên tập Laboro Test (`1.996` crops) thay đổi như thế nào so với kết quả lịch sử trên mask cũ?

## 2. Mục tiêu thực nghiệm
Đo lường hiệu năng end-to-end thực tế của pipeline độ chín giai đoạn COCO, tách biệt hiệu năng trên **nhóm mẫu được hệ thống chấp nhận** với **toàn bộ mẫu**, và phân tích nguyên nhân suy giảm (nếu có).

## 3. Dữ liệu sử dụng
- Toàn bộ `1.996` crops thuộc tập Laboro Test (`data/splits/laboro_objects.csv`, từ `161` ảnh gốc: `UNRIPE=1.316`, `SEMI_RIPE=339`, `RIPE=341`).

## 4. Biến độc lập
- Toàn bộ pipeline suy luận học sâu (trong đó thành phần phân đoạn là `YOLO11n-seg` và tiền xử lý có `khu_choi_inpaint`, khác với mask dùng lúc huấn luyện `SoftVotingTop3`).

## 5. Biến phụ thuộc
- Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Precision/Recall/F1 từng lớp, Confusion Matrix, tỷ lệ `UNCERTAIN`, tỷ lệ phân đoạn thất bại, số mẫu hồi quy (trước đây đúng nay sai/UNCERTAIN).

## 6. Điều kiện kiểm soát
- Sử dụng đúng model đã lưu `models/ripeness_best_model.joblib` (không retrain, không chỉnh ngưỡng).
- Không dùng ground-truth mask trong bước suy luận; chạy qua `_du_doan_do_chin_tu_mask` (`nguong_tin_cay=0.38`, kiểm tra `_assess_image_quality`).

## 7. Chỉ số đánh giá
- Bộ chỉ số phân loại đa lớp của `scikit-learn` và `95% CI` bằng cluster bootstrap (500 lần lặp) theo `id_anh`.

## 8. Kết quả
Nguồn số liệu: `outputs/end_to_end_ripeness_test.json`, `outputs/end_to_end_ripeness_test_preds.csv`.

### 8.1. Tổng hợp toàn bộ mẫu vs Nhóm mẫu được chấp nhận

| Phạm vi đánh giá | Số mẫu | Accuracy (95% CI) | Balanced Acc | Macro F1 (95% CI) | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Toàn bộ mẫu** (tính cả `UNCERTAIN` là sai) | 1.996 | `0.6172` (`[0.5802, 0.6536]`) | `0.6392` | `0.7322` (`[0.7058, 0.7561]`) | `0.7349` |
| **Nhóm được chấp nhận** (`!is_uncertain`) | 1.358 (`68.04%`) | **`0.9072`** | **`0.8794`** | **`0.8723`** (`[0.8519, 0.8917]`) | **`0.9084`** |
| *Minh chứng lịch sử trên mask huấn luyện cũ* | *1.996* | *0.9474* | *0.9093* | *0.9112* | *0.9467* |

- **Tỷ lệ `UNCERTAIN`:** `31.96%` (`638 / 1.996` mẫu), trong đó **`637 / 638` mẫu là do mask rỗng từ `YOLO11n-seg`** (`31.91%`), chỉ `1` mẫu bị từ chối bởi quality gate.

### 8.2. Kết quả chi tiết từng lớp trên nhóm được chấp nhận (`n = 1.358`)

| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `UNRIPE` | `0.9726` | `0.9467` | `0.9595` | 826 |
| `SEMI_RIPE` | `0.7794` | `0.8391` | `0.8081` | 261 |
| `RIPE` | `0.8462` | `0.8524` | `0.8493` | 271 |

Biểu đồ Confusion Matrix: [confusion_matrix_end_to_end_ripeness.png](charts/confusion_matrix_end_to_end_ripeness.png).

### 8.3. Phân tích các trường hợp suy giảm (`regression_vs_old_mask`)
- Tổng số mẫu trước đây dự đoán đúng trên mask huấn luyện cũ nhưng nay sai hoặc rơi vào `UNCERTAIN`: **`682 / 1.996` mẫu**, phân bố theo lớp:
  - `UNRIPE`: **`519`** mẫu (chủ yếu do `YOLO11n-seg` không detect được trái xanh $\rightarrow$ `empty_mask`).
  - `RIPE`: **`93`** mẫu.
  - `SEMI_RIPE`: **`70`** mẫu (ngoài lỗi mask rỗng còn có sự giao thoa giữa `SEMI_RIPE` với `RIPE` (`25` mẫu) và `UNRIPE` (`17` mẫu) trên nhóm được chấp nhận).

## 9. Nhận xét
- Mô hình `SoftVotingTop3` vẫn hoạt động ổn định khi có mask (`Accuracy = 0.9072`, `Macro-F1 = 0.8723` trên `1.358` mẫu chấp nhận), nhưng giảm `~3.9%` Macro-F1 so với kết quả lịch sử (`0.9112`) do phân phối vùng mask của `YOLO11n-seg` + `khu_choi_inpaint` hơi khác so với mask `HYBRID_OR_GC` lúc huấn luyện.
- Suy giảm nghiêm trọng trên toàn bộ 1.996 mẫu (`Accuracy = 0.6172`) **bắt nguồn trực tiếp từ tỷ lệ mask rỗng `31.91%` của `YOLO11n-seg` pretrained COCO**, không phải do `SoftVotingTop3` mất khả năng phân loại.

## 10. Hạn chế và kết luận
- **Hạn chế:** Tập Laboro Test chứa nhiều ảnh crop nhỏ hoặc bị che khuất một phần trong nhà kính, khó hơn đáng kể so với ảnh 1 trái đặt gần camera khi demo thực tế.
- **Kết luận & đề xuất:** Cần trình bày trung thực cả hai con số (`0.6172` toàn bộ vs `0.9072` khi phân đoạn thành công) trong báo cáo, đồng thời kiến nghị hướng khắc phục ở bước phân đoạn (fine-tune `YOLO11n-seg` cho lớp cà chua) trước khi kết hợp lại 69 đặc trưng.
