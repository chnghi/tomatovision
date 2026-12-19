# Kết quả thực nghiệm phân loại chất lượng bề mặt (TV-08)

## 1. Dữ liệu và giao thức

- Nguồn dữ liệu: Quality Grading – Original (đã lọc ảnh một trái trong TV-01, không dùng ảnh tăng cường).
- Tệp phân chia cố định: `data/splits/quality_split.csv` (seed 42, chia theo 41 nhóm).
- Số lượng mẫu: Train 756 (588 Fresh, 168 Rotten); Validation 166 (128 Fresh, 38 Rotten); Test 168 (134 Fresh, 34 Rotten).
- Tiền xử lý và tách vùng: resize cạnh dài tối đa 320 px, tách mask quả bằng `lab` (Otsu kênh Chroma Lab + hình thái học + vùng lớn nhất), mọi đặc trưng màu/GLCM/LBP chỉ tính trong mask quả.
- Chọn đặc trưng và siêu tham số hoàn toàn trên tập Validation; tập Test chỉ đánh giá một lần sau khi khóa mô hình.

## 2. So sánh nhóm đặc trưng trên tập Validation

| Nhóm đặc trưng | Số đặc trưng | Cấu hình SVM tốt nhất | Val Accuracy | Val Macro-F1 | Val Recall Rotten |
|---|---:|---|---:|---:|---:|
| Chỉ màu (HSV/Lab) | 18 | `rbf, C=3.0, cw=none` | 87.35% | 77.76% | 47.37% |
| Màu + Kết cấu (GLCM/LBP/Độ nhám) | 44 | `rbf, C=3.0, cw=none` | 93.98% | 90.75% | 76.32% |
| Màu + Kết cấu + Vùng nghi ngờ | 48 | `rbf, C=3.0, cw=none` | 93.37% | 89.94% | 76.32% |

![So sánh nhóm đặc trưng trên Validation](quality_ablation.png)

## 3. Kết quả đánh giá trên tập Test (sau khi khóa mô hình)

- Mô hình chọn: `SVM_RBF_C3.0_cw-none_color_texture`.
- Accuracy: **95.83%**
- Macro-F1: **93.32%**
- Lớp Fresh: Precision 96.35%, Recall 98.51%, F1 97.42%.
- Lớp Rotten: Precision 93.55%, Recall 85.29%, F1 89.23%.
- Số mẫu dự đoán sai trên Test: 7/168 (chi tiết lưu tại `reports/quality_misclassified.csv`).
- Thời gian xử lý trung bình: 22.13 ms/ảnh (trích đặc trưng 22.10 ms, suy luận SVM 0.036 ms).

### Confusion Matrix (Test)

| Thực tế \ Dự đoán | Fresh | Rotten |
|---|---:|---:|
| Fresh | 132 | 2 |
| Rotten | 5 | 29 |

![Confusion Matrix Test](quality_confusion_matrix.png)

## 4. Giới hạn cần lưu ý

- Quality Grading gốc không có mã định danh từng trái; theo báo cáo TV-01 vẫn tồn tại 82 cặp gần trùng khác tập (63 cặp chưa duyệt), nên kết quả Test có thể chịu ảnh hưởng rò rỉ dữ liệu nhất định.
- Mô hình chỉ phân loại Fresh/Rotten theo nhãn nguồn trên mặt quả nhìn thấy, không mặc định đồng nhất với nhãn Reject của Tomato Fruits.
