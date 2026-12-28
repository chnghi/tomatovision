> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# THỰC NGHIỆM 01 — ĐÁNH GIÁ PHÂN ĐOẠN `YOLO11n-seg`

## 1. Câu hỏi nghiên cứu
Mô hình phân đoạn `YOLO11n-seg` (pretrained COCO 80 lớp, chưa fine-tune trên cà chua) với cấu hình suy luận hiện tại (`imgsz=320`, `conf=0.25`) đạt chất lượng phân đoạn và tỷ lệ phát hiện như thế nào trên tập ảnh có ground-truth mask?

## 2. Mục tiêu thực nghiệm
Định lượng chính xác chất lượng phân vùng (`IoU`, `Dice`, `Boundary F1`, `Precision`, `Recall`, `Area Error`), tỷ lệ mask rỗng, tỷ lệ thất bại (`IoU < 0.30`) và độ trễ của `phan_doan_deep` trên hai phạm vi: ảnh crop đơn trái và ảnh gốc đa trái.

## 3. Dữ liệu sử dụng
- **Phạm vi 1 (Ảnh crop có ground-truth mask):** Toàn bộ `1.996` crops thuộc tập Laboro Test (`data/splits/laboro_objects.csv`, tách từ `161` ảnh gốc; `UNRIPE=1.316`, `SEMI_RIPE=339`, `RIPE=341`).
- **Phạm vi 2 (Ảnh gốc nhiều trái):** Toàn bộ `161` ảnh gốc Laboro Test (`data/raw/laboro_tomato/test/*.jpg`, không có ground-truth mask cho ảnh tổng).

## 4. Biến độc lập
- Loại ảnh đầu vào (ảnh crop đơn trái vs ảnh gốc nhiều trái) và nhóm độ chín (`UNRIPE`, `SEMI_RIPE`, `RIPE`).

## 5. Biến phụ thuộc
- `IoU`, `Dice`, `Boundary F1`, `Precision`, `Recall`, `Area Error`, tỷ lệ nhận diện thành công (mask khác rỗng), tỷ lệ mask rỗng, tỷ lệ `IoU < 0.30`, thời gian xử lý (Mean, Median, P95).

## 6. Điều kiện kiểm soát
- Checkpoint cố định `models/yolo11n-seg.pt` (`SHA256: 55ED65C5...`, `2.876.848` tham số, COCO 80 lớp).
- Resize ảnh đầu vào về `max_size=320`, resize ground-truth mask về cùng kích thước bằng `cv2.INTER_NEAREST`.
- Logic suy luận giữ nguyên trong `backend/vision/deep_seg.py`: `imgsz=320`, `conf=0.25`, loại lớp `0` (`person`), chọn mask có diện tích pixel lớn nhất ($\ge 1\%$ diện tích ảnh), lấy thành phần liên thông lớn nhất.
- Không loại bỏ các mẫu mask rỗng khỏi kết quả tổng hợp (`IoU = 0.0` khi mask rỗng và ground-truth khác rỗng).

## 7. Chỉ số đánh giá
Sử dụng trực tiếp `tinh_iou`, `tinh_dice`, `tinh_boundary_f1`, `sai_so_dien_tich` trong `backend/vision/metrics.py` và khoảng tin cậy `95% CI` bằng cluster bootstrap (500 lần lặp) theo `id_anh`.

## 8. Kết quả

### 8.1. Kết quả tổng hợp trên ảnh crop Laboro Test (`n = 1.996`, `161` ảnh gốc)
Nguồn số liệu: `outputs/yolo_seg_test_summary.json`, `outputs/yolo_seg_test.csv`.

| Chỉ số | Giá trị trên toàn bộ `1.996` crops |
|---|---:|
| IoU Mean (95% CI theo nhóm ảnh gốc) | `0.5466` (`[0.5153, 0.5799]`) |
| IoU Median | **`0.8054`** |
| Dice Mean / Median | `0.5860` / **`0.8922`** |
| Boundary F1 Mean | `0.2992` |
| Precision Mean / Recall Mean | `0.5787` / `0.6076` |
| Area Error Mean | `0.4404` |
| Tỷ lệ nhận diện thành công (mask $\neq \emptyset$) | `68.09%` (`1.359 / 1.996`) |
| Tỷ lệ mask rỗng | **`31.91%`** (`637 / 1.996`) |
| Tỷ lệ `IoU < 0.30` | `36.67%` (`732 / 1.996`) |
| Thời gian xử lý (Mean / Median / P95) | `26.44 ms` / `26.12 ms` / `31.86 ms` |

### 8.2. Kết quả phân theo nhóm độ chín (trên ảnh crop)

| Nhóm độ chín | Số mẫu (`n`) | IoU Mean | Dice Mean | Tỷ lệ mask rỗng |
|---|---:|---:|---:|---:|
| `UNRIPE` | 1.316 | `0.5036` | `0.5411` | **`37.16%`** |
| `SEMI_RIPE` | 339 | `0.6142` | `0.6559` | `23.01%` |
| `RIPE` | 341 | `0.6454` | `0.6898` | `20.53%` |

### 8.3. Kết quả trên ảnh gốc Laboro Test (`n = 161`)
- Tỷ lệ ảnh có ít nhất 1 vùng phân đoạn khác rỗng: **`78.88%`** (`127 / 161` ảnh), `21.12%` (`34 / 161`) ảnh trả về mask rỗng.
- Thời gian xử lý (Mean / Median / P95): `27.99 ms` / `27.58 ms` / `38.86 ms`.

### 8.4. Minh họa trực quan
- Trường hợp thành công: [yolo_seg_success.png](charts/yolo_seg_success.png)
- Trường hợp thất bại (`IoU < 0.30` hoặc mask rỗng): [yolo_seg_failures.png](charts/yolo_seg_failures.png)

## 9. Nhận xét
- Khi `YOLO11n-seg` nhận diện được đối tượng, đường biên và vùng phủ rất sạch (`IoU Median = 0.8054`, `Dice Median = 0.8922`).
- Tuy nhiên, do là mô hình **pretrained COCO 80 lớp (không có lớp `tomato`)** và suy luận ở `imgsz=320, conf=0.25`, tỷ lệ bỏ sót hoàn toàn (`mask rỗng`) lên tới `31.91%`, đặc biệt nghiêm trọng ở trái cà chua xanh `UNRIPE` (`37.16%`) vì màu xanh của trái gần với nền lá/tán cây.
- Trên ảnh gốc nhiều trái, cơ chế chọn `1 mask lớn nhất` chỉ tách được trái nổi bật nhất (đúng với thiết kế single-tomato hiện tại), nhưng vẫn có `21.12%` ảnh không vượt qua ngưỡng `conf=0.25`.

## 10. Hạn chế và kết luận
- **Hạn chế:** Ảnh gốc Laboro Test (`161` ảnh) không có ground-truth mask toàn ảnh nên chưa tính được IoU trên ảnh gốc; kết quả định lượng chỉ đại diện cho ảnh crop đơn trái.
- **Kết luận & đề xuất:** Không được phép tuyên bố `YOLO11n-seg` đã học riêng lớp cà chua. Nếu muốn giảm tỷ lệ mask rỗng từ `31.91%` xuống mức thấp, cần **fine-tune `YOLO11n-seg` trên dữ liệu phân đoạn cà chua** hoặc hạ ngưỡng `conf` / nâng `imgsz` sau khi kiểm chứng trên tập Validation.
