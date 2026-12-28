> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# Báo cáo chuẩn bị dữ liệu – TV-01

## 1. Kiểm kê dữ liệu

- Tổng số tệp ảnh: 18.590.
- Số ảnh lỗi: 0.
- Số nhóm trùng SHA-256: 1.631.
- Số bản sao dư: 3.313.
- Số nhóm xung đột nhãn Tomato Fruits: 3.

Dữ liệu gốc được giữ nguyên. Các mẫu không phù hợp được loại khỏi danh sách thực nghiệm.

## 2. Laboro Tomato

| Nhãn | Train | Validation | Test | Tổng |
|---|---:|---:|---:|---:|
| Ripe | 1078 | 252 | 341 | 1671 |
| Semi-ripe | 1101 | 216 | 339 | 1656 |
| Unripe | 4378 | 756 | 1316 | 6450 |
| Tổng | 6557 | 1224 | 1996 | 9777 |

- Số ảnh gốc: 804.
- Đã chuyển Polygon thành mask.
- Đã xử lý hướng ảnh EXIF.
- Số lỗi kiểm tra ảnh và mask: 0.
- Không phát hiện trùng SHA-256 giữa các tập.
- Không phát hiện cặp gần trùng với ngưỡng Hamming bằng 6 giữa các tập.

## 3. Quality Grading

Đã duyệt thủ công 1986 ảnh và giữ lại 1090 ảnh chứa một trái.

| Nhãn | Train | Validation | Test | Tổng |
|---|---:|---:|---:|---:|
| Fresh | 588 | 128 | 134 | 850 |
| Rotten | 168 | 38 | 34 | 240 |
| Tổng | 756 | 166 | 168 | 1090 |

Tỷ lệ chia thực tế: 69,36% / 15,23% / 15,41%.

Dữ liệu được chia theo 41 nhóm với seed 42.

Không phát hiện trùng đường dẫn hoặc SHA-256 giữa các tập.

Trong 82 cặp nghi ngờ gần trùng giữa các tập:
- 11 cặp được đánh giá là khác nhau.
- 8 cặp không đủ căn cứ xác định.
- 63 cặp chưa được duyệt.

Giữ nguyên phương án chia dữ liệu và ghi nhận nguy cơ rò rỉ còn tồn tại.

## 4. Tomato Fruits

Sau khi loại bản sao và xung đột nhãn:

- Ripe: 797 ảnh.
- Unripe: 93 ảnh.
- Reject: 666 ảnh.
- Tổng: 1556 ảnh.

Sử dụng cho thực nghiệm xử lý ảnh và phân tích hình học. Không sử dụng làm nguồn chính để huấn luyện và đánh giá SVM.

## 5. Maturity Detection

- Immature: 433 ảnh.
- Mature: 498 ảnh.
- Tổng: 931 ảnh.

Dùng để kiểm thử bổ sung khi xác minh được tính tương thích của nhãn.

## 6. Giới hạn

- Chưa xác định chính xác mã định danh từng trái.
- Chưa loại bỏ hoàn toàn nguy cơ rò rỉ dữ liệu.
- Chưa có kích thước vật lý chuẩn.
- Chưa có nhãn mask vùng khuyết tật.
- Không sử dụng ảnh tăng cường trong thực nghiệm baseline.