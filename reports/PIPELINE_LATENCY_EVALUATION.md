> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# THỰC NGHIỆM 04 — ĐO ĐỘ TRỄ TOÀN HỆ THỐNG (PIPELINE LATENCY)

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

## 1. Câu hỏi nghiên cứu
Độ trễ thực tế của từng công đoạn trong pipeline TomatoVision là bao nhiêu, và thành phần nào đang là nút thắt cổ chai ảnh hưởng đến tốc độ thời gian thực?

## 2. Mục tiêu thực nghiệm
Đo tách biệt thời gian xử lý (Mean, Median, P95) của 10 công đoạn từ lúc decode ảnh đến lúc serialize JSON/PNG, phân biệt rõ thời gian chạy 2 mô hình Deep Learning với toàn bộ pipeline.

## 3. Dữ liệu & Môi trường đo
Nguồn cấu hình ghi nhận tự động trong `outputs/pipeline_latency_v2.json`:
- **Số lượt đo:** `30` lượt liên tiếp (sau `5` lượt warm-up) trên 6 ảnh mẫu PNG kích thước chuẩn hóa đầu vào `max_size = 320`.
- **Phần cứng:** CPU `16` luồng, GPU `NVIDIA GeForce RTX 5060 Laptop GPU` (CUDA enabled).
- **Phiên bản phần mềm:** `Windows 10`, Python `3.11.9`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `ultralytics 8.4.250`, `opencv 5.1.0`, `scikit-learn 1.9.1`.

## 4. Biến độc lập
Các công đoạn tuần tự trong pipeline học sâu (`backend/vision/pipeline.py`).

## 5. Biến phụ thuộc
Thời gian thực thi từng công đoạn (`ms`) ở mức Mean, Median (P50) và P95.

## 6. Điều kiện kiểm soát
Thực hiện warm-up 5 lượt để nạp sẵn model và khởi tạo CUDA context; chạy độc lập không song song tác vụ GPU khác.

## 7. Chỉ số đánh giá
Mean (ms), Median (ms), P95 (ms).

## 8. Kết quả
Nguồn: `outputs/pipeline_latency_v2.json`, biểu đồ: [pipeline_latency_breakdown.png](charts/pipeline_latency_breakdown.png).

| Công đoạn | Mean (ms) | Median (ms) | P95 (ms) | Tỷ trọng (theo Median) |
|---|---:|---:|---:|---:|
| 1. Decode ảnh (`cv2.imdecode`) | `2.70` | `2.83` | `3.44` | `0.6%` |
| 2. Tiền xử lý (`resize_anh` 320px) | `0.01` | `0.01` | `0.01` | `0.0%` |
| 3. Phân đoạn (`YOLO11n-seg`) | `27.30` | `26.50` | `36.46` | `5.9%` |
| 4. Khử phản quang (`INPAINT_TELEA`) | `50.16` | `61.15` | `67.27` | `13.6%` |
| 5. Trích xuất 69 đặc trưng | `19.35` | `20.93` | `25.27` | `4.6%` |
| 6. Phân loại độ chín (`SoftVotingTop3`) | `238.99` | **`233.85`** | **`259.24`** | **`51.9%`** |
| 7. Phân loại chất lượng (`EfficientNet-B0`) | `21.89` | `21.87` | `23.57` | `4.9%` |
| 8. Phân tích hình học 2D | `0.72` | `0.73` | `0.79` | `0.2%` |
| 9. Phát hiện khuyết tật bề mặt | `67.21` | `78.63` | `88.08` | `17.5%` |
| 10. Mã hóa 4 ảnh PNG base64 + JSON | `18.23` | `20.37` | `22.40` | `4.5%` |
| **Tổng 2 mô hình Deep Learning (`3 + 7`)** | — | **`48.42`** | **`59.12`** | **`10.8%`** |
| **Tổng toàn bộ Pipeline End-to-End** | **`446.55`** | **`450.28`** | **`488.79`** | **`100%`** |

## 9. Nhận xét
- **Hai mô hình Deep Learning (`YOLO11n-seg` + `EfficientNet-B0`) chạy rất nhanh trên GPU** (`48.42 ms` Median, tương đương `~20.6 FPS`).
- **Nút thắt cổ chai lớn nhất của toàn hệ thống lại là `SoftVotingTop3`** (`233.85 ms` Median, chiếm **`51.9%`** tổng thời gian), nguyên nhân do khi gọi dự đoán 1 mẫu đơn lẻ, `ExtraTrees(n_jobs=-1)` và `CalibratedClassifierCV` phát sinh chi phí đồng bộ đa luồng và biến đổi scikit-learn cao hơn nhiều so với chạy batch.
- Tiếp theo là hai bước xử lý ảnh CPU theo pixel: `defects` (`78.63 ms`) và `inpaint` (`61.15 ms`).
- Trong chế độ **WebSocket `/ws/realtime`**, hệ thống không chạy `geometry` và không mã hóa 4 ảnh PNG base64, nên tổng thời gian thực tế chỉ còn khoảng `~350–400 ms/khung hình` (`~2.5 FPS` khi tuần tự với `SoftVotingTop3`).

## 10. Hạn chế và kết luận
- **Hạn chế:** Phép đo được thực hiện trên laptop có GPU RTX 5060; trên máy chỉ có CPU, thời gian chạy `YOLO11n-seg` và `EfficientNet-B0` sẽ tăng lên đáng kể.
- **Kết luận & hướng tối ưu:** Nếu muốn tăng tốc độ WebSocket lên trên `10 FPS`, điểm cần tối ưu trước tiên không phải là thay thế `YOLO11n-seg` hay `EfficientNet-B0`, mà là đặt `n_jobs=1` khi suy luận 1 mẫu cho `ExtraTrees` hoặc rút gọn bước `inpaint`/`defects` ở luồng realtime.

Tên tệp JSON cục bộ lịch sử được giữ nguyên để đối chiếu với kết quả đã đo.
