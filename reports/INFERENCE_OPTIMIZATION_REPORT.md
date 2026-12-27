> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# BÁO CÁO TỐI ƯU HIỆU NĂNG SUY LUẬN (INFERENCE OPTIMIZATION)

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

**Nguồn dữ liệu:** `outputs/inference_optimization_benchmark.json` (`scripts/benchmark_inference_optimization.py`), biểu đồ: [inference_optimization_comparison.png](charts/inference_optimization_comparison.png).
**Môi trường đo:** `Windows 10`, CPU `16` luồng, GPU `NVIDIA GeForce RTX 5060 Laptop GPU`, `max_size=320`, `YOLO11n-seg-tomato` (`imgsz=320, conf=0.20`).

---

## 1. Phân tích nguyên nhân nghẽn cổ chai & các tối ưu đã thực hiện

1. **Khảo sát `n_jobs` của `ExtraTrees` khi suy luận 1 mẫu đơn lẻ (trên `120` mẫu Validation):**
   - `n_jobs = -1`: `ET_med = 55.69 ms` (`SoftVoting 1-call = 69.63 ms`, `Double-call = 140.53 ms`).
   - `n_jobs = 2`: `ET_med = 57.48 ms` (`1-call = 71.56 ms`).
   - `n_jobs = 4`: `ET_med = 58.54 ms` (`1-call = 72.26 ms`).
   - **`n_jobs = 1` (Đã chọn):** `ET_med = 23.42 ms` (`1-call = 36.89 ms`).
   - *Nguyên nhân:* Khi suy luận từng ảnh đơn lẻ (`batch=1`), chi phí khởi tạo và đồng bộ worker pool `joblib` ở `n_jobs=-1/2/4` lớn hơn nhiều so với thời gian duyệt 300 cây trên 1 vector 69 chiều. Chuyển `n_jobs=1` trong RAM khi nạp model (`toi_uu_suy_luan_don_le` trong `ripeness.py`) không làm thay đổi checkpoint gốc.
2. **Loại bỏ gọi kép `predict()` + `predict_proba()`:**
   - Trước tối ưu, `_du_doan_do_chin_tu_mask` (`pipeline.py`) và `predict_crop` (`ripeness.py`) gọi cả `predict(vec)` lẫn `predict_proba(vec)` trên cùng 1 vector, khiến `SoftVotingTop3` chạy 2 lần. Sau tối ưu chỉ gọi `predict_proba(vec)[0]` 1 lần và lấy `argmax`.
3. **Tái sử dụng ảnh đã khử chói `INPAINT_TELEA`:**
   - Trong giai đoạn đo trước tinh gọn, `pipeline.py` và `main.py` chỉ gọi `khu_choi_inpaint(anh, mask)` 1 lần và truyền kết quả `anh_sach` sang cả `_du_doan_do_chin_tu_mask` lẫn `phat_hien_khuyet_tat(..., img_inpaint=anh_sach)`, loại bỏ lần inpaint lặp lại.

---

## 2. Kiểm định tính tương đương (`n = 120` ảnh Validation, `112` ảnh có mask)

| Chỉ tiêu kiểm định | Kết quả |
|---|---|
| Khớp nhãn độ chín (`ripeness_label_match`) | **`112 / 112` (`100%`)** |
| Khớp nhãn chất lượng (`quality_label_match`) | **`112 / 112` (`100%`)** |
| Sai số tuyệt đối lớn nhất của xác suất độ chín | **`0.0`** |
| Sai số tuyệt đối lớn nhất của 69 đặc trưng | **`0.0`** |
| Sai số số pixel mask | **`0` px** |
| Sai số tỷ lệ khuyết tật (`ty_le_pct`) | **`0.0%`** |

---

## 3. Bảng so sánh thời gian Trước và Sau tối ưu (`n = 120` ảnh, có `5` lượt warm-up)

| Công đoạn | Trước tối ưu (Mean / Median / P95 ms) | Sau tối ưu (Mean / Median / P95 ms) | Mức cải thiện (Median) |
|---|---:|---:|---:|
| `YOLO11n-seg-tomato` | `31.41` / `27.95` / `70.12` | `28.74` / `27.90` / `33.41` | Tương đương |
| `INPAINT_TELEA` | `22.20` / `13.28` / `83.08` | `23.25` / `13.94` / `95.10` | Tương đương |
| Trích xuất 69 đặc trưng | `20.23` / `22.51` / `29.45` | `20.85` / `23.24` / `29.75` | Tương đương |
| **`SoftVotingTop3`** | `210.36` / **`209.52`** / `248.78` | `67.82` / **`67.82`** / `80.10` | **Nhanh gấp `3.09x`** |
| `EfficientNet-B0` | `21.90` / `22.02` / `24.64` | `22.20` / `22.11` / `25.23` | Tương đương |
| **Hình học + Khuyết tật** | `38.82` / **`28.69`** / `119.15` | `14.39` / **`15.80`** / `19.45` | **Nhanh gấp `1.82x`** |
| Mã hóa 4 PNG base64 + JSON | `15.09` / `16.96` / `20.96` | `15.32` / `16.95` / `21.45` | Tương đương |
| **Tổng Pipeline (Full API)** | `360.16` / **`343.22`** / `532.42` | `192.72` / **`190.92`** / **`265.62`** | **Nhanh gấp `1.80x` (< 300 ms)** |
| **Luồng Camera (`/ws/realtime`)** | `344.93` / `326.74` (`3.06 FPS`) | `177.26` / **`174.51` (`5.73 FPS`)** | **Tăng `1.87x` FPS** |
