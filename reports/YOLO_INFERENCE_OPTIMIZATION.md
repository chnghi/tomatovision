> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# TỐI ƯU THAM SỐ SUY LUẬN & TÍCH HỢP `YOLO11n-seg-tomato`

**Nguồn dữ liệu:** `outputs/yolo_val_grid_search.json` (`scripts/optimize_yolo_inference.py`).  
**Ràng buộc tuân thủ:** Không huấn luyện lại, không sử dụng tập Test để chọn tham số; giữ nguyên kết quả Phase 1 & Phase 2 để chứng minh tiến trình cải tiến.

---

## 1. Khảo sát lưới tham số trên tập con Validation (`n = 180`, 60 mẫu/lớp, `seed = 42`)

| `imgsz` | `conf` | `IoU Mean` | `Dice Mean` | Tỷ lệ mask rỗng | `IoU < 0.30` | FP trên 10 ảnh nền | Bỏ sót `UNRIPE` | Thời gian Median / P95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 0.10 | `0.7730` | `0.8300` | `6.11%` | `10.00%` | `0.0` | `6.67%` | `35.02` / `84.64 ms` |
| 320 | 0.15 | `0.7703` | `0.8263` | `7.22%` | `10.56%` | `0.0` | `10.00%` | `35.36` / `45.54 ms` |
| **320** | **0.20** | **`0.7703`** | **`0.8263`** | **`7.22%`** | **`10.56%`** | **`0.0`** | **`10.00%`** | **`25.40` / `35.47 ms`** |
| 320 | 0.25 | `0.7668` | `0.8220` | `7.78%` | `11.11%` | `0.0` | `11.67%` | `23.91` / `30.37 ms` |
| 480 | 0.10 | `0.4400` | `0.5469` | `19.44%` | `27.78%` | `0.0` | `35.00%` | `23.36` / `76.87 ms` |
| 480 | 0.25 | `0.3488` | `0.4296` | `36.67%` | `43.89%` | `0.0` | `58.33%` | `30.78` / `42.07 ms` |
| 640 | 0.10 | `0.1571` | `0.2301` | `45.00%` | `68.33%` | `0.0` | `60.00%` | `27.09` / `86.75 ms` |
| 640 | 0.25 | `0.1039` | `0.1506` | `64.44%` | `78.89%` | `0.0` | `76.67%` | `24.29` / `36.11 ms` |

*Giải thích hiện tượng:* Mô hình được huấn luyện trên ảnh gốc đa trái (`3024×4032` $\rightarrow$ `640px`), nên mỗi trái cà chua chỉ chiếm kích thước vừa phải trong khung hình; khi suy luận trên ảnh crop đơn trái (trái chiếm đa số khung hình), `imgsz=320` khớp scale đặc trưng nhất, còn phóng lên `480`/`640` làm trái bị quá khổ so với phân phối scale lúc huấn luyện.

---

## 2. Đánh giá trên toàn bộ Validation (`n = 1.224` crops, `129` ảnh gốc)

| Cấu hình (`imgsz`, `conf`) | `IoU Mean` | `Dice Mean` | Tỷ lệ mask rỗng | `IoU < 0.30` | Bỏ sót `UNRIPE` / `SEMI_RIPE` / `RIPE` | Thời gian Median / P95 |
|---|---:|---:|---:|---:|---|---:|
| `(320, 0.10)` | `0.7528` | `0.8139` | `6.70%` | `10.54%` | `8.47%` / `2.78%` / `4.76%` | `24.00` / `33.86 ms` |
| **`(320, 0.20)` (Đã chọn)** | **`0.7424`** | **`0.8016`** | **`8.66%`** | **`12.09%`** | **`11.11%` / `4.17%` / `5.16%`** | **`24.57` / `35.98 ms`** |
| `(320, 0.25)` | `0.7366` | `0.7946` | `9.64%` | `12.99%` | `12.30%` / `4.17%` / `6.35%` | `24.75` / `37.06 ms` |

**Lý do chọn `imgsz=320, conf=0.20`:** Cân bằng giữa chất lượng phân đoạn (`IoU Mean = 0.7424`, `Dice Mean = 0.8016`), tốc độ (`24.57 ms` Median) và giữ ngưỡng tin cậy đủ chặt (`0.20`) để hạn chế bắt nhầm nền/vật thể nhiễu ngoài thực tế so với `0.10`.

---

## 3. Tích hợp & tác động lên các module liên quan
- Trong `backend/vision/deep_seg.py`: chuyển sang `models/yolo11n-seg-tomato.pt` (`SHA256: 6063005f...`), `imgsz=320`, `conf=0.20`, và **loại bỏ điều kiện bỏ qua `cls_id == 0`** (vì `0` là `tomato`).
- **Tác động lên `EfficientNet-B0` & `defects.py`:** Kiểm tra trên 4 video (`fresh_01`, `fresh_08`, `rotten_02`, `rotten_07`) cho thấy `fresh_01` và `fresh_08` giữ nguyên nhãn `Fresh` với `p_rotten` gần như không đổi (`0.0232` $\rightarrow$ `0.0185`; `0.1113` $\rightarrow$ `0.1111`), trong khi `rotten_02` và `rotten_07` (từng bị COCO bỏ sót thành `UNCERTAIN`) được phân đoạn chuẩn và nhận diện `Rotten` (`p_rotten = 0.9787` và `0.9773`).
- **Hạn chế:** Vì `yolo11n-seg-tomato.pt` chỉ có 1 lớp `0: tomato`, các vật thể tròn màu đỏ tương tự cà chua (bóng đỏ trơn) vẫn có thể bị phân đoạn và phân loại là cà chua chín (`RIPE`).
