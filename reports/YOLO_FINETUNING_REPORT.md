> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# BÁO CÁO FINE-TUNE `YOLO11n-seg` CHO LỚP `0: tomato`

## 1. Dữ liệu huấn luyện YOLO Segmentation (`scripts/prepare_yolo_seg_data.py`)
Dữ liệu được chuyển đổi trực tiếp từ annotation đa giác (polygon) gốc trong `data/raw/laboro_tomato/annotations/{train,test}.json` kết hợp bảng chia tập theo ảnh gốc `data/splits/laboro_images.csv`, quy về **1 lớp duy nhất `0: tomato`**.

| Tập dữ liệu | Số ảnh gốc | Số instance (`0: tomato`) | Annotation nhiều mảnh (`>1` polygon) | Annotation bỏ qua |
|---|---:|---:|---:|---:|
| `train` | 514 | 6.557 | 0 | 0 |
| `val` | 129 | 1.224 | 0 | 0 |
| `test` | 161 | 1.996 | 0 | 0 |
| **Tổng** | **804** | **9.777** | **0** | **0** |

- **Kiểm tra hợp lệ:** Tọa độ chuẩn hóa nằm gọn trong `[0.0, 1.0]`, không có trùng lặp ảnh giữa `train`/`val`/`test`, toàn bộ `9.777` instance giữ nguyên ranh giới độc lập (không gộp mask).
- **Hạn chế chuyển đổi:** Trường hợp trái cà chua bị lá/cành che khuất nặng đôi khi tạo thành đa giác lõm hoặc bị cắt khuyết trong annotation gốc, ảnh hưởng tới độ mượt đường biên khi học ở độ phân giải `640px`.
- **Biểu đồ:** [yolo_data_distribution.png](charts/yolo_data_distribution.png), [yolo_data_samples.png](charts/yolo_data_samples.png).

## 2. Cấu hình huấn luyện & khả năng tái lập (`scripts/finetune_yolo_seg.py`)
Nguồn metadata: `outputs/yolo_finetune_metadata.json`.
- **Khởi tạo:** Transfer Learning từ `models/yolo11n-seg.pt` (`555/561` tensor chuyển sang head 1 lớp `tomato`, `2.842.803` tham số).
- **Siêu tham số:** `epochs=20`, `imgsz=640`, `batch=16`, `seed=42`, `patience=10`, `device=0` (`NVIDIA GeForce RTX 5060 Laptop GPU`), `workers=0`.
- **Môi trường:** `Windows 10`, Python `3.11.9`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `ultralytics 8.4.250`, `opencv 5.1.0`.
- **Thời gian huấn luyện:** `1.569,58` giây (~`26,2` phút).

## 3. Kết quả huấn luyện & Checkpoint đã lưu
- **Epoch tốt nhất (theo `mAP50-95(M)`):** Epoch **`19 / 20`**.
  - `Val Mask mAP50`: **`0.9215`**
  - `Val Mask mAP50-95`: **`0.7384`**
  - `Val Mask Precision`: `0.8879`
  - `Val Mask Recall`: `0.8603`
- **Checkpoint lưu riêng (không ghi đè model chính):**
  - Best: `models/yolo11n-seg-tomato.pt` (`SHA256: 6063005fba9b2b6709a032859902efd8fbf405ba7f5dd8cffef2afdb533e2d15`)
  - Last: `models/yolo11n-seg-tomato-last.pt` (`SHA256: a5c4d20e2d96d31d1e4195227e5d9a1a80b23b2562b37c3f2630e5d9afa59dfe`)
  - Logs: `runs/segment/yolo11n_tomato/results.csv`
- **Biểu đồ:** [yolo_training_curves.png](charts/yolo_training_curves.png).
