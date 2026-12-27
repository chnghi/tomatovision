# Phân loại các tệp mô hình trong `models/`

Thư mục `models/` chỉ lưu đúng **3 checkpoint triển khai chính thức (Runtime)** (các tệp đối chứng/trung gian cũ như `yolo11n-seg.pt`, `yolo11n-seg-tomato-last.pt`, `quality_best_model.joblib` và `benchmark_quality/` đã được dọn gọn):

| Tệp mô hình | Kiến trúc / Thuật toán | Dung lượng | Vai trò trong hệ thống |
|---|---|---:|---|
| `models/yolo11n-seg-tomato.pt` | YOLO11n-seg (fine-tuned 1 lớp `0: tomato`) | ~6,0 MB | Phân đoạn nhiều trái cà chua trong khung hình và video (`backend/vision/deep_seg.py`). |
| `models/ripeness_best_model.joblib` | `SoftVotingTop3` (`ExtraTrees` + `HistGradientBoosting` + `Calibrated SVM`) | ~95,3 MB | Phân loại độ chín 3 lớp (`Chưa chín` / `Đang chín` / `Chín`) theo batch từ 69 đặc trưng (`backend/vision/ripeness.py`, `pipeline.py`). |
| `models/quality_deep_best.pt` | `EfficientNet-B0` (Transfer Learning) | ~16,3 MB | Phân loại chất lượng bề mặt (`Tươi` / `Hư hỏng`) theo batch và tạo bản đồ nhiệt `Grad-CAM` cho quả hư (`backend/vision/deep_quality.py`). |
