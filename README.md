# TomatoVision

Hệ thống phân tích và đánh giá chất lượng trái cà chua kết hợp Học sâu (Deep Learning) và Học máy truyền thống trên ảnh 2D và luồng camera thời gian thực.

## Kiến trúc hệ thống (V2)

```mermaid
flowchart TD
    U["Người dùng (Tải ảnh / Camera)"] --> FE["Frontend (React + TypeScript + Vite)"]
    FE <-->|REST API & WebSocket| BE["Backend (FastAPI + Uvicorn)"]
    BE --> PRE["Tiền xử lý & Hiệu chuẩn ArUco"]
    PRE --> SEG["Phân đoạn trái cà chua (YOLO11n-seg)"]
    SEG --> FEAT["Trích xuất 69 đặc trưng màu & hình thái"]
    FEAT --> RIP["Phân loại độ chín (SoftVotingTop3)"]
    SEG --> CROP["Cắt crop che nền đen (224x224, padding 0.08)"]
    CROP --> QUA["Phân loại chất lượng Fresh/Rotten (EfficientNet-B0)"]
    SEG --> GEO["Phân tích kích thước & hình dạng 2D"]
    SEG --> DEF["Phát hiện vùng nghi ngờ khuyết tật bề mặt"]
    RIP --> OUT["Kết quả tổng hợp & Ảnh trực quan"]
    QUA --> OUT
    GEO --> OUT
    DEF --> OUT
```

## Pipeline xử lý chính thức

1. **Phân đoạn đối tượng (`backend/vision/deep_seg.py`)**: Sử dụng `models/yolo11n-seg.pt` tách trực tiếp 1 trái cà chua lớn nhất khỏi nền.
2. **Phân loại độ chín (`backend/vision/ripeness.py`, `backend/vision/features.py`)**: Trích xuất 69 đặc trưng màu sắc (RGB, HSV, CIELAB, tỷ lệ màu đỏ/xanh/vàng-cam, histogram) và hình dạng trên mask để dự đoán 3 lớp `UNRIPE`, `SEMI_RIPE`, `RIPE` bằng mô hình `SoftVotingTop3` (`ExtraTrees + HistGradientBoosting + SVM`).
3. **Phân loại chất lượng bề mặt (`backend/vision/deep_quality.py`)**: Che nền đen theo mask (`mask == 0 -> 0`), cắt crop kèm padding `0.08`, resize `224x224` và phân loại `Fresh` / `Rotten` bằng `EfficientNet-B0` (`models/quality_deep_best.pt`).
4. **Hình học, ArUco & Khuyết tật (`backend/vision/geometry.py`, `calibration.py`, `defects.py`)**: Tính kích thước pixel/cm (hỗ trợ tự động hiệu chuẩn bằng thẻ ArUco `DICT_4X4_50`) và khoanh vùng nghi ngờ khuyết tật bề mặt (kèm khử lóa `INPAINT_TELEA`).
5. **Quét camera thời gian thực (`/ws/realtime`)**: Frontend gửi khung hình qua WebSocket, tổng hợp kết quả ổn định qua cửa sổ 10 khung hình.

## Vị trí các model cần có (không đẩy lên GitHub)

Đặt đủ 3 file sau vào thư mục `models/`:
- `models/yolo11n-seg.pt` (~5.9 MB) — Phân đoạn đối tượng
- `models/ripeness_best_model.joblib` (~90.9 MB) — Phân loại độ chín (`SoftVotingTop3`)
- `models/quality_deep_best.pt` (~15.6 MB) — Phân loại chất lượng (`EfficientNet-B0`)

## Hướng dẫn cài đặt và chạy

### 1. Backend (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

Nếu dùng GPU NVIDIA CUDA (tùy chọn), cài `torch` và `torchvision` bản CUDA tương ứng từ PyTorch trước hoặc sau bước trên.

Chạy server (phục vụ cả API và `frontend/dist` nếu đã build):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

### 2. Frontend (Node.js 18+)

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
# Hoặc build bản production vào frontend/dist:
npm --prefix frontend run build
```

## API Endpoints

| Method / Protocol | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái backend và đủ 3 model V2 |
| `POST` | `/api/v1/analyze` | Phân tích 1 ảnh tải lên (`file`, `px_cm`, `kich_thuoc_aruco_cm`) |
| `WS` | `/ws/realtime` | Phân tích luồng khung hình camera thời gian thực |

## Kết quả thực nghiệm chính

- **Phân loại chất lượng (`EfficientNet-B0` trên `data/deep_quality_cls/val`, n=327):** Accuracy = `0.9969`, Macro-F1 = `0.9969`, ROC-AUC = `1.0000` (`TN=143, FP=1, FN=0, TP=183`).
- **Phân loại độ chín (`SoftVotingTop3` trên Laboro Test, n=1,996):** Accuracy = `0.9474`, Balanced Accuracy = `0.9093`, Macro-F1 = `0.9112`.
- **Độ trễ trung vị (`max_size=320`):** Phân đoạn `YOLO11n-seg` `26.09 ms` + `EfficientNet-B0` `19.30 ms` = `45.39 ms/ảnh`.
