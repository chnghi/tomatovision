# TomatoVision

Hệ thống phân tích và đánh giá chất lượng trái cà chua kết hợp Học sâu (Deep Learning) và Học máy truyền thống để nhận dạng độ chín và chất lượng bề mặt từng trái cà chua qua camera thời gian thực.

## Kiến trúc hệ thống

```mermaid
flowchart TD
    U["Người dùng (Camera trực tiếp)"] --> FE["Frontend (React + TypeScript + Vite)"]
    FE <-->|WebSocket| BE["Backend (FastAPI + Uvicorn)"]
    BE --> PRE["Tiền xử lý ảnh (resize)"]
    PRE --> SEG["Phân đoạn trái cà chua (YOLO11n-seg-tomato)"]
    SEG --> INP["Khử phản quang (INPAINT_TELEA)"]
    INP --> FEAT["Trích xuất 69 đặc trưng màu & hình thái"]
    FEAT --> RIP["Phân loại độ chín (SoftVotingTop3)"]
    SEG --> CROP["Cắt crop che nền đen (224x224, padding 0.08)"]
    CROP --> QUA["Phân loại chất lượng Fresh/Rotten (EfficientNet-B0)"]
    RIP --> OUT["Tổng hợp ổn định 10 khung hình"]
    QUA --> OUT
```

## Pipeline xử lý chính thức

1. **Phân đoạn đối tượng (`backend/vision/deep_seg.py`)**: Sử dụng `models/yolo11n-seg-tomato.pt` (fine-tuned 1 lớp `0: tomato`, `imgsz=320`, `conf=0.20`) chọn mask hợp lệ lớn nhất để xử lý một trái mỗi lượt.
2. **Phân loại độ chín (`backend/vision/ripeness.py`, `backend/vision/features.py`)**: Trích xuất 69 đặc trưng màu sắc (RGB, HSV, CIELAB, tỷ lệ màu đỏ/xanh/vàng-cam, histogram) và hình dạng trên mask để dự đoán 3 lớp `UNRIPE`, `SEMI_RIPE`, `RIPE` bằng mô hình `SoftVotingTop3` (`ExtraTrees + HistGradientBoosting + SVM`).
3. **Phân loại chất lượng bề mặt (`backend/vision/deep_quality.py`)**: Che nền đen theo mask (`mask == 0 -> 0`), cắt crop kèm padding `0.08`, resize `224x224` và phân loại `Fresh` / `Rotten` bằng `EfficientNet-B0` (`models/quality_deep_best.pt`).
4. **Quét camera thời gian thực (`/ws/realtime`)**: Frontend gửi khung hình qua WebSocket, tổng hợp kết quả ổn định qua cửa sổ 10 khung hình (bỏ phiếu đa số độ chín, ngưỡng `>= 4/10` khung hình `Rotten` và làm mượt khung bao bằng EMA).
5. **Hàm xử lý ảnh đơn (`backend/vision/pipeline.py`, `geometry.py`)**: Giữ lại phục vụ kiểm thử và tái lập thực nghiệm khoa học.

## Vị trí các model cần có (không đẩy lên GitHub)

Đặt đủ 3 file sau vào thư mục `models/` (các file checkpoint `.pt`/`.joblib` được loại trừ khỏi GitHub qua `.gitignore`; thành viên nhóm nhận trực tiếp gói checkpoint từ Google Drive nội bộ của nhóm hoặc chạy các script tái tạo `scripts/finetune_yolo_seg.py`, `scripts/train_ripeness.py`, `scripts/finetune_efficientnet.py`):
- `models/yolo11n-seg-tomato.pt` (~5.9 MB) — Phân đoạn trái cà chua (`0: tomato`, fine-tuned từ `yolo11n-seg.pt`)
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

### 2. Frontend (Node.js 24 (khuyến nghị))

```powershell
npm --prefix frontend install
npm --prefix frontend run dev -- --host
# Hoặc build bản production vào frontend/dist:
npm --prefix frontend run build
```

## API Endpoints

| Method / Protocol | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái backend và đủ 3 tệp model cần thiết |
| `WS` | `/ws/realtime` | Phân tích luồng khung hình camera thời gian thực |

## Demo bằng điện thoại

Giữ backend cổng 8000 và frontend cổng 5173 chạy trong hai terminal riêng. Nếu cần HTTPS để cấp quyền camera trên điện thoại, mở terminal thứ ba:

```powershell
cloudflared tunnel --url http://127.0.0.1:5173
```

Mở URL HTTPS được cấp trên điện thoại, cho phép camera và quét một trái mỗi lượt. Link tunnel tạm có thể đổi khi khởi động lại. Có thể kiểm tra `/api/v1/health` trước demo; `model_ready: true` nghĩa là đã có đủ ba tệp model.

**Điều kiện khuyến nghị:** nền ít vật thể gây nhiễu, ánh sáng đều, hạn chế phản quang, trái nằm rõ trong khung hình. Khi đánh giá chất lượng, xoay nhẹ trái để quan sát các mặt; hệ thống chỉ đánh giá phần bề mặt camera thấy. Không đo diện tích khuyết tật, kích thước thực hoặc mức độ an toàn thực phẩm. Giá trị phần trăm cạnh nhãn là độ tin cậy phân loại của hệ thống, không phải tỷ lệ phần diện tích bị hư hỏng. Chỉ số FPS hiển thị được suy ra từ thời gian xử lý backend, không phải tốc độ toàn tuyến hay tốc độ camera.

## Kết quả thực nghiệm chính

| Phạm vi | Kết quả |
|---|---|
| Phân đoạn fine-tuned trên Laboro Test (1.996 crops) | IoU mean 0.7252; Dice mean 0.7873; mask rỗng 9.97% |
| Độ chín end-to-end trên Laboro Test (1.996 crops) | Accuracy 82.97% toàn bộ; 92.31% trên 1.794 mẫu được chấp nhận; UNCERTAIN 10.12% |
| Độ chín, đánh giá riêng mô hình trên mask chuẩn bị theo phương pháp cũ | Accuracy 94.74%; không phải accuracy toàn pipeline camera |
| Chất lượng trên Val đã chuẩn bị (327 crops, 2 video) | Accuracy và Macro-F1 99.69% |
| Chất lượng end-to-end trên 2 video Val (337 frames) | 336/337 đúng, Accuracy 99.70%; chưa có Test độc lập |
| WebSocket sau tinh gọn (30 lượt JPEG 640px, quality 0.8, sau warm-up) | Median 207.96 ms; Mean 213.92 ms; P95 295.94 ms; 4.81 FPS quy đổi từ median |

Không suy rộng kết quả trên hai video Val thành độ chính xác trên mọi trái mới. Chi tiết và giới hạn: [kết quả cuối](reports/FINAL_EXPERIMENTAL_RESULTS.md), [kiến trúc](reports/FINAL_SYSTEM_ARCHITECTURE.md), [tính hợp lệ khoa học](reports/FINAL_SCIENTIFIC_VALIDITY.md). Các báo cáo ở giai đoạn trước được giữ làm bằng chứng nghiên cứu, không phải đặc tả ứng dụng hiện tại.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
npm --prefix frontend run lint
npm --prefix frontend run build
```

Khi kiểm thử suy luận thực tế, cần các checkpoint và dữ liệu cục bộ tương ứng. Không đưa checkpoint, dataset, log train hay kết quả sinh tự động vào Git.
