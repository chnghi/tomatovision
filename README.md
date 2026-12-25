# TomatoVision

Hệ thống đánh giá chất lượng trái cà chua từ video (quay trực tiếp bằng camera hoặc tải video có sẵn), kết hợp Học sâu (Deep Learning) và Học máy truyền thống để theo dõi nhiều quả trong cùng video, nhận dạng độ chín 3 mức (`Chưa chín` / `Đang chín` / `Chín`), phân loại chất lượng (`Tươi` / `Hư hỏng`), hiển thị kết quả trực tiếp ngay trên video và xuất bằng chứng hình ảnh (khung hình khoanh vùng + bản đồ nhiệt Grad-CAM) cho từng quả bị hư.

## Kiến trúc hệ thống

```mermaid
flowchart TD
    U["Người dùng (Quay camera / Tải video)"] --> FE["Frontend (React + TypeScript + Vite)"]
    FE -->|POST /api/v1/analyze-frame| RT["Phân tích khung hình trực tiếp trên video"]
    FE -->|POST /api/v1/analyze-video| BE["Backend (FastAPI + Uvicorn)"]
    BE --> DEC["Tách khung hình đều theo thời gian (cap.grab, tối đa 24 khung)"]
    DEC --> SEG["Phân đoạn nhiều quả (YOLO11n-seg-tomato, conf=0.45, lọc hình dạng)"]
    SEG --> TRK["Theo dõi từng quả (IoU + độ lệch màu Lab a*)"]
    TRK --> RIP["Độ chín theo batch: crop 160px + khử chói + 69 đặc trưng + SoftVotingTop3"]
    TRK --> QUA["Chất lượng theo batch: crop che nền 224x224 + EfficientNet-B0"]
    RIP --> AGG["Tổng hợp theo từng quả (bỏ phiếu độ chín, ngưỡng hư 1 mặt)"]
    QUA --> AGG
    AGG -->|Quả Hư hỏng| CAM["Xuất tối đa 3 bằng chứng: khung khoanh vùng + Grad-CAM"]
    AGG --> FE
    CAM --> FE
```

## Pipeline xử lý chính thức

1. **Phân đoạn nhiều quả (`backend/vision/deep_seg.py`)**: Dùng `models/yolo11n-seg-tomato.pt` (`phan_doan_nhieu_qua`, lớp `0: tomato`, lọc tỷ lệ cạnh và độ đặc `solidity >= 0.65` để loại cành/lá). Video dùng `imgsz=640, conf=0.45`; khung realtime trên video dùng `imgsz=320, conf=0.45`.
2. **Theo dõi từng quả trong video (`backend/vision/video_eval.py`)**: `IoUTracker` dùng thuật toán ghép tối ưu **Hungarian (`scipy.optimize.linear_sum_assignment`)** kết hợp `IoU >= 0,25`, khoảng cách tâm chuẩn hóa (`<= 1,15` đường chéo bbox cho quả di chuyển nhanh) và độ lệch màu CIELAB kênh `a*` (`<= 22,0`) để giảm 91% phân mảnh track (từ 57 xuống 5 track 1 khung) và không ghép nhầm khi chuyển cảnh.
3. **Phân loại độ chín theo batch (`backend/vision/ripeness.py`, `features.py`, `pipeline.py`)**: Crop sát từng quả (padding 10%, chuẩn hóa `160 px` — đồng thuận 98,33% với `320 px` và nhanh hơn 26%), khử phản quang `INPAINT_TELEA`, rút 69 đặc trưng màu/gradient/hình dạng và dự đoán 3 lớp `UNRIPE`, `SEMI_RIPE`, `RIPE` bằng `SoftVotingTop3` (`models/ripeness_best_model.joblib`).
4. **Phân loại chất lượng, khóa luồng & bằng chứng Grad-CAM (`backend/vision/deep_quality.py`)**: Dự đoán theo batch `Fresh` / `Rotten` bằng `EfficientNet-B0` (`models/quality_deep_best.pt`) có `threading.Lock` bảo vệ chống xung đột khi chạy Grad-CAM song song với `/api/v1/analyze-frame`. Quy tắc chốt chất lượng phân tách rõ `Rotten`, `Fresh` và `UNCERTAIN` (tránh ca biên 1 khung 84% bị chốt Fresh 16%). Với mỗi quả hư, xuất tối đa 3 mốc thời gian kèm ảnh khung khoanh vùng và bản đồ nhiệt Grad-CAM.
5. **Hiển thị trực tiếp trên video (`frontend/src/VideoEvalPanel.tsx`)**: Khi quay camera (không giới hạn thời gian) hoặc phát video đã tải lên, trình duyệt gửi khung hình về `/api/v1/analyze-frame`, gán **Track ID xuyên suốt** (`#ID · Độ chín · Chất lượng`) ngay trên video.

## Ba file model cần có trong `models/`

Các file checkpoint không đẩy lên GitHub (loại trừ qua `.gitignore`):
- `models/yolo11n-seg-tomato.pt` (~6,0 MB) — Phân đoạn trái cà chua (`0: tomato`)
- `models/ripeness_best_model.joblib` (~95,3 MB) — Phân loại độ chín 3 lớp (`SoftVotingTop3`)
- `models/quality_deep_best.pt` (~16,3 MB) — Phân loại chất lượng (`EfficientNet-B0`) và tạo Grad-CAM

## Hướng dẫn cài đặt và chạy

### 1. Backend (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

Nếu có GPU NVIDIA CUDA, cài `torch` và `torchvision` bản CUDA tương ứng (ví dụ `--index-url https://download.pytorch.org/whl/cu126`) để tăng tốc suy luận.

Chạy server (tự phục vụ cả API và `frontend/dist` đã build tại `http://127.0.0.1:8000`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend (Node.js 20+ / 24 khuyến nghị)

```powershell
npm --prefix frontend install
npm --prefix frontend run dev -- --host
# Hoặc build bản production vào frontend/dist:
npm --prefix frontend run build
```

## API Endpoints

| Method | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/api/v1/health` | Kiểm tra trạng thái backend và đủ 3 tệp model cần thiết |
| `POST` | `/api/v1/analyze-frame` | Phân tích nhanh 1 khung hình (JPEG) để vẽ kết quả realtime trên video |
| `POST` | `/api/v1/analyze-video` | Phân tích toàn bộ video (`.mp4`, `.webm`, `.mov`, `.avi`, `.mkv`, tối đa 200 MB), trả thống kê tổng quan, danh sách từng quả và bằng chứng quả hư |

## Truy cập qua link web (điện thoại / máy khác)

Chạy gộp cả backend lẫn Cloudflare Tunnel (HTTPS để cấp quyền camera trên điện thoại) bằng 1 lệnh PowerShell:

```powershell
$p = Start-Process .\.venv\Scripts\python.exe -ArgumentList '-m','uvicorn','backend.app.main:app','--reload','--host','0.0.0.0','--port','8000' -PassThru -NoNewWindow; try { cloudflared tunnel --url http://127.0.0.1:8000 } finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
```

Mở URL `https://...trycloudflare.com` được cấp. Cần cài `cloudflared` trước (`winget install Cloudflare.cloudflared`).

## Kết quả thực nghiệm chính

| Phạm vi | Kết quả |
|---|---|
| Phân đoạn fine-tuned trên Laboro Test (1.996 crops) | IoU mean 0.7252; Dice mean 0.7873; mask rỗng 9.97% |
| Độ chín end-to-end trên Laboro Test (1.996 crops) | Accuracy 82.97% toàn bộ; 92.31% trên 1.794 mẫu được chấp nhận; UNCERTAIN 10.12% |
| Độ chín trên mask chuẩn bị theo phương pháp cũ | Accuracy 94.74% (không phải accuracy toàn pipeline tự động) |
| Chất lượng trên Val đã chuẩn bị (327 crops, 2 video) | Accuracy và Macro-F1 99.69% |
| Chất lượng end-to-end trên 2 video Val (337 frames) | 336/337 đúng, Accuracy 99.70%; chưa có tập Test độc lập |
| Phân tích video nhiều quả (48,48s, 24 khung, GTX 1650) | Chạy độc lập 9,08s; chạy E2E trình duyệt song song `/analyze-frame` + `/analyze-video`: 12,94s (71/71 `Chưa chín`/`Tươi`, overlay 322–383 ms/khung, 0 lỗi console) |

Chi tiết thực nghiệm: [kết quả cuối](reports/FINAL_EXPERIMENTAL_RESULTS.md), [đối chứng tham số video](reports/VIDEO_UPGRADE_EXPERIMENTS.md), [bảng kê video kiểm thử](data/external/video_eval_manifest.csv), [kiến trúc](reports/FINAL_SYSTEM_ARCHITECTURE.md), [tính hợp lệ khoa học](reports/FINAL_SCIENTIFIC_VALIDITY.md).

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
npm --prefix frontend run lint
npm --prefix frontend run build
```
