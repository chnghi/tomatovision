# TomatoVision

Hệ thống đánh giá chất lượng trái cà chua từ video (quay trực tiếp bằng camera hoặc tải video có sẵn), kết hợp Học sâu (Deep Learning) và Học máy truyền thống để theo dõi nhiều quả trong cùng video, nhận dạng độ chín 3 mức (`Chưa chín` / `Đang chín` / `Chín`), phân loại chất lượng (`Tươi` / `Hư hỏng`), hiển thị kết quả trực tiếp ngay trên video và xuất bằng chứng hình ảnh (khung hình khoanh vùng + bản đồ nhiệt Grad-CAM) cho từng quả bị hư.

## Kiến trúc hệ thống

```mermaid
flowchart TD
    U["Người dùng (Quay camera / Tải video)"] --> FE["Frontend (React + TypeScript + Vite)"]
    FE -->|POST /api/v1/analyze-frame| RT["Phân tích khung hình trực tiếp trên video"]
    FE -->|POST /api/v1/analyze-video| BE["Backend (FastAPI + Uvicorn)"]
    BE --> DEC["Tách khung hình đều theo thời gian (cap.grab, tối đa 20 khung)"]
    DEC --> SEG["Phân đoạn nhiều quả (YOLO11n-seg v2, conf=0.35, diện tích 0.5–90%)"]
    SEG --> TRK["Theo dõi từng quả (Hungarian: IoU + tâm + Lab a* + Re-ID 1280-dim)"]
    TRK --> RIP["Độ chín theo batch: crop 160px + khử chói + 76 đặc trưng + SoftVote_HGB_SVM"]
    TRK --> QUA["Chất lượng theo batch: crop che nền 320x320 + EfficientNet-B0 v3 (thread-safe)"]
    RIP --> AGG["Tổng hợp theo từng quả (độ chín 3 mức, chất lượng Rotten/Fresh/UNCERTAIN)"]
    QUA --> AGG
    AGG -->|Quả Hư hỏng| CAM["Xuất tối đa 2 bằng chứng JPEG: khung khoanh vùng + Grad-CAM++ & viền CIELAB"]
    AGG --> FE
    CAM --> FE
```

## Pipeline xử lý chính thức

1. **Phân đoạn nhiều quả (`backend/vision/deep_seg.py`)**: Dùng `models/yolo11n-seg-tomato.pt` (`phan_doan_nhieu_qua`, lớp `0: tomato`, `imgsz=320`, `conf=0,35`, lọc diện tích `0,5%–90%`, tỷ lệ cạnh `0,4–2,5`, `solidity >= 0,65` và bảo vệ bằng `_YOLO_LOCK`).
2. **Theo dõi từng quả trong video (`backend/vision/video_eval.py`)**: `IoUTracker` dùng thuật toán ghép tối ưu **Hungarian (`scipy.optimize.linear_sum_assignment`)** kết hợp `IoU >= 0,25`, khoảng cách tâm chuẩn hóa (`<= 1,15` đường chéo bbox cho quả di chuyển nhanh), độ lệch màu CIELAB kênh `a*` (`<= 22,0`) và bộ nhớ **Re-ID lost gallery** (cosine similarity `>= 0,82` trên embedding `1280-dim` chuẩn hóa L2 từ `EfficientNet-B0`, lọc `|Δa*| <= 18,0`) để giảm phân mảnh và phục hồi ID khi quả khuất rồi quay lại.
3. **Phân loại độ chín theo batch (`backend/vision/ripeness.py`, `features.py`, `pipeline.py`)**: Crop sát từng quả (padding 10%, chuẩn hóa `160 px` cho cả video và overlay), khử phản quang `INPAINT_TELEA` (ngưỡng chói hẹp `S <= 60, V >= 200`), rút **76 đặc trưng** (gồm 10 đặc trưng 4 góc phần tư cho quả chín không đều) và dự đoán 3 lớp `UNRIPE`, `SEMI_RIPE`, `RIPE` bằng `SoftVote_HGB_SVM` v3 (`models/ripeness_best_model.joblib`, hiệu chuẩn `class_scales` cho `SEMI_RIPE`).
4. **Phân loại chất lượng, khóa luồng & bằng chứng Grad-CAM++ (`backend/vision/deep_quality.py`)**: Dự đoán theo batch `Fresh` / `Rotten` trên đầu vào `320×320` bằng `EfficientNet-B0` v3 (`models/quality_deep_best.pt`, nạp an toàn `weights_only=True`, bảo vệ bằng `_DEEP_QUALITY_LOCK`). Quy tắc chốt chất lượng phân tách rõ `Rotten`, `Fresh` và `UNCERTAIN`. Với mỗi quả hư, xuất tối đa 2 mốc bằng chứng nén JPEG (quality 82, tải `.jpg`) gồm khung khoanh vùng và bản đồ **Multi-Scale Grad-CAM++** (`20×20` + `10×10`) nhân trọng số theo `p_rotten` (`[0,15, 1,0]`) kèm viền vàng bất thường cục bộ `CIELAB ΔE` khi `p_rotten >= 0,50`.
5. **Hiển thị trực tiếp trên video (`frontend/src/VideoEvalPanel.tsx`)**: Khi quay camera (không giới hạn thời gian) hoặc tự động phát video tải lên, trình duyệt gửi khung hình `400 px` về `/api/v1/analyze-frame`, dùng cùng thuật toán **Hungarian (`IoU >= 0,25`, `dist <= 1,15`, `scale <= 2,8`, `Lab a* <= 22,0`)** với backend để gán **Track ID xuyên suốt** (`#ID · Độ chín · Chất lượng` không phần trăm), tách màu riêng cho `Tươi` / `Hư hỏng` / `Chưa rõ` (`UNCERTAIN`), tự bỏ khung trễ (`> 0,65s`), xóa khung khi tua và khóa trạng thái `Hư hỏng` chống nhấp nháy.

## Ba file model cần có trong `models/`

Các file checkpoint không đẩy lên GitHub (loại trừ qua `.gitignore`), tải trực tiếp tại Google Drive (`models/`): https://drive.google.com/drive/folders/16ZXit0nHqIGlbu9c19pEOlmdYSuUcHln (bảng SHA-256 đầy đủ xem [models/README.md](models/README.md)):
- `models/yolo11n-seg-tomato.pt` (`5,99 MB`, SHA-256: `1e381f157c7664ca...`) — Phân đoạn trái cà chua v2 (`0: tomato`, fine-tune trên `Laboro + Roboflow quả lỗi`, 12 epoch, `imgsz=320`)
- `models/ripeness_best_model.joblib` (`8,21 MB`, SHA-256: `fbe7de13dcd2220e...`) — Phân loại độ chín 3 lớp v3 (`SoftVote_HGB_SVM`, 76 đặc trưng có 10 đặc trưng 4 góc phần tư + hiệu chuẩn `SEMI_RIPE`)
- `models/quality_deep_best.pt` (`16,34 MB`, SHA-256: `f9220fc230c56fa9...`) — Phân loại chất lượng v3 (`EfficientNet-B0 320×320`, 4 nguồn ngoại lai che nền đen `YOLO-seg v2`, manifest `evidence/quality_v3_manifest_reconstructed.csv` trên Drive), Re-ID embedding `1280-dim` & giải thích mô hình `Multi-Scale Grad-CAM++` (`20×20` + `10×10`)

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
| `POST` | `/api/v1/analyze-frame` | Phân tích nhanh 1 khung hình (JPEG, tối đa 10 MB) để vẽ kết quả realtime trên video |
| `POST` | `/api/v1/analyze-video` | Phân tích toàn bộ video (`.mp4`, `.webm`, `.mov`, `.avi`, `.mkv`, stream tối đa 200 MB; mặc định `sample_fps=2.0, max_frames=20`, tùy chỉnh `1–120`, lấy mẫu đều kể cả WebM quay từ trình duyệt), trả tổng quan, danh sách từng quả và bằng chứng JPEG Grad-CAM++ |

## Truy cập qua link web (điện thoại / máy khác)

Chạy gộp cả backend lẫn Cloudflare Tunnel (HTTPS để cấp quyền camera trên điện thoại) bằng 1 lệnh PowerShell:

```powershell
$p = Start-Process .\.venv\Scripts\python.exe -ArgumentList '-m','uvicorn','backend.app.main:app','--reload','--host','0.0.0.0','--port','8000' -PassThru -NoNewWindow; try { cloudflared tunnel --url http://127.0.0.1:8000 } finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
```

Mở URL `https://...trycloudflare.com` được cấp. Cần cài `cloudflared` trước (`winget install Cloudflare.cloudflared`).

## Kết quả thực nghiệm chính

| Phạm vi | Kết quả |
|---|---|
| Phân đoạn `YOLO11n-seg v2` (`conf=0,35`, toàn bộ Laboro Test `1.996` crops & `200` crop bệnh) | IoU **0.7932** (`CI95 [0.7836, 0.8029]`), Dice **0.8669**, Boundary F1 **0.3971**, mask rỗng **0.75%** (`15/1.996`); bỏ sót quả bệnh **0.50%** |
| Độ chín end-to-end v3 (`YOLO-seg v2 + SoftVote_HGB_SVM v3`, `1.996` crops, `8,21 MB` / `7,83 MiB`, 76 đặc trưng) | Accuracy toàn bộ **91.88%** (`+8.91%` so với Phase 2 `conf=0,20`: `82,97%`), Macro-F1 **0.8880**, `SEMI_RIPE F1` **0.8128** (`Recall 85.84%`), UNCERTAIN **0.95%**, P50 **69.54 ms** |
| Chất lượng `EfficientNet-B0 v3` (`320×320`, 4 nguồn ngoại lai che nền đen `YOLO-seg v2`, 0 rò rỉ; manifest `evidence/quality_v3_manifest_reconstructed.csv` trên Drive) | Val (`1.359`): Acc **96.69%**, F1 **0.9578**; **Test ảnh độc lập (`1.277` hợp lệ từ `1.280` xuất)** @ `0,6588`: Acc **96.24%**, Macro-F1 **0.9461**, ROC-AUC **0.9878**, `Rotten Recall 92.61%` (chỉ số mức ảnh, không suy trực tiếp cho toàn hệ thống video) |
| Đối chứng 3 backbone trên Test độc lập 1.134 ảnh (chọn theo Val Macro-F1) | `EfficientNet-B0` (Val F1 **0.9537**, Test Acc 96.74%, 10.96 ms); `ResNet18` (Val F1 0.9486, Test Acc 97.18%, 3.66 ms); `MobileNetV3-Small` (Val F1 0.9422, Test Acc 97.35%, 6.87 ms) |
| Độ trễ realtime `/api/v1/analyze-frame` (`400 px / 160 px` + `320×320` quality, GTX 1650) | Median **126.65 ms** (`7.90 FPS`), P95 **187.74 ms** |
| Video `video_tong_hop.mp4` (`21` quả GT CVAT #2859714, `max_frames=20`; từng dùng khảo sát tham số tracking) | **21 track đầu ra** sau lọc (**11 ID CVAT ghép 1-1**, 10 track trùng, 10 quả GT chưa có track riêng; `22` track thô) trong **3,35 s**; `P=94,80%`, `R=91,11%`, `MOTA=0,4167` (`80 IDSW` ở bước 2,42s; `max_frames=40` tăng lên `0,5099`) |
| Video `Video_ca_chua_hu.mp4` (`6` quả GT CVAT #2859713, `max_frames=20`) | **6 track đầu ra** khớp 1-1 đủ **6/6 ID CVAT** (`5 Tươi · 1 Hư`, **2 ảnh giải thích Grad-CAM++**) trong **2,51 s**; `P=99,08%`, `R=99,08%`, **`MOTA=0,9817`**, **`IDF1=0,9908`**, `0 IDSW` |
| Tổng hợp đối chiếu 1-1 trên 2 video (`data/external/video_per_fruit_gt.csv`, chọn track đại diện theo `frames_seen` lớn nhất, hòa chọn `fruit_id` nhỏ hơn, độc lập nhãn phân loại) | **27 quả thực tế**, **27 track đầu ra**, **17 quả ghép 1-1**, **10 track trùng**, **10 quả GT chưa có track ghép riêng**; độ chín & chất lượng đạt **17/17 (100%)** trên nhóm 1-1; tỷ lệ ghép đúng 1-1 & phân loại đúng trên toàn bộ 27 quả thực tế là **17/27 (62,96%)** |
| Stress-test giới hạn tracker `NeSTCount` (Zenodo `21636487`, tái lập bằng `scripts/eval_nestcount_oracle_tracker.py`, hộp chuẩn oracle `FP=FN=0` @ 30 FPS) | `tomato_01` (`793` khung GT): `466` GT → `2.869` tracks (`MOTA=0,5648`, `IDF1=0,3906`); `tomato_02` (`800` khung GT): `534` GT → `2.782` tracks (`MOTA=0,5564`, `IDF1=0,3856`) — minh chứng giới hạn góc xa không có GMC |

Kho video, checkpoint, nhãn CVAT và manifest CSV (Google Drive): https://drive.google.com/drive/folders/1ebXAJkIDJRtFYSlpstUywY1ggSeW9UKU?usp=sharing  
Chi tiết thực nghiệm: [kết quả cuối](reports/FINAL_EXPERIMENTAL_RESULTS.md), [bằng chứng JSON gốc](reports/evidence/), [đối chiếu từng quả](data/external/video_per_fruit_gt.csv), [đối chứng tham số & 2 video độc lập](reports/VIDEO_UPGRADE_EXPERIMENTS.md), [bảng kê video kiểm thử](data/external/video_eval_manifest.csv), [kiến trúc](reports/FINAL_SYSTEM_ARCHITECTURE.md), [tính hợp lệ khoa học](reports/FINAL_SCIENTIFIC_VALIDITY.md).

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
npm --prefix frontend run lint
npm --prefix frontend run build
```
