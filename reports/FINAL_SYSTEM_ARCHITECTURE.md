# KIẾN TRÚC HỆ THỐNG TOMATOVISION HIỆN HÀNH (FINAL SYSTEM ARCHITECTURE)

**Nhánh:** `main` | **Phạm vi:** Ứng dụng đánh giá nhiều trái cà chua từ video (quay trực tiếp không giới hạn thời gian hoặc tải file), hiển thị kết quả trực tiếp ngay trên video và xuất bằng chứng Grad-CAM cho quả hư.

---

## 1. Vị trí trong giải pháp tổng thể sản xuất

Hệ thống được định vị trong dây chuyền phân loại cà chua sau thu hoạch gồm 5 khối:
1. **Khối 1 (Cơ khí & thu nhận — ngoài phạm vi):** băng chuyền xoay trái, buồng sáng khuếch tán, camera RGB.
2. **Khối 2 (Lõi Thị giác máy tính & AI — đóng góp chính):** phân đoạn & theo dõi đa quả (`deep_seg.py`, `video_eval.py`), phân loại độ chín 3 mức theo batch (`defects.py`, `features.py`, `ripeness.py`, `pipeline.py`), phân loại chất lượng `Fresh`/`Rotten` & xuất bằng chứng `Grad-CAM` (`deep_quality.py`).
3. **Khối 3 (Ứng dụng QC Web — hỗ trợ kiểm chứng):** `backend/app/main.py` (FastAPI) và `frontend/src/VideoEvalPanel.tsx` (React/TypeScript).
4. **Khối 4–5 (Điều khiển PLC/tay gạt & ERP — hướng mở rộng):** nhận kết quả JSON từ API để phân nhánh cơ khí và truy xuất lô hàng.

## 2. Sơ đồ luồng xử lý lõi

```mermaid
flowchart LR
    IN["Video đầu vào<br/>(Quay camera / Tải file)"] --> SEG["Tách khung cap.grab<br/>& YOLO11n-seg (nhiều quả)"]
    SEG --> TRK["Theo dõi quả<br/>(IoU + Lab a*)"]
    TRK --> RIP["Độ chín (Batch)<br/>Khử chói · 69 ĐT · SoftVotingTop3"]
    TRK --> QUA["Chất lượng (Batch)<br/>Crop 224x224 · EfficientNet-B0"]
    RIP --> AGG["Tổng hợp theo quả<br/>& Overlay trực tiếp trên video"]
    QUA --> AGG
    AGG --> CAM["Bằng chứng Grad-CAM<br/>(nếu quả hư, tải PNG)"]
```

## 3. Thành phần & Checkpoints chính thức

| Thành phần | Module cài đặt | Tệp checkpoint | Tham số chính |
|---|---|---|---|
| Phân đoạn nhiều quả | `backend/vision/deep_seg.py` | `models/yolo11n-seg-tomato.pt` (`6,0 MB`) | Lớp `0: tomato`; video `imgsz=640, conf=0,45`; overlay `imgsz=320, conf=0,45`; lọc tỷ lệ cạnh `0,4–2,5` và `solidity >= 0,65` |
| Theo dõi & đánh giá video | `backend/vision/video_eval.py` | — | `cap.grab()` mặc định `sample_fps=2,0, max_frames=60` (tùy chỉnh được); `IoUTracker` Hungarian (`IoU >= 0,25`, `dist_norm <= 1,15`, `Lab a* <= 22,0`); quy tắc chốt chất lượng phân biệt `Rotten` / `Fresh` / `UNCERTAIN` |
| Phân loại độ chín | `backend/vision/ripeness.py`, `features.py`, `pipeline.py`, `defects.py` | `models/ripeness_best_model.joblib` (`95,3 MB`) | Crop chuẩn hóa `160 px` (đồng thuận 98,33% với 320 px, nhanh hơn 26%), khử chói Telea, 69 đặc trưng, `SoftVotingTop3` dự đoán theo batch |
| Phân loại chất lượng & Grad-CAM | `backend/vision/deep_quality.py` | `models/quality_deep_best.pt` (`16,3 MB`) | `EfficientNet-B0` theo batch có `threading.Lock` chống xung đột khi chạy Grad-CAM song song `/analyze-frame`; `tao_gradcam_rotten` cho tối đa 3 mốc bằng chứng/quả hư |
| API & Giao diện Web | `backend/app/main.py`, `frontend/src/App.tsx`, `VideoEvalPanel.tsx` | — | `GET /api/v1/health`, `POST /api/v1/analyze-frame`, `POST /api/v1/analyze-video` (`sample_fps`, `max_frames`, tối đa 200 MB); Track ID xuyên suốt trên overlay video |
