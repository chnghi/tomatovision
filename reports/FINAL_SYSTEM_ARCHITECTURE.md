# KIẾN TRÚC HỆ THỐNG TOMATOVISION HIỆN HÀNH (FINAL SYSTEM ARCHITECTURE)

**Nhánh:** `big-update` (cập nhật 27/12/2026) | **Phạm vi:** Ứng dụng đánh giá nhiều trái cà chua từ video (quay trực tiếp không giới hạn thời gian hoặc tải file), hiển thị kết quả trực tiếp ngay trên video và xuất bằng chứng Grad-CAM++ kèm viền `CIELAB ΔE` cho quả hư.

---

## 1. Vị trí trong giải pháp tổng thể sản xuất

Hệ thống được định vị trong dây chuyền phân loại cà chua sau thu hoạch gồm 5 khối:
1. **Khối 1 (Cơ khí & thu nhận — ngoài phạm vi):** băng chuyền xoay trái, buồng sáng khuếch tán, camera RGB.
2. **Khối 2 (Lõi Thị giác máy tính & AI — đóng góp chính):** phân đoạn & theo dõi đa quả (`deep_seg.py`, `video_eval.py`), phân loại độ chín 3 mức theo batch (`defects.py`, `features.py`, `ripeness.py`, `pipeline.py`), phân loại chất lượng `Fresh`/`Rotten` & xuất bằng chứng `Grad-CAM++` (`deep_quality.py`), hiệu chuẩn hình học 2D/ArUco (`geometry.py`).
3. **Khối 3 (Ứng dụng QC Web — hỗ trợ kiểm chứng):** `backend/app/main.py` (FastAPI) và `frontend/src/VideoEvalPanel.tsx` (React/TypeScript).
4. **Khối 4–5 (Điều khiển PLC/tay gạt & ERP — hướng mở rộng):** nhận kết quả JSON từ API để phân nhánh cơ khí và truy xuất lô hàng.

## 2. Sơ đồ luồng xử lý lõi

```mermaid
flowchart LR
    IN["Video đầu vào<br/>(Quay camera / Tải file)"] --> SEG["Tách khung cap.grab<br/>& YOLO11n-seg v2 (conf=0.35)"]
    SEG --> TRK["Theo dõi quả<br/>(Hungarian + Lab a* + Re-ID)"]
    TRK --> RIP["Độ chín (Batch)<br/>Khử chói · 76 ĐT · SoftVote_HGB_SVM"]
    TRK --> QUA["Chất lượng (Batch)<br/>Crop 320x320 · EfficientNet-B0 v3"]
    RIP --> AGG["Tổng hợp theo quả<br/>& Overlay trực tiếp trên video"]
    QUA --> AGG
    AGG --> CAM["Bằng chứng Grad-CAM++ & viền CIELAB<br/>(nếu quả hư, tải JPG)"]
```

## 3. Thành phần & Checkpoints chính thức

| Thành phần | Module cài đặt | Tệp checkpoint | Tham số chính |
|---|---|---|---|
| Phân đoạn nhiều quả | `backend/vision/deep_seg.py` | `models/yolo11n-seg-tomato.pt` (`6,0 MB`) | Lớp `0: tomato`; `imgsz=320, conf=0,35`, diện tích `0,5%–90%`, tỷ lệ cạnh `0,4–2,5`, `solidity >= 0,65`, `_YOLO_LOCK` |
| Theo dõi & đánh giá video | `backend/vision/video_eval.py` | — | `cap.grab()` mặc định `sample_fps=2,0, max_frames=20` (tùy chỉnh `1–120`, hỗ trợ lấy mẫu đều cho WebM không có metadata tổng khung); `IoUTracker` Hungarian (`IoU >= 0,25`, `dist_norm <= 1,15`, `Lab a* <= 22,0`) + Re-ID lost gallery (`1280-dim`, cosine `>= 0,82`, `|Δa*| <= 18,0`); chốt chất lượng `Rotten` / `Fresh` / `UNCERTAIN` |
| Phân loại độ chín | `backend/vision/ripeness.py`, `features.py`, `pipeline.py`, `defects.py` | `models/ripeness_best_model.joblib` (`8,2 MB`) | Crop chuẩn hóa `160 px` cho video và overlay, khử chói Telea (`S <= 60, V >= 200`), 76 đặc trưng (có 10 đặc trưng 4 góc phần tư), `SoftVote_HGB_SVM` v3 + `class_scales` cho `SEMI_RIPE` |
| Phân loại chất lượng & Grad-CAM++ | `backend/vision/deep_quality.py` | `models/quality_deep_best.pt` (`16,3 MB`) | `EfficientNet-B0` v3 (`320×320`, `weights_only=True`, `_DEEP_QUALITY_LOCK`); `tao_gradcam_rotten` xuất Multi-Scale Grad-CAM++ (`20×20` + `10×10`) nhân trọng số `p_rotten` kèm viền vàng `CIELAB ΔE` khi `p_rotten >= 0,50`, nén JPEG quality 82, tối đa 2 mốc/quả hư |
| API & Giao diện Web | `backend/app/main.py`, `frontend/src/App.tsx`, `VideoEvalPanel.tsx` | — | `GET /api/v1/health`, `POST /api/v1/analyze-frame` (tối đa 10 MB), `POST /api/v1/analyze-video` (stream chunk 1 MB, tối đa 200 MB), CORS qua `TOMATOVISION_CORS_ORIGINS`; Track ID xuyên suốt và hiển thị đủ 3 trạng thái `Tươi` / `Hư hỏng` / `Chưa rõ` trên overlay |
