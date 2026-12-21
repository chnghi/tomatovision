# KIẾN TRÚC HỆ THỐNG TOMATOVISION ĐÓNG BĂNG (FINAL SYSTEM ARCHITECTURE)

**Nhánh:** `feat/banad` | **Phạm vi:** Ứng dụng quét camera đã đóng băng (không tải ảnh tĩnh, đo kích thước hay khoanh vùng khuyết tật).

---

## 1. Sơ đồ luồng xử lý tổng thể

```mermaid
flowchart TD
    IN["Khung hình Camera (BGR)"] --> RES["Tiền xử lý: resize_anh (max_size=320)"]
    RES --> SEG["Phân đoạn: YOLO11n-seg-tomato (imgsz=320, conf=0.20, 0: tomato)"]
    SEG -->|Mask rỗng| UNK["Trả về UNCERTAIN"]
    SEG -->|Mask hợp lệ| INP["Khử lóa: khu_choi_inpaint (INPAINT_TELEA)"]
    INP --> FEAT["Trích xuất 69 đặc trưng (62 màu + 2 gradient + 5 hình dạng)"]
    FEAT --> RIP["Phân loại độ chín: SoftVotingTop3 (ExtraTrees n_jobs=1 + HistGB + SVM)"]
    SEG --> CROP["Che nền đen + Cắt crop padding 0.08 + Resize 224x224"]
    CROP --> QUA["Phân loại chất lượng: EfficientNet-B0 (Fresh / Rotten)"]
    RIP --> OUT["WebSocket /ws/realtime + Tổng hợp 10 khung hình"]
    QUA --> OUT
```

---

## 2. Thành phần & Checkpoints chính thức (Đã đóng băng)

| Thành phần | Module cài đặt | Tệp checkpoint & SHA256 | Tham số chính |
|---|---|---|---|
| Phân đoạn trái cà chua | `backend/vision/deep_seg.py` | `models/yolo11n-seg-tomato.pt` (`5.74 MB`)<br>`SHA256: 6063005fba9b2b6709a032859902efd8fbf405ba7f5dd8cffef2afdb533e2d15` | `imgsz=320`, `conf=0.20`, lớp `0: tomato`, chọn mask lớn nhất $\ge 1\%$ + thành phần liên thông lớn nhất |
| Phân loại độ chín | `backend/vision/ripeness.py`, `features.py`, `pipeline.py` | `models/ripeness_best_model.joblib` (`90.90 MB`)<br>`SHA256: ebf7509343cfbc5935e4f2c38117aa2779d89c25c0c0eb4e41de9a33154d59a7` | `SoftVotingTop3` (`ExtraTrees n_jobs=1` + `HistGB` + `Calibrated SVM`), 69 đặc trưng, `predict_proba` 1 lần |
| Phân loại chất lượng | `backend/vision/deep_quality.py` | `models/quality_deep_best.pt` (`15.59 MB`)<br>`SHA256: bd5f0fd2d1e078ac23660bca713fd98e7f46490355b46bae6a3a821372dfbd91` | `EfficientNet-B0`, `224×224`, che nền đen + padding `0.08`, ImageNet Normalize |
| Khử phản quang & Kiểm thử đơn ảnh | `backend/vision/defects.py` (`khu_choi_inpaint`), `geometry.py`, `pipeline.py` | Không dùng model học máy | Giữ `khu_choi_inpaint` cho khử chói trước trích 69 đặc trưng và các hàm đơn ảnh phục vụ kiểm thử/tái lập; đã loại bỏ khoanh vùng khuyết tật khỏi UI/API. |
| API & Camera | `backend/app/main.py`, `frontend/src/App.tsx` | — | `GET /api/v1/health`, `WS /ws/realtime` (chỉ còn chế độ quét Camera 10 khung hình, `>= 4/10` `Rotten`). |
