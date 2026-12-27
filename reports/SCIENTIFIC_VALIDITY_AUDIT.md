> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# KIỂM ĐỊNH TÍNH HỢP LỆ KHOA HỌC (SCIENTIFIC VALIDITY AUDIT)

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

**Dự án:** TomatoVision (nhánh `feat/banad`)  
**Kiến trúc đang vận hành:** `YOLO11n-seg` (phân đoạn) + `SoftVotingTop3` trên 69 đặc trưng (độ chín) + `EfficientNet-B0` (chất lượng `Fresh`/`Rotten`) + Hình học 2D theo pixel + Phát hiện vùng nghi ngờ khuyết tật + Quét camera 10 khung hình qua WebSocket.

---

## 1. Kiểm kê hiện trạng tài nguyên và mức độ xác minh

| Hạng mục | Trạng thái | Đường dẫn minh chứng | Nhận xét kiểm định |
|---|---|---|---|
| Kiến trúc vận hành kết hợp học sâu và học máy | **VERIFIED** | `backend/vision/pipeline.py`, `backend/app/main.py`, `frontend/src/App.tsx` | Đã loại bỏ chế độ chế độ truyền thống và SVM chất lượng; `105/105` pytest và live API/WS đều chạy khớp. |
| Phân đoạn `YOLO11n-seg` | **VERIFIED** | `reports/YOLO_SEGMENTATION_EVALUATION.md`, `outputs/yolo_seg_test_summary.json` | Đã đánh giá đầy đủ trên 1.996 crops (`IoU Median=0.8054`, `Mean=0.5466`, mask rỗng `31.91%`) và 161 ảnh gốc (`78.88%` phát hiện mask). |
| Phân loại độ chín (`SoftVotingTop3`) | **VERIFIED** | `reports/END_TO_END_RIPENESS_EVALUATION.md`, `reports/ABLATION_STUDY.md`, `outputs/end_to_end_ripeness_test.json` | Đã kiểm chứng cả kết quả lịch sử (`Macro-F1=0.9112`) lẫn end-to-end với `YOLO11n-seg` (`Acc=0.9072` trên `1.358` mẫu chấp nhận; `0.6172` trên toàn bộ `1.996` mẫu) và Ablation Study 69 đặc trưng. |
| Phân loại chất lượng (`EfficientNet-B0`) | **PARTIAL** | `scripts/extract_and_crop.py`, `scripts/finetune_efficientnet.py`, `models/quality_deep_best.pt` (`SHA256: BD5F0FD2...`), `reports/charts/quality_deep_metrics.json` | Chỉ có Train (1.281 ảnh, 7+6 video) và Val (327 ảnh, 1+1 video); **chưa có tập Test độc lập**. |
| Hình học 2D theo pixel | **VERIFIED** | `backend/vision/geometry.py`, `backend/tests/test_geometry.py` | Công thức hình học 2D theo đơn vị pixel cài đặt đúng và được kiểm chứng bằng unit test. |
| Phát hiện khuyết tật bề mặt | **PARTIAL** | `backend/vision/defects.py` | Có khử lóa `INPAINT_TELEA` và lọc MAD theo CIELAB/Laplacian, nhưng **chưa có ground-truth defect mask** để tính IoU/F1; hiện chỉ kiểm chứng định tính và unit test. |
| Tổng hợp camera 10 khung hình | **PARTIAL** | `frontend/src/App.tsx` (dòng 267–321), `backend/app/main.py` | Tham số `window=10`, EMA `0.75/0.25`, ngưỡng `>= 4/10` frame `Rotten` là **tham số kinh nghiệm**, chưa có thực nghiệm đối chứng 1-frame vs 10-frame. |
| Tài liệu đánh giá phân đoạn cũ | **OUTDATED** | `outputs/segmentation_test_summary.json`, `outputs/latency_profile.json`, `outputs/robustness_results.json` | Đo trên `HYBRID_OR_GC` và SVM V1 trước đây; **không được dùng** để đại diện cho hiệu năng `YOLO11n-seg` và `EfficientNet-B0` hiện tại. |
| Đồng bộ `README.md` và mã nguồn | **VERIFIED** | `README.md`, `backend/requirements.txt`, `.gitignore` | Đã cập nhật đúng theo kiến trúc học sâu và bổ sung `torch`, `torchvision`, `ultralytics`. |

---

## 2. Kiểm định chi tiết từng thành phần & phát hiện sai lệch

### 2.1. Phân đoạn `YOLO11n-seg` (`backend/vision/deep_seg.py`)
- **Nguồn & cấu hình thực tế:** Checkpoint `models/yolo11n-seg.pt` (`2.876.848` tham số, `task="segment"`, **pretrained COCO 80 lớp**, chưa fine-tune riêng trên lớp cà chua). Trong COCO 80 lớp không có lớp `tomato`, nên mô hình thực tế phân đoạn dựa trên khả năng tổng quát hình thái vật thể nổi bật (thường nhận diện vào các lớp gần như `apple`, `orange`, `sports ball`, v.v.) và bỏ qua lớp `0` (`person`).
- **Suy luận thực tế:** `imgsz=320`, `conf=0.25`, giữ lại các mask có diện tích pixel $\ge 1\%$ diện tích ảnh, chọn mask có diện tích lớn nhất, resize mask về kích thước ảnh đầu vào bằng `INTER_NEAREST`, sau đó lấy thành phần liên thông lớn nhất (`lay_vung_lon_nhat`).
- **Sai lệch Train vs Inference:** Khi tạo dữ liệu cho `EfficientNet-B0` trong `scripts/extract_and_crop.py`, tác giả dùng `imgsz=640`, `conf=0.15`, chọn theo diện tích bounding box `boxes.xyxy`, không lọc `cls_id == 0` và không qua `lay_vung_lon_nhat`. Ở suy luận thực tế lại dùng `imgsz=320`, `conf=0.25`. Mức chênh lệch này nhỏ với ảnh 1 trái cà chua rõ nét nhưng cần được ghi nhận trung thực và đánh giá độ nhất quán.

### 2.2. Phân loại độ chín `SoftVotingTop3` (`backend/vision/ripeness.py`, `scripts/train_ripeness.py`)
- **Tính độc lập tập dữ liệu:** `train_ripeness.py` (dòng 227–233) kiểm tra tường minh giao tập `original_image_id` giữa `train` (514 ảnh, 6.557 crops), `val` (129 ảnh, 1.224 crops) và `test` (161 ảnh, 1.996 crops), đảm bảo không có crop từ cùng một ảnh gốc xuất hiện ở cả Train và Test.
- **Lỗ hổng phương pháp luận nội bộ:**
  1. Trong `build_candidates()` (`scripts/train_ripeness.py`, dòng 74), `SVM` dùng `CalibratedClassifierCV(svc_goc, cv=3, ensemble=False)` với chia fold ngẫu nhiên nội bộ, **không nhóm theo `original_image_id`** (`GroupKFold`). Các crop cùng ảnh gốc có thể cùng nằm trong fold train và fold calibration của Platt scaling.
  2. **Không tương đương mask giữa Train và Inference:** `outputs/ripeness_features.csv` được trích xuất trên crop bằng `phan_doan_hybrid_or_grabcut`, trong khi suy luận học sâu hiện tại (`backend/vision/pipeline.py`) dùng mask của **`YOLO11n-seg`** kèm khử lóa `khu_choi_inpaint` trước khi trích 69 đặc trưng (`_du_doan_do_chin_tu_mask`, dòng 76). Vì vậy, chỉ số Test (`Macro-F1 = 0.9112`) trong `outputs/classification_metrics.json` phản ánh đúng hiệu năng của `SoftVotingTop3` trên mask cũ, **chưa chứng minh trực tiếp độ chính xác end-to-end khi ghép sau `YOLO11n-seg` + `khu_choi_inpaint`**.
  3. Khả năng tổng quát hóa ngoài phân phối (domain shift): theo `outputs/real_world_validation.json` (đo trước đó), trên các tập ngoài Laboro như `tomato_fruits_Unripe` (93 ảnh) và `maturity_detection_Mature` (100 ảnh), tỷ lệ khớp nhãn gốc giảm mạnh do khác biệt định nghĩa ranh giới `SEMI_RIPE` và điều kiện ánh sáng.

### 2.3. Phân loại chất lượng `EfficientNet-B0` (`backend/vision/deep_quality.py`, `scripts/finetune_efficientnet.py`)
- **Độc lập dữ liệu:** `scripts/extract_and_crop.py` tách theo video: Train gồm 7 video `fresh_01..07` (703 ảnh) + 6 video `rotten_01..06` (578 ảnh) = `1.281` ảnh; Val gồm **chỉ 1 video `fresh_08` (144 ảnh) + 1 video `rotten_07` (183 ảnh) = `327` ảnh**. Không có hiện tượng rò rỉ frame giữa Train và Val.
- **Hạn chế nghiêm trọng cần báo cáo:**
  1. **Chưa có tập Test độc lập:** Không thể gọi `Accuracy = 0.9969` / `Macro-F1 = 0.9969` trên `val` là kết quả Test. Hơn nữa `val` chỉ có đúng 2 video (`fresh_08`, `rotten_07`), nên các frame liên tiếp (lấy mẫu mỗi 8 frame) có tương quan cao; `n = 327` ảnh Val không tương đương `327` trái cà chua độc lập.
  2. **Nguồn gốc đường cong huấn luyện (`reports/charts/training_curves_deep.png`):** `finetune_efficientnet.py` khi train `models/quality_deep_best.pt` không lưu log loss/F1 ra file JSON. Do đó `training_history_deep.json` và `training_curves_deep.png` được tạo bằng một lượt chạy tái lập lại cùng seed/cấu hình trong `scripts/generate_dl_report.py` (không ghi đè `models/quality_deep_best.pt`). Phải ghi rõ đây là **đường cong tái lập trên cùng cấu hình** trong chú thích báo cáo.

### 2.4. Hình học 2D & Khuyết tật (`geometry.py`, `defects.py`)
- Công thức trong `geometry.py` (`dien_tich_px2`, `chu_vi_px`, $d = \sqrt{4A/\pi}$, độ tròn $4\pi A / P^2$, độ lệch tâm $\sqrt{1 - (b/a)^2}$, độ lồi $A / A_{\text{hull}}$) đúng về mặt toán học trên không gian pixel 2D.
- `phat_hien_khuyet_tat` sử dụng các ngưỡng kinh nghiệm (`S <= 115, V >= 175`, opening `15x15`, `mad_lech`, `a* > 132` loại cuống xanh) và ở giai đoạn này chỉ đóng vai trò hiển thị trực quan (`ty_le_pct`, `overlay`), không tham gia quyết định nhãn `Fresh`/`Rotten` ở backend thời điểm đó.

---

## 3. Kết luận tổng hợp về tính hợp lệ

1. **Hợp lệ để bảo vệ:** Quy trình chia tách `SoftVotingTop3` theo `original_image_id`, tách video ở `EfficientNet-B0`, chuẩn hóa không gian màu/đặc trưng chỉ fit trên Train (`Pipeline`), và kiến trúc học sâu vận hành thống nhất không còn rẽ nhánh V1.
2. **Điểm yếu lớn nhất cần bổ sung trước khi bảo vệ:** (a) Cải thiện/fine-tune `YOLO11n-seg` cho lớp cà chua để giảm tỷ lệ mask rỗng; (b) Tập Test độc lập cho `Fresh/Rotten` (khác video/khác trái).
