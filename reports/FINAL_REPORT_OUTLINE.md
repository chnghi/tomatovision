# ĐỀ CƯƠNG BÁO CÁO WORD CUỐI CÙNG (< 30 TRANG NỘI DUNG CHÍNH)

**Cấu trúc đề xuất:** Tổng `25–28` trang nội dung chính (không tính trang bìa, lời cảm ơn, mục lục, danh mục hình/bảng, tài liệu tham khảo).

---

## Phân bổ chương & dung lượng

| Phần | Nội dung chính | Dung lượng | Biểu đồ / Bảng sử dụng |
|---|---|---:|---|
| **Phần 1. Mở đầu** | Bài toán phân loại cà chua sau thu hoạch, mục tiêu (độ chín 3 lớp, chất lượng `Fresh`/`Rotten`, hình học 2D, camera thời gian thực), phạm vi (1 trái/ảnh, không dùng phần cứng chuyên dụng). | 2 trang | — |
| **Phần 2. Cơ sở lý thuyết** | Không gian màu RGB, Circular HSV, CIELAB; YOLO11n-seg; ExtraTrees, HistGB, SVM + Platt Calibration, Soft Voting; EfficientNet-B0 (kèm ResNet18, MobileNetV3); Telea Inpainting. | 4 trang | Trích dẫn 14 tài liệu trong `SCIENTIFIC_REFERENCES.md` |
| **Phần 3. Phân tích & Thiết kế giải pháp** *(Trọng tâm)* | Kiến trúc tổng thể V2; chuẩn bị dữ liệu & fine-tune `YOLO11n-seg-tomato`; bộ 69 đặc trưng & `SoftVotingTop3`; tiền xử lý che nền đen `EfficientNet-B0`; tối ưu suy luận (`n_jobs=1`, 1-call `predict_proba`) và cơ chế quét Camera 10 khung hình qua WebSocket. | **11 trang** | Sơ đồ `FINAL_SYSTEM_ARCHITECTURE.md`, `yolo_data_samples.png`, `preprocessing_steps.png` |
| **Phần 4. Thực nghiệm & Đánh giá** *(Trọng tâm)* | 1. Dữ liệu (`yolo_data_distribution.png`, `dataset_distribution.png`).<br>2. Huấn luyện & đối chứng `YOLO11n-seg` (`yolo_training_curves.png`, `yolo_comparison_metrics.png`, `yolo_miss_rate_by_ripeness.png`, bảng tối ưu `imgsz/conf`).<br>3. Kết quả độ chín End-to-End & Ablation Study (`ripeness_model_comparison.png`, `ablation_features.png`, `final_ripeness_confusion_matrix.png`).<br>4. Đối chứng 3 CNN chất lượng (`quality_model_comparison_metrics.png`, `quality_model_params_latency.png`, `confusion_matrix_deep.png`).<br>5. Tối ưu hiệu năng (`inference_optimization_comparison.png`) & hạn chế khoa học. | **9 trang** | Số liệu chuẩn từ `FINAL_EXPERIMENTAL_RESULTS.md` |
| **Phần 5. Kết luận & Hướng phát triển** | Tổng kết kết quả đạt được, nêu rõ 5 hạn chế trong `FINAL_SCIENTIFIC_VALIDITY.md`, hướng mở rộng (bổ sung tập Test độc lập chất lượng, nhận diện đa trái, thêm lớp âm tính cho YOLO). | 2 trang | — |
