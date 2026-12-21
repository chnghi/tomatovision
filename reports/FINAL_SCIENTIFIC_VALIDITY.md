# TỔNG HỢP TÍNH HỢP LỆ KHOA HỌC CUỐI CÙNG (FINAL SCIENTIFIC VALIDITY)

1. **Tách biệt dữ liệu & chống rò rỉ:**
   - Tập độ chín (`Laboro`): `Train = 6.557` (`514` ảnh), `Val = 1.224` (`129` ảnh), `Test = 1.996` (`161` ảnh) tách theo `original_image_id`, đảm bảo không giao nhau ảnh gốc giữa các tập.
   - Tập phân đoạn `YOLO11n-seg-tomato`: giữ nguyên đúng 3 tập `514 / 129 / 161` ảnh gốc và `9.777` instances polygon độc lập.
   - Tập chất lượng `EfficientNet-B0`: tách theo video (`13` video Train `1.281` crops, `2` video Val `327` crops).
2. **Các hạn chế phương pháp luận được ghi nhận trung thực:**
   - **Laboro Test đã được quan sát:** Tập `1.996` crops Test đã được đánh giá qua Phase 1, Phase 2 và lần đóng băng cuối; do đó không tuyên bố đây là tập chưa từng sử dụng. Mọi tinh chỉnh tham số suy luận (`imgsz=320, conf=0.20`) chỉ thực hiện trên Validation.
   - **Chưa có tập Test độc lập cho `EfficientNet-B0` (`Fresh`/`Rotten`):** Tập Validation chỉ gồm 2 video (`fresh_08`, `rotten_07`) với các frame liên tiếp có tương quan cao, dẫn tới hiện tượng bão hòa (`0.9969–1.0000`). Kết quả này chưa đủ chứng minh khả năng tổng quát hóa trên nhiều giống cà chua và điều kiện ánh sáng mới.
   - **Calibrated SVM nội bộ:** `CalibratedClassifierCV(cv=3)` trong `train_ripeness.py` chia fold ngẫu nhiên nội bộ thay vì `GroupKFold` theo `original_image_id`.
   - **Phạm vi 1 lớp `0: tomato`:** Mô hình phân đoạn fine-tuned không phân biệt được vật thể tròn màu đỏ tương tự cà chua (như bóng đỏ trơn) nếu không có lớp âm tính.
   - **Phạm vi chất lượng:** Không có ground-truth defect mask; đã loại chức năng khoanh vùng và tỷ lệ khuyết tật khỏi ứng dụng. EfficientNet-B0 phân loại chất lượng bề mặt độc lập, không nhận 69 đặc trưng hoặc tỷ lệ khuyết tật làm đầu vào. Chất lượng không quan sát được ở mặt khuất hoặc bên trong.
3. **Tính nhất quán số liệu:** Tất cả báo cáo phân tách rõ ràng giữa: (a) mô hình COCO cũ vs mô hình Fine-tuned mới; (b) Validation vs Test; (c) hiệu năng mô hình thành phần vs End-to-End; (d) Accuracy toàn bộ mẫu vs Accuracy trên mẫu chấp nhận.
