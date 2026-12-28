# ĐỀ CƯƠNG BÁO CÁO WORD CUỐI CÙNG (BẢN v3)

**Trạng thái:** Đã hoàn thiện vào `TomatoVision_BaoCao_Final.docx` (**33 trang vật lý**, **27 trang nội dung đánh số** `<= 30`, đầy đủ công thức OMML, Danh sách hình/bảng không in đậm và 23 tài liệu tham khảo).

---

## Phân bổ chương & minh chứng thực tế

| Phần | Nội dung chính | Biểu đồ / Bảng sử dụng |
|---|---|---|
| **Phần 1. Mở đầu** | Bài toán phân loại ngoại quan cà chua đa quả từ video, mục tiêu (độ chín 3 mức, chất lượng `Fresh`/`Rotten`, overlay realtime, giải thích `Grad-CAM++`), định vị 5 khối sản xuất và phạm vi đóng góp (Khối 2 + bản mẫu Khối 3). | — |
| **Phần 2. Cơ sở lý thuyết** | Không gian màu RGB, Circular HSV, CIELAB; `YOLO11n-seg`; hình thái học; theo dõi đa đối tượng (`Hungarian` + `Re-ID Lost Gallery` Cosine/EMA); 76 đặc trưng (gồm 10 ĐT 4 góc phần tư); `SVM`, `HistGradientBoosting`, `SoftVote_HGB_SVM` + `class_scales`; `EfficientNet-B0` + `Multi-Scale Grad-CAM++` & `CIELAB ΔE`; chỉ số phân đoạn, phân loại và `MOT` (`MOTA`, `IDF1`, `MAE`). | Bảng 2.1; công thức chuẩn Word OMML và trích dẫn `[1]`–`[23]` |
| **Phần 3. Phân tích & Thiết kế giải pháp** | Kiến trúc 5 khối & phạm vi đề tài; chuẩn bị dữ liệu Laboro & 4 nguồn ngoại lai chất lượng v3 (`5.749` ảnh `320×320`: `Train 3.110`, `Val 1.359`, `Test 1.280` xuất / `1.277` hợp lệ; tách bạch với bước lọc v2 `13.403 → 11.535 → 4.872` ảnh `224×224`); tiền xử lý khử chói Telea; phân đoạn `YOLO11n-seg v2` (`12 epoch, 320px`); độ chín `SoftVote_HGB_SVM` (`76` ĐT, `8,21 MB`); chất lượng `EfficientNet-B0 v3` (`320×320`, `16 epoch, Weighted CE`, ngưỡng `0,6588`); REST API FastAPI (`/health`, `/analyze-frame`, `/analyze-video`) + React `VideoEvalPanel`; 4 nhóm giới hạn kỹ thuật. | Hình 3.1–3.4; Bảng 3.1–3.6 (kèm SHA-256 3 checkpoint) |
| **Phần 4. Thực nghiệm & Đánh giá** | 1. Phân đoạn Laboro Test (`1.996` crops) & tiến trình v2 (`seg_v2_progression.png`).<br>2. Độ chín End-to-End v3 (`final_ripeness_confusion_matrix.png`) & ablation đặc trưng.<br>3. Chất lượng: đối chứng 3 CNN không bão hòa (`quality_3backbone_v2_comparison.png`) và ma trận nhầm lẫn v3 Test độc lập `1.277` mẫu (`final_quality_v3_confusion_matrix.png`).<br>4. Đối chứng tham số video, độ nhạy ngưỡng, `Re-ID` vs `No-ReID` (`tracking_reid_ablation.png`), kiểm thử 112/112 test, kiểm định 2 video CVAT (`Hình 4.6`, `Hình 4.7`), đối chiếu trực quan 27 quả (`video_per_fruit_gt.csv`) và stress-test `NeSTCount`. | Hình 4.1–4.7 (kèm 4.2b, 4.4b, 4.5b); Bảng 4.1–4.15; 12 JSON gốc tại `reports/evidence/` |
| **Phần 5. Kết luận & Hướng phát triển** | Tổng kết 3 đóng góp lõi v3, nêu rõ các hạn chế phương pháp luận (`FINAL_SCIENTIFIC_VALIDITY.md`) và 3 hướng phát triển (GMC tracking, bộ dữ liệu polygon vết bệnh & nhãn phân loại video lớn hơn, kết nối JSON–PLC). | 23 tài liệu tham khảo `[1]`–`[23]` |
