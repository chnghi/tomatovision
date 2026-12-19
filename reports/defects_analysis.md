# Phân tích khoanh vùng nghi ngờ khuyết tật bề mặt (TV-07)

## 1. Phương pháp

Module `backend/vision/defects.py` thực hiện khoanh vùng bất thường theo bốn bước xử lý ảnh số truyền thống bên trong mask quả:
1. Phát hiện và loại bỏ vùng phản xạ chói sáng (HSV: độ bão hòa thấp `S <= 45`, độ sáng rất cao `V >= 225`, cắt gọn trong mask quả trước khi giãn).
2. Tính màu đại diện của chính trái cà chua bằng trung vị (median) trong CIELAB và khoảng cách màu cục bộ Delta E.
3. Kết hợp bốn dấu hiệu bất thường trong vùng nội tại của quả: vùng tối/thâm, vùng nâu/úng mất sắc tố, vùng mốc xám/trắng (không phải chói) và vùng nhăn/nứt có biên độ Laplacian cục bộ cao.
4. Làm sạch bằng Opening/Closing, loại đốm nhiễu nhỏ và cắt tuyệt đối theo mask quả (`mask_loi` không bao giờ vượt ra ngoài `mask_qua`).

## 2. Thống kê ước tính trên tập Validation (Quality Grading)

Do bộ dữ liệu không có ground-truth mask khuyết tật từng pixel, không tính IoU/Dice vùng lỗi mà chỉ báo cáo phân bố tỷ lệ vùng nghi ngờ ước tính và đánh giá định tính trên ảnh overlay:

| Lớp ảnh (Validation) | Số ảnh | Trung bình (%) | Trung vị (%) | Phân vị 25% | Phân vị 75% |
|---|---:|---:|---:|---:|---:|
| Fresh | 128 | 20.96% | 16.82% | 9.57% | 28.77% |
| Rotten | 38 | 44.81% | 46.25% | 33.02% | 53.32% |

## 3. Minh họa trường hợp đúng và dễ nhầm

![Minh họa khoanh vùng nghi ngờ khuyết tật](defects_examples.png)

- Fresh – bề mặt sạch (`IMG_20230323_234234.jpg`): tỷ lệ nghi ngờ 1.44%, 2 vùng liên thông.
- Fresh – có vùng nghi ngờ (dễ nhầm bóng/cuống) (`IMG_20230111_135427.jpg`): tỷ lệ nghi ngờ 60.09%, 1 vùng liên thông.
- Rotten – phát hiện vùng bất thường rõ (`IMG_20230130_024147.jpg`): tỷ lệ nghi ngờ 79.35%, 1 vùng liên thông.
- Rotten – tỷ lệ khoanh thấp (trường hợp khó) (`IMG_20230323_234327.jpg`): tỷ lệ nghi ngờ 5.45%, 3 vùng liên thông.

## 4. Các hiện tượng dễ gây nhầm lẫn

- Cuống lá hoặc đài xanh đậm trên trái tươi: có màu tối và độ nhám cục bộ cao nên dễ bị khoanh thành vùng nghi ngờ.
- Bóng đổ gắt ở phần tiếp xúc mặt bàn: làm kênh L* giảm sâu cục bộ, dễ nhầm thành vết thâm.
- Phản xạ sáng mạnh ở mép điểm chói: vùng chuyển tiếp quanh điểm chói có độ bão hòa giảm nên đôi khi bị khoanh nhẹ nếu ánh sáng gắt.
- Vùng chuyển màu tự nhiên ở quả đang chín: độ lệch màu Lab so với trung vị có thể lớn nếu quả nửa xanh nửa đỏ.
- Vùng nghi ngờ không đồng nghĩa với kết luận bệnh học; phân loại Fresh/Rotten được thực hiện riêng bởi mô hình SVM ở TV-08.
