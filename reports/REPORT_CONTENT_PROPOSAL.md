> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# ĐỀ XUẤT NỘI DUNG BỔ SUNG VÀO BÁO CÁO WORD (GIỚI HẠN < 30 TRANG)

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

Tài liệu này đề xuất cấu trúc và công thức chuẩn (khớp 100% mã nguồn hiện tại) để đưa vào báo cáo chính thức, tập trung trọng tâm vào **Phần 3 — Phân tích, thiết kế giải pháp** và **Phần 4 — Thực nghiệm và đánh giá**.

---

## 1. Phân bổ dung lượng đề xuất (Tổng 24–28 trang nội dung chính)

| Chương / Phần | Nội dung trọng tâm | Dung lượng đề xuất |
|---|---|---:|
| **Phần 1. Mở đầu** | Bài toán phân loại cà chua sau thu hoạch, mục tiêu, phạm vi (1 trái/ảnh, camera thời gian thực, không dùng phần cứng chuyên dụng). | 2–3 trang |
| **Phần 2. Cơ sở lý thuyết** | Không gian màu (RGB, HSV tuần hoàn, CIELAB); YOLO11n-seg; ExtraTrees, HistGradientBoosting, SVM + Platt Calibration, Soft Voting; EfficientNet-B0; Telea Inpainting. | 4–5 trang |
| **Phần 3. Phân tích & Thiết kế giải pháp (Trọng tâm)** | Sơ đồ kiến trúc học sâu; quy trình phân đoạn `YOLO11n-seg`; trích xuất 69 đặc trưng & `SoftVotingTop3`; tiền xử lý che nền đen & `EfficientNet-B0`; công thức hình học 2D theo pixel, khuyết tật & cơ chế camera 10 khung hình. | **10–11 trang** |
| **Phần 4. Thực nghiệm & Đánh giá (Trọng tâm)** | Dữ liệu (`Laboro`, `data/deep_quality_cls`); kết quả định lượng (`SoftVotingTop3`, `EfficientNet-B0`); độ trễ; phân tích lỗi & các giới hạn phương pháp luận. | **7–8 trang** |
| **Phần 5. Kết luận & Hướng phát triển** | Tóm tắt kết quả đạt được, hạn chế (thiếu Test độc lập chất lượng, `YOLO11n-seg` pretrained COCO), hướng mở rộng. | 1–2 trang |

---

## 2. Hệ thống công thức toán học chuẩn (đã đối chiếu mã nguồn)

### 2.1. Đặc trưng Hue tuần hoàn và tỷ lệ màu (`backend/vision/features.py`)
Trong OpenCV, kênh Hue $H_i \in [0, 180)$ tương ứng góc $\theta_i = \frac{2\pi H_i}{180}$ (rad) trên vòng tròn màu. Với tập $N$ pixel bên trong mask (`fg`):
$$\bar{s}_H = \frac{1}{N}\sum_{i=1}^{N}\sin\theta_i, \qquad \bar{c}_H = \frac{1}{N}\sum_{i=1}^{N}\cos\theta_i$$
$$\bar{\theta}_H = \operatorname{atan2}(\bar{s}_H, \bar{c}_H) \bmod 2\pi, \qquad \sigma_H = \sqrt{\max\!\left(0, -2\ln\sqrt{\bar{s}_H^2 + \bar{c}_H^2}\right)}$$
- Chênh lệch kênh đỏ–lục chuẩn hóa (`norm_rg`): $\text{norm\_rg}_i = \frac{R_i - G_i}{R_i + G_i + \epsilon}$ ($\epsilon = 10^{-6}$).
- Độ lớn gradient biên (`grad_mag`): $G_i = \sqrt{G_{x,i}^2 + G_{y,i}^2}$ tính từ toán tử Sobel $3\times 3$ trên ảnh xám.

### 2.2. Kết hợp xác suất `SoftVotingTop3` (`scripts/train_ripeness.py`)
Với 3 mô hình $\mathcal{M} = \{\text{ExtraTrees}, \text{HistGradientBoosting}, \text{Calibrated SVM RBF}\}$ có trọng số đều:
$$\hat{y} = \arg\max_{c \in \{\text{UNRIPE}, \text{SEMI\_RIPE}, \text{RIPE}\}} \frac{1}{3}\sum_{m \in \mathcal{M}} P_m(c \mid \mathbf{x})$$
Tiêu chí chọn siêu tham số trên tập Validation:
$$\text{Score} = \text{Macro-F1}_{\text{val}} + 0.05 \times \text{BalancedAccuracy}_{\text{val}}$$

### 2.3. Chuẩn hóa đầu vào `EfficientNet-B0` (`backend/vision/deep_quality.py`)
Từ mask nhị phân $M$, tạo ảnh che nền đen $\tilde{I}(u,v) = I(u,v) \cdot \mathbb{I}[M(u,v) > 0]$, cắt khung bao $[x_1, x_2] \times [y_1, y_2]$ mở rộng mỗi chiều theo tỷ lệ $0.08$, resize về $224 \times 224$ và chuẩn hóa từng kênh RGB theo ImageNet ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

### 2.4. Phân tích hình học 2D theo pixel (`backend/vision/geometry.py`)
Từ contour lớn nhất có diện tích $A$ (px$^2$), chu vi $P$ (px), bán trục lớn $a$ và bán trục nhỏ $b$ (`cv2.fitEllipse` khi số điểm $\ge 5$):
$$d_{\text{eq}} = \sqrt{\frac{4A}{\pi}}, \qquad C = \frac{4\pi A}{P^2}, \qquad e = \sqrt{1 - \left(\frac{b}{a}\right)^2}, \qquad \text{Solidity} = \frac{A}{A_{\text{hull}}}, \qquad \text{AspectRatio} = \frac{a}{b}$$

### 2.5. Phát hiện vùng nghi ngờ khuyết tật (`backend/vision/defects.py`)
Sau khi khử vùng phản sáng ($S \le 115, V \ge 175$) bằng `INPAINT_TELEA` (`inpaintRadius=5`) và loại cuống xanh khi $\text{median}(a^*) > 132$, độ lệch màu CIELAB so với trung vị $(\tilde{L}, \tilde{a}, \tilde{b})$ là:
$$\Delta E_{\text{med}}(p) = \sqrt{(L_p - \tilde{L})^2 + (a_p - \tilde{a})^2 + (b_p - \tilde{b})^2}$$
Ngưỡng thích nghi dựa trên độ lệch tuyệt đối trung vị (MAD):
$$\tau_{\Delta E} = \max\big(18.0,\, \operatorname{med}(\Delta E) + 2.3\,\operatorname{MAD}(\Delta E)\big)$$

### 2.6. Tổng hợp ổn định luồng camera 10 khung hình (`frontend/src/App.tsx`)
- Khung bao $\mathbf{b}_t$ làm mượt bằng EMA: $\hat{\mathbf{b}}_t = 0.75\,\hat{\mathbf{b}}_{t-1} + 0.25\,\mathbf{b}_t$.
- Sau khi thu đủ $T = 10$ khung hình hợp lệ: nhãn độ chín lấy theo **bỏ phiếu đa số**, nhãn chất lượng chốt `Rotten` nếu số khung hình `Rotten` $\ge 4/10$ (ngược lại là `Fresh`).

---

## 3. Danh sách hình/bảng đưa vào Phần 4 (khuyến nghị chọn lọc)

1. `reports/charts/dataset_distribution.png` — Phân bố dữ liệu video `Fresh`/`Rotten`.
2. `reports/charts/preprocessing_steps.png` — Minh họa `Frame gốc | Mask YOLO11n-seg | Crop 224x224`.
3. `reports/charts/ripeness_model_comparison.png` + bảng từ `outputs/model_comparison.csv`.
4. `outputs/confusion_matrix_softvotingtop3.png` — Ma trận nhầm lẫn độ chín (`Test n=1.996`).
5. `reports/charts/confusion_matrix_deep.png` + `roc_pr_curve_deep.png` + `training_curves_deep.png` (ghi chú rõ đánh giá trên tập Val `n=327` và đường cong tái lập).
6. Bảng và biểu đồ độ trễ toàn pipeline học sâu: `reports/charts/pipeline_latency_breakdown.png` (`48.42 ms` cho 2 model DL; `450.28 ms` toàn bộ pipeline ở `320px`).
7. Kết quả đánh giá phân đoạn `YOLO11n-seg` (`reports/charts/yolo_seg_success.png`, `yolo_seg_failures.png`) và Ablation Study (`reports/charts/ablation_features.png`).
