> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# CƠ SỞ VÀ MINH CHỨNG LỰA CHỌN TỪNG MÔ HÌNH

**Dự án:** TomatoVision (nhánh `feat/banad`)  
**Phạm vi:** Giải trình cơ sở lý thuyết, thông số thực tế và bằng chứng thực nghiệm cho 3 mô hình cốt lõi trong pipeline học sâu (`YOLO11n-seg`, `SoftVotingTop3`, `EfficientNet-B0`).

---

## 1. Phân đoạn đối tượng: `YOLO11n-seg-tomato` (`backend/vision/deep_seg.py`)

### 1.1. Cấu hình thực tế trong checkpoint
- **Tệp trọng số:** `models/yolo11n-seg-tomato.pt` (`SHA256: 6063005f...`, fine-tuned 20 epochs trên Laboro Tomato `804` ảnh / `9.777` instances, 1 lớp `0: tomato`).
- **Tham số suy luận tối ưu trên Validation:** `imgsz=320`, `conf=0.20`, không lọc `cls_id == 0`, chọn mask có diện tích pixel lớn nhất $\ge 1\%$ diện tích ảnh và giữ thành phần liên thông lớn nhất (`lay_vung_lon_nhat`).

### 1.2. Lý do lựa chọn (kèm phạm vi chứng minh)
- **Độ chính xác & độ phủ trên Validation (`n = 1.224`):** So với bản gốc COCO (`IoU Mean = 0.5703`, mask rỗng `29.25%`), bản fine-tuned ở `imgsz=320, conf=0.20` đạt **`IoU Mean = 0.7424`**, **`Dice Mean = 0.8016`**, giảm mask rỗng xuống **`8.66%`** và giữ độ trễ **`24.57 ms`** Median (`35.98 ms` P95).
- **Giới hạn minh chứng:** Do chỉ có 1 lớp `0: tomato`, mô hình có thể nhận diện nhầm vật thể tròn đỏ giống cà chua; ngoài ra tập Laboro Test đã được quan sát qua Phase 1 & Phase 2 nên cần dành đánh giá cuối cho dữ liệu độc lập mới.

---

## 2. Phân loại độ chín: `SoftVotingTop3` trên 69 đặc trưng (`backend/vision/ripeness.py`)

### 2.1. Bảng so sánh 6 mô hình ứng viên
Nguồn số liệu: `outputs/model_comparison.csv`, `outputs/classification_metrics.json` (`Train = 6.557`, `Val = 1.224`, `Test = 1.996` crops từ bộ Laboro Tomato, tách nhóm theo `original_image_id`).

| Mô hình | Cấu hình tốt nhất | Val Macro-F1 | Val Bal. Acc | Test Acc | Test Macro-F1 | Test Bal. Acc | Test `SEMI_RIPE` Recall | Thời gian Test (ms / ms/mẫu) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `KNN` | `k=21, weights=uniform` | 0.8810 | 0.8781 | 0.9269 | 0.8806 | 0.8771 | 0.7522 | 82.68 (`0.0414`) |
| `RandomForest` | `n=300, max_depth=None, cw=None` | 0.8931 | 0.8937 | 0.9354 | 0.8927 | 0.8879 | 0.7611 | 199.64 (`0.1000`) |
| `SVM` | `C=5.0, class_weight=balanced` | 0.8953 | 0.9050 | 0.9429 | 0.9057 | 0.9092 | 0.8230 | 383.97 (`0.1924`) |
| `ExtraTrees` | `n=300, max_depth=None, cw=balanced` | 0.8957 | 0.8968 | 0.9359 | 0.8950 | 0.8911 | 0.7788 | 168.42 (`0.0844`) |
| `HistGradientBoosting` | `lr=0.05, max_iter=250, cw=None` | 0.8957 | 0.8959 | 0.9459 | 0.9090 | 0.9064 | 0.8053 | 67.84 (`0.0340`) |
| **`SoftVotingTop3`** | **`ExtraTrees + HistGradientBoosting + SVM`** | **0.9052** | **0.9059** | **0.9474** | **0.9112** | **0.9093** | **0.8024** | **697.23 (`0.3493`)** |

Chi tiết từng lớp của `SoftVotingTop3` trên Test (`n = 1.996`):
- `UNRIPE` (`n = 1.316`): Precision = `0.9804`, Recall = `0.9871`, F1 = `0.9837`.
- `SEMI_RIPE` (`n = 339`): Precision = `0.8947`, Recall = `0.8024`, F1 = `0.8460`.
- `RIPE` (`n = 341`): Precision = `0.8719`, Recall = `0.9384`, F1 = `0.9040`.

### 2.2. Xác minh chi tiết cài đặt `SoftVotingTop3` (`scripts/train_ripeness.py` & `models/ripeness_best_model.joblib`)
- **Ba mô hình thành phần thực tế:** Kiểm tra trực tiếp `models/ripeness_best_model.joblib` xác nhận `VotingClassifier(voting="soft", weights=None)` gồm đúng 3 `Pipeline`:
  1. `ExtraTrees`: `SimpleImputer(median)` -> `ExtraTreesClassifier(n_estimators=300, class_weight="balanced")`.
  2. `HistGradientBoosting`: `SimpleImputer(median)` -> `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250)`.
  3. `SVM`: `SimpleImputer(median)` -> `StandardScaler()` -> `CalibratedClassifierCV(SVC(C=5.0, kernel="rbf", class_weight="balanced"), cv=3, ensemble=False)`.
- **Trọng số & công thức kết hợp xác suất:** `weights=None` (trọng số bằng nhau $w_m = \frac{1}{3}$ cho 3 mô hình):
  $$\hat{y} = \arg\max_{c \in \{\text{UNRIPE}, \text{SEMI\_RIPE}, \text{RIPE}\}} \frac{1}{3} \sum_{m=1}^{3} P_m(c \mid \mathbf{x})$$
- **Hiệu chỉnh xác suất SVM:** `SVC` gốc không xuất xác suất trực tiếp; hệ thống bọc bằng `CalibratedClassifierCV(..., cv=3, ensemble=False)` sử dụng Platt scaling (hồi quy logistic trên decision function). *Lưu ý:* `cv=3` mặc định dùng `StratifiedKFold` nội bộ trên `X_train`, chưa nhóm theo `original_image_id`.
- **Tiêu chí chọn cấu hình tốt nhất trong mỗi họ (`scripts/train_ripeness.py`, dòng 271):**
  $$\text{Score} = \text{Macro-F1}_{\text{val}} + 0.05 \times \text{BalancedAccuracy}_{\text{val}}$$
  Hệ số `0.05` đóng vai trò **tie-breaker** (phá vỡ thế hòa) ưu tiên cân bằng recall giữa 3 lớp khi `Macro-F1` trên Validation xấp xỉ nhau, mà không lấn át tiêu chí chính là `Macro-F1`.
- **Lý do chọn `Macro-F1`:** Tập dữ liệu mất cân bằng mạnh (`UNRIPE` chiếm ~66–67% ở Train/Test, `SEMI_RIPE` và `RIPE` chỉ ~17% mỗi lớp). Accuracy dễ bị chi phối bởi lớp đa số `UNRIPE`, trong khi `Macro-F1` tính trung bình cộng không trọng số F1 của cả 3 lớp, phản ánh công bằng chất lượng nhận diện lớp chuyển tiếp `SEMI_RIPE`.
- **Lý do loại `KNN` khỏi Top 3 (`k != "KNN"`, dòng 294):** `KNN` có `Val Macro-F1` thấp nhất (`0.8810`), đặc biệt Recall lớp `SEMI_RIPE` chỉ đạt `0.7639` trên Val (`0.7522` trên Test), dễ gây nhiễu ranh giới xác suất khi kết hợp soft voting; ngoài ra không gian 69 chiều làm `KNN` nhạy cảm với mật độ mẫu cục bộ.

---

## 3. Phân loại chất lượng bề mặt: `EfficientNet-B0` (`backend/vision/deep_quality.py`)

### 3.1. Kiến trúc và siêu tham số huấn luyện (`scripts/finetune_efficientnet.py`)
- **Pretrained & Transfer Learning:** `EfficientNet_B0_Weights.IMAGENET1K_V1`, thay lớp phân loại cuối từ `1000` lớp thành `nn.Linear(1280, 2)` (`['fresh', 'rotten']`), tổng cộng **`4.010.110`** tham số.
- **Hàm mất mát & tối ưu hóa:** `CrossEntropyLoss(label_smoothing=0.05)`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=15)`, `BATCH_SIZE=32`, `EPOCHS=15`, mixed precision AMP.
- **Data augmentation (chỉ trên Train):** `Resize((224, 224))`, `RandomHorizontalFlip()`, `RandomVerticalFlip()`, `RandomRotation(20)`, `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)`, `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
- **Tiêu chí lưu checkpoint:** Lưu `best_weights` tại epoch có `Val Macro-F1` cao nhất (`0.9969`).

### 3.2. Kết quả hiện có và lý do lựa chọn
- **Kết quả trên tập Validation (`data/deep_quality_cls/val`, `n = 327` từ 2 video `fresh_08` & `rotten_07`):**
  - `Accuracy = 0.9969`, `Macro-F1 = 0.9969`, `ROC-AUC = 1.0000`, `AP = 1.0000`.
  - `TN = 143`, `FP = 1`, `FN = 0`, `TP = 183`.
  - `fresh` (`n=144`): Precision `1.0000`, Recall `0.9931`, F1 `0.9965`.
  - `rotten` (`n=183`): Precision `0.9946`, Recall `1.0000`, F1 `0.9973`.
- **Độ trễ suy luận trung vị:** **`19.30 ms/ảnh`** (`max_size=320`).
- **Cơ sở lựa chọn:** `EfficientNet-B0` sử dụng compound scaling giúp đạt biểu diễn đặc trưng không gian–màu sắc tốt với chỉ ~4.0M tham số (nhẹ hơn nhiều so với `ResNet50` ~25.6M tham số), phù hợp triển khai song song cùng `YOLO11n-seg` (~45.4 ms tổng cho cả 2 bước).
- **Giới hạn minh chứng & kết quả đối chứng (`reports/QUALITY_MODEL_COMPARISON.md`):** Khi đối chứng cùng điều kiện trên tập `data/deep_quality_cls/` (`Train=1.281`, `Val=327` từ 2 video), cả `EfficientNet-B0` (`15.83 ms`, `15.58 MB`), `ResNet18` (`5.45 ms`, `42.71 MB`) và `MobileNetV3-Small` (`10.94 ms`, `5.93 MB`) đều đạt `Val Accuracy = 1.0000` và `Macro-F1 = 1.0000` (bão hòa trên tập Val 2 video). Vì chưa có tập Test độc lập để phân định độ chính xác ngoài phân phối và `EfficientNet-B0` đạt cân bằng tốt về kích thước (`15.58 MB`) lẫn tốc độ (`~16–22 ms`), hệ thống giữ nguyên `models/quality_deep_best.pt`.
