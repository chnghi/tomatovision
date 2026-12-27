# Thực nghiệm đối chứng tham số cho bản nâng cấp Video (cập nhật 27/12/2026)

## 1. Ngưỡng tin cậy YOLO (`conf = 0,20` vs `0,35` vs `0,45`, kèm lọc `solidity >= 0,65`)
Đánh giá trên tập mẫu phân tầng Laboro Test (`N = 300`, 100 mẫu/lớp, seed 42, không áp trần `60%` diện tích trên crop đơn cận cảnh để đối chiếu công bằng với `phan_doan_deep`) và 12 khung hình video vườn thực tế `video_tong_hop.mp4` (`max_area_ratio = 0,60` như pipeline video):

| Cấu hình | IoU trung bình | Dice trung bình | Tỷ lệ mask rỗng (số mẫu) | Thời gian (ms/crop) | Phát hiện / 12 khung video |
|---|---:|---:|---:|---:|---:|
| `conf_0.20` | 0.7559 | 0.8180 | 7.33% (22) | 30.97 | 124 |
| **`conf_0.35` (đang triển khai)** | **0.7441** | **0.8036** | **9.67% (29)** | **21.60** | **104** |
| `conf_0.45` | 0.7351 | 0.7929 | 11.33% (34) | 21.17 | 98 |

## 2. Kích thước crop độ chín (`160 px` vs `320 px`)
Đánh giá trên cùng 300 mẫu Laboro Test (tỷ lệ đồng thuận giữa 160px và 320px: **98.33%**):

| Kích thước crop | Accuracy | Macro-F1 | Thời gian (ms/crop) |
|---|---:|---:|---:|
| `crop_160` | 0.8800 | 0.8787 | 66.70 |
| `crop_320` | 0.8767 | 0.8756 | 90.24 |

## 3. Số lượng frame lấy mẫu (`20` vs `24` vs `48` vs `60` khung)
Đo trên video thực tế `video_tong_hop.mp4` (48,48s, `sample_fps = 2,0`, GTX 1650):

| Giới hạn `max_frames` | Số khung phân tích | Bước thời gian TB (s) | Số track phát hiện | Thời gian xử lý (ms) |
|---|---:|---:|---:|---:|
| **`max_20` (mặc định)** | **20** | **2.42** | **26** | **6267.5** |
| `max_24` | 24 | 2.02 | 30 | 7239.4 |
| `max_48` | 48 | 1.01 | 32 | 14740.1 |
| `max_60` | 60 | 0.81 | 38 | 18755.1 |

## 4. Đối chứng Tracking: Greedy IoU vs Hungarian (IoU + khoảng cách tâm + Lab `a*`)
Đo trên 48 khung hình video thực tế (`IoU = 0,25`, `Lab a* <= 22,0`, `dist_norm <= 1,15`):

| Bộ theo dõi | Tổng số track sinh ra | Độ dài TB (khung/track) | Track mảnh 1 khung (nguy cơ đếm trùng) |
|---|---:|---:|---:|
| Greedy IoU cũ | 126 | 3.01 | 57 |
| Hungarian (IoU + tâm + Lab `a*`) | 34 | 11.15 | 5 |

Cả backend (`backend/vision/video_eval.py`) và frontend overlay (`frontend/src/VideoEvalPanel.tsx`) hiện dùng chung thuật toán Hungarian và bộ ngưỡng `IoU >= 0,25`, `dist_norm <= 1,15`, `scale_ratio <= 2,8`, `Lab a* <= 22,0`.

## 5. Đối chứng quy tắc chốt chất lượng (Cũ vs Mới)
Kết quả trên 8 kịch bản biên & quả xoay 1 mặt (Cũ đúng **4/8**, Mới đúng **8/8**):

| Kịch bản | Kỳ vọng | Quy tắc cũ | Quy tắc mới |
|---|---|---|---|
| Single frame 84% Rotten | `Rotten` | Fresh (0.16) | Rotten (0.84) |
| Single frame 50% borderline | `UNCERTAIN` | Fresh (0.50) | UNCERTAIN (0.50) |
| Single frame 12% Fresh | `Fresh` | Fresh (0.88) | Fresh (0.88) |
| Rotating: 1/6 frame 78% borderline | `UNCERTAIN` | Fresh (0.79) | UNCERTAIN (0.78) |
| Rotating: 1/6 frame 91% clear rot | `Rotten` | Rotten (0.91) | Rotten (0.91) |
| Rotating: 2/6 frames 70%, 74% rot | `Rotten` | Rotten (0.72) | Rotten (0.72) |
| All clean Fresh (6 frames) | `Fresh` | Fresh (0.91) | Fresh (0.91) |
| Moderate rot mean>=0.50 | `Rotten` | Fresh (0.47) | Rotten (0.53) |

## 6. Đánh giá độ nhạy của các ngưỡng (`solidity`, `IoU`, `max_center_dist`, `Lab a*`)
Nguồn số liệu: `outputs/threshold_sensitivity.json` (`scripts/run_threshold_sensitivity.py`).

### 6.1. Ngưỡng `solidity` (tại `conf = 0,35`, Laboro Test `N = 300` + 12 khung `video_tong_hop.mp4`)

| Ngưỡng `solidity` | IoU mean | Dice mean | Bỏ sót / mask rỗng | Phát hiện / 12 khung video |
|---|---:|---:|---:|---:|
| `0.00` (tắt lọc) | 0.7441 | 0.8036 | 9.67% (29) | 104 |
| `0.55` | 0.7441 | 0.8036 | 9.67% (29) | 104 |
| **`0.65` (đang dùng)** | **0.7441** | **0.8036** | **9.67% (29)** | **104** |
| `0.75` | 0.7387 | 0.7977 | 10.33% (31) | 104 |
| `0.85` | 0.7037 | 0.7590 | 13.00% (39) | 104 |

Nhận xét: ở mức `0,65`, bộ lọc chưa làm tăng bỏ sót so với tắt lọc trên tập kiểm thử hiện tại, đồng thời vẫn chặn các vùng lá/cành lõm bất thường. Khi tăng lên `0,75–0,85`, tỷ lệ bỏ sót tăng rõ (+2 đến +10 mẫu).

### 6.2. Ngưỡng theo dõi Hungarian (30 khung `video_tong_hop.mp4`, `conf = 0,35`)

| Tham số quét | Giá trị | Tổng số track | Độ dài TB (khung/track) | Mảnh 1 khung (nguy cơ đếm trùng) | Nhảy màu `|Δa*| > 22` (ghép nhầm màu) |
|---|---|---:|---:|---:|---:|
| `iou_threshold` | `0.15` | 33 | 8.00 | 5 | 0 |
| `iou_threshold` | **`0.25`** | **35** | **7.54** | **6** | **0** |
| `iou_threshold` | `0.35` / `0.50` | 35 | 7.54 | 6 | 0 |
| `max_center_dist` | `0.50` | 74 | 3.57 | 21 | 0 |
| `max_center_dist` | `0.85` | 47 | 5.62 | 12 | 0 |
| `max_center_dist` | **`1.15`** | **35** | **7.54** | **6** | **0** |
| `max_center_dist` | `1.50` | 28 | 9.43 | 3 | 0 |
| `max_lab_a_diff` | `10.0` | 37 | 7.14 | 8 | 0 |
| `max_lab_a_diff` | **`22.0`** | **35** | **7.54** | **6** | **0** |
| `max_lab_a_diff` | `35.0` / `off` | 35 | 7.54 | 6 | 0 |

Nhận xét:
- **`max_center_dist` nhạy nhất**: hạ xuống `0,50` làm mảnh 1 khung tăng gấp 3,5 lần (`6 -> 21`, tăng đếm trùng). Tăng lên `1,50` giảm mảnh còn `3` nhưng dễ ghép nhầm hai quả xanh gần nhau khi camera lia nhanh.
- **`iou_threshold`**: ít biến động từ `0,25` đến `0,50` do đã có nhánh bù khoảng cách tâm `<= 1,15`. Hạ xuống `0,15` gom thêm 2 track (rủi ro ghép nhầm tăng).
- **`max_lab_a_diff`**: hạ còn `10,0` làm tách track do biến thiên sáng/bóng (`6 -> 8` mảnh). Trên `video_tong_hop.mp4` đa số quả xanh nên mức `22,0` và `off` cùng cho 0 nhảy màu; mức `22,0` chủ yếu bảo vệ khi chuyển cảnh hoặc xen lẫn quả đỏ/xanh (đã có unit test kiểm chứng).

## 7. Đánh giá trên 2 video kiểm thử độc lập (26/12/2026)

Nguồn lưu cục bộ tại `data/external/videos/`, kho video gốc trên Google Drive tại https://drive.google.com/drive/folders/1ebXAJkIDJRtFYSlpstUywY1ggSeW9UKU?usp=sharing và bảng kê tại `data/external/video_eval_manifest.csv`:

| Video độc lập | Thời lượng / Độ phân giải | SHA-256 (16 ký tự đầu) | Ground Truth đếm tay | Kết quả hệ thống (`max_frames=20`) | Độ chín | Chất lượng & Bằng chứng |
|---|---|---|---|---|---|---|
| `video_tong_hop.mp4` | 48,48s · `480×854` | `fcfaa32a538d8da9` | **21 trái** (CVAT `#2859714`, bán tự động có người duyệt) | 21 quả · **3,35 s** (`P=94,80%`, `R=91,11%`, `MOTA=0,4167`, `MAE=1`) | 20 Chưa chín · 1 Đang chín | 21 Tươi · 0 Hư (0 mảnh 1 khung) |
| `Video_ca_chua_hu.mp4` | 14,92s · `768×432` | `0fad1c53f015ae60` | **6 trái** (CVAT `#2859713`, bán tự động có người duyệt) | 6 quả · **2,51 s** (`P=99,08%`, `R=99,08%`, **`MOTA=0,9817`**, **`IDF1=0,9908`**, `MAE=0`) | 1 Chín · 2 Đang chín · 3 Chưa chín | 5 Tươi · **1 Hư** (**2 ảnh Grad-CAM++ 20×20 + viền `CIELAB ΔE`**) |
| `NeSTCount tomato_01/02` (stress-test) | 26,67s · `1200×1920` | Zenodo `21636487` | **466 / 534 trái** (góc rộng `~18×20 px`) | Tracker 30 FPS: `MOTA=0,5648 / 0,5575`, `IDF1=0,3906 / 0,3873` | *Không có nhãn* | *Stress-test giới hạn góc quay xa* |

Lưu ý:
- Hai video độc lập đã được gán nhãn tracking bán tự động có người duyệt trên CVAT (`#2859714` và `#2859713`, lưu tại `data/external/mot_gt/`) để đo `Precision`, `Recall`, `MOTA`, `IDF1` và `MAE`.
- Bản đồ nhiệt `tao_gradcam_rotten` kết hợp Multi-Scale Grad-CAM++ (`20×20` + `10×10`) nhân trọng số theo `p_rotten` (`[0,15, 1,0]`) và vẽ viền vàng bất thường cục bộ `CIELAB ΔE` khi `p_rotten >= 0,50`; đây vẫn là bằng chứng giải thích mô hình, không phải biên phân vùng hư tuyệt đối.
- Bộ lọc diện tích `max_area_ratio = 0,90` trong `phan_doan_nhieu_qua` cho phép nhận diện cả quả quay cận cảnh; chỉ lọc bỏ các mask chiếm quá `90%` toàn khung hình (nhiễu nền/tràn khung).
- `IoUTracker` giữ Track ID qua Hungarian (`max_missed = 3` khung lấy mẫu) và bổ sung **Re-ID lost gallery** (embedding `1280-dim` chuẩn hóa L2 từ `EfficientNet-B0`, ngưỡng cosine `>= 0,82`, `|Δa*| <= 18,0`) để phục hồi ID khi quả khuất rồi xuất hiện lại; trên cảnh góc xa nhiều quả giống nhau (`NeSTCount`, `~18×20 px`), độ phân biệt ngoại quan vẫn bị giới hạn.
