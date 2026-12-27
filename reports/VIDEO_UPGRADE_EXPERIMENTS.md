# Thực nghiệm đối chứng tham số cho bản nâng cấp Video (cập nhật 27/12/2026)

## 1. Ngưỡng tin cậy YOLO (`conf = 0,20` vs `0,35` vs `0,45`, kèm lọc `solidity >= 0,65`)
Đánh giá trên tập mẫu phân tầng Laboro Test (`N = 300`, 100 mẫu/lớp, seed 42, không áp trần `60%` diện tích trên crop đơn cận cảnh để đối chiếu công bằng với `phan_doan_deep`) và 12 khung hình video vườn thực tế `video_tong_hop.mp4` (`max_area_ratio = 0,60` tại thời điểm chạy thí nghiệm ablation cũ; ở bản triển khai v3 chính thức trong `backend/vision/deep_seg.py`, ngưỡng này đã nâng lên `0,90` để hỗ trợ quay cận cảnh):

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
Đo trên video thực tế `video_tong_hop.mp4` (48,48s, `sample_fps = 2,0`, GTX 1650; thực nghiệm khảo sát trước tối ưu batch v3 — sau khi tối ưu batch v3 ở mục 7, thời gian chạy `max_frames = 20` giảm xuống `3,35 s`):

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

## 7. Đánh giá trên 2 video ngoài tập huấn luyện và stress-test NeSTCount

Nguồn lưu cục bộ tại `data/external/videos/`, kho video gốc trên Google Drive tại https://drive.google.com/drive/folders/1ebXAJkIDJRtFYSlpstUywY1ggSeW9UKU?usp=sharing và bảng kê tại `data/external/video_eval_manifest.csv`:

| Video | Thời lượng / Độ phân giải | SHA-256 (16 ký tự đầu) | Ground Truth | Kết quả hệ thống (`max_frames=20`) | Độ chín | Chất lượng & Bằng chứng |
|---|---|---|---|---|---|---|
| `video_tong_hop.mp4` | 48,48s · `480×854` | `fcfaa32a538d8da9` | **21 trái** (CVAT `#2859714`, 12.912 boxes) | **21 track đầu ra** sau lọc (**11 ID CVAT ghép 1-1**, 10 track trùng, 10 quả GT chưa có track riêng) · **3,35 s** (`P=94,80%`, `R=91,11%`, `MOTA=0,4167`, `80 IDSW`) | 20 Chưa chín · 1 Đang chín (**11/11** đúng trên nhóm 1-1) | 21 Tươi · 0 Hư (**11/11** đúng trên nhóm 1-1) |
| `Video_ca_chua_hu.mp4` | 14,92s · `768×432` | `0fad1c53f015ae60` | **6 trái** (CVAT `#2859713`, 2.034 boxes) | **6 track đầu ra** khớp 1-1 đủ **6/6 ID CVAT** (0 trùng, 0 sót) · **2,51 s** (`P=99,08%`, `R=99,08%`, **`MOTA=0,9817`**, **`IDF1=0,9908`**, `0 IDSW`) | 1 Chín · 2 Đang chín · 3 Chưa chín (**6/6** đúng trên nhóm 1-1) | 5 Tươi · **1 Hư** (**6/6** đúng trên nhóm 1-1; **2 ảnh Grad-CAM++ 20×20 + viền `CIELAB ΔE`**) |
| **Tổng hợp 2 video** | — | — | **27 quả thực tế** | **27 track đầu ra** (**17 quả ghép 1-1**, **10 track trùng**, **10 quả GT chưa có track ghép riêng**) | **17/17 (100%)** trên nhóm 1-1; **17/27 (62,96%)** ghép đúng 1-1 & phân loại đúng trên toàn bộ 27 quả | **17/17 (100%)** trên nhóm 1-1; **17/27 (62,96%)** ghép đúng 1-1 & phân loại đúng trên toàn bộ 27 quả (chỉ có 1 quả hư) |
| `NeSTCount tomato_01/02` (oracle stress-test) | 26,67s · `1200×1920` | Zenodo `21636487` | **466 / 534 trái** (góc rộng `~18×20 px`) | Oracle tracker 30 FPS (`scripts/eval_nestcount_oracle_tracker.py`, `TP=gt_boxes, FP=FN=0`): `2.869 / 2.782` tracks, `MOTA=0,5648 / 0,5564`, `IDF1=0,3906 / 0,3856` | *Không có nhãn* | *Stress-test giới hạn góc quay xa, không phải minh chứng đếm quả chính xác* |

Lưu ý:
- **Phân biệt track đầu ra với quả riêng biệt**: Tổng số `27 track đầu ra` bằng `27 quả thực tế` do tình trạng đếm trùng (`10` track tách trùng) và bỏ sót (`10` quả GT chưa có track ghép riêng) bù trừ nhau trên `video_tong_hop.mp4`. Không sử dụng `MAE = 0` để khẳng định hệ thống đếm chính xác từng quả.
- **Quy tắc chọn track đại diện (`data/external/video_per_fruit_gt.csv`)**: Trong mỗi nhóm có cùng `cvat_gt_id`, hệ thống đánh dấu `primary_1to1` cho track có số khung quan sát (`frames_seen`) lớn nhất; nếu hai track có cùng `frames_seen`, chọn track có `fruit_id` nhỏ hơn (xuất hiện trước). Quy tắc chọn track đại diện hoàn toàn độc lập với việc kết quả phân loại độ chín hay chất lượng của track đó đúng hay sai.
- **Tái lập thực nghiệm Oracle NeSTCount**: Chạy `python scripts/eval_nestcount_oracle_tracker.py` trên 2 tệp `data/external/mot_gt/nestcount_tomato_01_gt.txt` (`793` khung có GT tại 30 FPS) và `nestcount_tomato_02_gt.txt` (`800` khung tại 30 FPS) để tái tạo trực tiếp `reports/evidence/nestcount_tracker_eval.json`.
- Bản đồ nhiệt `tao_gradcam_rotten` kết hợp Multi-Scale Grad-CAM++ (`20×20` + `10×10`) nhân trọng số theo `p_rotten` (`[0,15, 1,0]`) và vẽ viền vàng bất thường cục bộ `CIELAB ΔE` khi `p_rotten >= 0,50`; đây chỉ là công cụ giải thích vùng ảnh hưởng đến quyết định phân loại, không phải mặt nạ phân vùng khuyết tật có Ground Truth.
- Bộ lọc diện tích `max_area_ratio = 0,90` trong `phan_doan_nhieu_qua` cho phép nhận diện cả quả quay cận cảnh; chỉ lọc bỏ các mask chiếm quá `90%` toàn khung hình (nhiễu nền/tràn khung).
- `IoUTracker` giữ Track ID qua Hungarian (`max_missed = 3` khung lấy mẫu) và bổ sung **Re-ID lost gallery** (embedding `1280-dim` chuẩn hóa L2 từ `EfficientNet-B0`, ngưỡng cosine `>= 0,82`, `|Δa*| <= 18,0`) để phục hồi ID khi quả khuất rồi xuất hiện lại; trên cảnh góc xa nhiều quả giống nhau (`NeSTCount`, `~18×20 px`), độ phân biệt ngoại quan vẫn bị giới hạn.
