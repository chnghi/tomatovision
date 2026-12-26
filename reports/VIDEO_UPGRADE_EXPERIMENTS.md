# Thực nghiệm đối chứng tham số cho bản nâng cấp Video (25/12/2026)

## 1. Ngưỡng tin cậy YOLO (`conf = 0,20` vs `0,45`, kèm lọc `solidity >= 0,65`)
Đánh giá trên tập mẫu phân tầng Laboro Test (`N = 300`, 100 mẫu/lớp, seed 42):

| Cấu hình | IoU trung bình | Dice trung bình | Tỷ lệ mask rỗng (%) | Thời gian (ms/crop) |
|---|---:|---:|---:|---:|
| `conf_0.20` | 0.7559 | 0.8180 | 7.33% | 26.03 |
| `conf_0.45` | 0.7351 | 0.7929 | 11.33% | 18.94 |

Trên 12 khung hình video vườn thực tế (`YTSave...480p.mp4`): `conf = 0,20` sinh **107** vùng phát hiện (trong đó **12** vùng có `conf < 0,45`, chủ yếu là cành/lá nhiễu), còn `conf = 0,45` giữ lại **95** vùng quả rõ nét.

## 2. Kích thước crop độ chín (`160 px` vs `320 px`)
Đánh giá trên cùng 300 mẫu Laboro Test (tỷ lệ đồng thuận giữa 160px và 320px: **98.33%**):

| Kích thước crop | Accuracy | Macro-F1 | Thời gian (ms/crop) |
|---|---:|---:|---:|
| `crop_160` | 0.8800 | 0.8787 | 66.70 |
| `crop_320` | 0.8767 | 0.8756 | 90.24 |

## 3. Số lượng frame và tần suất lấy mẫu (`24` vs `48` vs `60` khung)
Đo trên video thực tế `YTSave.to_YouTube_Media_3_sd78TAkcY_Trồng-Và-Thu-Hoạch-Cà-Chua-Cho-Sai-Quả-Không-Ngờ_001_480p.mp4` (48,48s, `sample_fps = 2,0`):

| Giới hạn `max_frames` | Số khung phân tích | Bước thời gian TB (s) | Số track phát hiện | Thời gian xử lý (ms) |
|---|---:|---:|---:|---:|
| `max_24` | 24 | 2.02 | 27 | 7820.7 |
| `max_48` | 48 | 1.01 | 31 | 15136.8 |
| `max_60` | 60 | 0.81 | 37 | 18334.0 |

## 4. Đối chứng Tracking: Greedy IoU vs Hungarian (IoU + khoảng cách tâm + Lab `a*`)
Đo trên 48 khung hình video thực tế (`IoU = 0,25`, `Lab a* <= 22,0`, `dist_norm <= 1,15`):

| Bộ theo dõi | Tổng số track sinh ra | Độ dài TB (khung/track) | Track mảnh 1 khung (nguy cơ đếm trùng) |
|---|---:|---:|---:|
| Greedy IoU cũ | 126 | 3.01 | 57 |
| Hungarian (IoU + tâm + Lab `a*`) | 34 | 11.15 | 5 |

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

## 6. Đánh giá trên 2 video kiểm thử độc lập (26/12/2026)

Nguồn lưu cục bộ tại `data/external/videos/`, kho video gốc trên Google Drive tại https://drive.google.com/drive/folders/1ebXAJkIDJRtFYSlpstUywY1ggSeW9UKU?usp=sharing và bảng kê tại `data/external/video_eval_manifest.csv` (cả 2 video đều độc lập hoàn toàn với dữ liệu Train/Val trước đó):

| Video độc lập | Thời lượng / Độ phân giải | SHA-256 (16 ký tự đầu) | Kết quả mặc định (`max_frames=20`) | Độ chín | Chất lượng & Bằng chứng | Tracking (30 khung: Greedy -> Hungarian) |
|---|---|---|---|---|---|---|
| `video_tong_hop.mp4` | 48,48s · `480×854` | `fcfaa32a538d8da9` | 26 quả · **5,99 s** | 25 Chưa chín · 1 Đang chín | 26 Tươi · 0 Hư (0 UNCERTAIN) | 101 -> 35 track; mảnh 1 khung giảm 83% (`36 -> 6`); TB `7,54` khung/track |
| `Video_ca_chua_hu.mp4` | 14,92s · `768×432` | `0fad1c53f015ae60` | 6 quả · **6,81 s** | 1 Chín · 2 Đang chín · 3 Chưa chín | 4 Tươi · **2 Hư** (**4 ảnh Grad-CAM**) | 9 track; chỉ 1 mảnh 1 khung; TB **`19,11`** khung/track |

Ghi chú: file `rotten_demo.mp4` tạo từ ảnh trong `data/raw/tomato_maturity_quality/` được tách riêng là mẫu minh họa giao diện, không đưa vào kết quả kiểm định độc lập.
