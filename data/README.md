# TomatoVision Dataset

> **Phạm vi:** Các bộ dữ liệu ảnh tĩnh bên dưới (`Tomato Fruits`, `Quality Grading`, `Maturity Detection`) là nguồn nghiên cứu nền tảng lịch sử. Ở bản triển khai chính thức **v3**, hệ thống sử dụng **Laboro Tomato** (kết hợp polygon quả bệnh Roboflow) cho phân đoạn `YOLO11n-seg v2` và phân loại độ chín `SoftVote_HGB_SVM` (`76` đặc trưng), đồng thời dùng **4 nguồn ngoại lai che nền đen `YOLO-seg v2` ở độ phân giải `320×320`** cho mô hình chất lượng `EfficientNet-B0 v3` (`Train = 3.110`, `Val = 1.359`, `Test độc lập = 1.280` xuất / `1.277` hợp lệ; bảng kê ứng viên tái lập `evidence/quality_v3_manifest_reconstructed.csv` lưu trên Google Drive). Các dataset gốc và checkpoint không lưu trong Git; xem chi tiết tại [README.md](../README.md) và [reports/FINAL_SCIENTIFIC_VALIDITY.md](../reports/FINAL_SCIENTIFIC_VALIDITY.md).

## Data Sources

1. [Laboro Tomato](https://github.com/laboroai/LaboroTomato)
2. [Tomato Fruits Dataset](https://data.mendeley.com/datasets/x4s2jz55dx/1)
3. [Tomato Maturity Detection and Quality Grading](https://data.mendeley.com/datasets/s42kpg8h37/1)

## Dataset Structure

- `raw/`: Original datasets.
- `processed/`: Extracted tomato images and segmentation masks.
- `splits/`: Dataset manifests, review results and split information.

## Prepared Data

| Dataset | Samples | Purpose |
|---|---:|---|
| Laboro Tomato | 9,777 objects | Segmentation and ripeness classification |
| Tomato Fruits | 1,556 images | Image processing and geometry analysis |
| Quality Grading | 1,090 images | Quality classification |
| Maturity Detection | 931 images | Additional testing when labels are compatible |

## Laboro Tomato Split

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Ripe | 1078 | 252 | 341 |
| Semi-ripe | 1101 | 216 | 339 |
| Unripe | 4378 | 756 | 1316 |
| Total | 6557 | 1224 | 1996 |

## Quality Grading Split

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Fresh | 588 | 128 | 134 |
| Rotten | 168 | 38 | 34 |
| Total | 756 | 166 | 168 |

## Reproduce Dataset Preparation

Download and extract the original datasets into their corresponding directories under `data/raw/`.

Run the following commands from the project root:

```bash
python scripts/prepare_dataset.py
python scripts/prepare_laboro.py
python scripts/verify_laboro.py
```

The repository provides the following metadata files:

- `splits/quality_review.csv`
- `splits/quality_groups.csv`
- `splits/quality_split.csv`
- `splits/laboro_images.csv`
- `splits/laboro_objects.csv`

Use the committed split files to reproduce the experiments. Do not randomly split the datasets again.

## Data Integrity

- Original images remain unchanged.
- Exact duplicates and conflicting labels are excluded from the selected data.
- Augmented images are excluded from baseline experiments.
- Laboro objects are grouped by their original images.
- Quality Grading images are grouped using filename dates and perceptual hashes.
- Test sets must not be used for model tuning.

## Limitations

- Individual fruit identities are not fully verified.
- Quality Grading contains 71 unresolved potential cross-split near-duplicate pairs.
- Physical size measurements require calibration.
- Pixel-level defect annotations are unavailable in the selected data.
- Tomato Fruits is not used as the primary SVM training or evaluation dataset.

Raw datasets and processed images are not included in this repository. Refer to the original dataset licenses before redistribution.