# TomatoVision Dataset

> **Phạm vi:** Các dataset ảnh tĩnh và Quality Grading bên dưới là nguồn nghiên cứu lịch sử. Mô hình chất lượng EfficientNet-B0 triển khai dùng dữ liệu crop từ video tự thu thập; 13 video Train (1.281 crops), 2 video Val (327 crops), không có tập Test độc lập. Laboro dùng cho phân đoạn và độ chín. Các dataset và checkpoint không có trong Git.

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