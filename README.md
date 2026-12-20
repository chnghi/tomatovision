# 🍅 TomatoVision
**Tomato Quality Assessment and Classification System**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-06B6D4?logo=tailwindcss&logoColor=white)
![Status](https://img.shields.io/badge/Status-Integrated-brightgreen)

## Overview

TomatoVision is a full-stack computer vision application designed to assess and classify the external quality of tomatoes using classical digital image processing techniques and supervised machine learning (SVM & ensemble models).

The system combines a React + TypeScript web interface with a FastAPI backend and a modular computer vision pipeline. It analyzes four key external criteria from uploaded or camera-captured tomato images:
1. **Ripeness Classification:** Unripe, Semi-ripe, Ripe (with `UNCERTAIN` fallback when confidence or image quality is insufficient).
2. **2D Size & Geometry Analysis:** Projected area, perimeter, equivalent diameter, major/minor axes via ellipse fitting, circularity, eccentricity, and solidity (in pixels, or `cm`/`cm²` when calibrated with `px_per_cm`).
3. **Surface Defect Localization:** Local HSV/Lab anomaly detection with glare filtering to highlight suspected defect regions and estimate projected defect ratio (%).
4. **Surface Quality Classification:** Fresh vs. Rotten classification using color, GLCM, LBP, and surface roughness features.

This project is developed as part of a university Digital Image Processing course.

## Implemented Features

### Image Processing & Segmentation
- [x] Image acquisition from datasets, local file upload, phone camera (`capture="environment"`), and live webcam (`getUserMedia`)
- [x] Image resizing with aspect-ratio preservation and resize-scale tracking
- [x] Image denoising (Gaussian, Median) and optional CLAHE contrast enhancement
- [x] Color space conversion (RGB, HSV, CIELAB)
- [x] Tomato segmentation (HSV/Lab thresholding, Otsu, Watershed, Hybrid OR + GrabCut)
- [x] Morphological operations (Opening, Closing, Hole Filling) and contour extraction

### Quality Assessment & Machine Learning
- [x] 3-class ripeness classification (`UNRIPE`, `SEMI_RIPE`, `RIPE`) with 69 color + shape features
- [x] 2D size & shape analysis (`area_px`, `perimeter_px`, `equivalent_diameter_px`, `major/minor_axis_px`, `circularity`, `eccentricity`, `solidity`) with optional `px_per_cm` calibration
- [x] Suspected surface defect region masking and overlay visualization
- [x] Fresh / Rotten surface quality classification using GLCM, LBP, color, and defect features

### Web Application & Engineering
- [x] Responsive React + TypeScript + Tailwind CSS user interface
- [x] Phone camera capture over local Wi-Fi (`host: true`) and live webcam preview
- [x] FastAPI REST API with Swagger UI (`/docs`)
- [x] Intermediate step visualizations (original, mask, segmented, geometry overlay, defect mask, defect overlay)
- [x] Automated backend unit & integration test suite (`pytest`) and frontend checks (`eslint`, `tsc`, `vite build`)
- [x] Continuous Integration with GitHub Actions

## System Architecture

```mermaid
flowchart TD
    U["User / Phone Camera / Image Upload"] --> FE["Frontend - React + TypeScript"]
    FE <-->|REST API| BE["Backend - FastAPI"]
    BE --> PL["Vision Pipeline (pipeline.py)"]
    PL --> P["Preprocessing & Segmentation"]
    P --> R["Ripeness Classification (ripeness.py)"]
    P --> G["2D Geometry Analysis (geometry.py)"]
    P --> D["Defect Detection (defects.py)"]
    D --> Q["Surface Quality SVM (quality.py)"]

    R --> OUT["JSON Results & Base64 Visuals"]
    G --> OUT
    D --> OUT
    Q --> OUT
    OUT --> FE

    DS["Manifest & Splits (data/splits)"] --> TR["Offline Training & Evaluation (scripts/)"]
    TR --> ML["Saved Models (models/*.joblib)"]
    ML --> R
    ML --> Q
```

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React, TypeScript, Vite, Tailwind CSS |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| **Vision & ML** | OpenCV, NumPy, Scikit-image, Scikit-learn, Joblib, Pandas, Matplotlib |
| **Testing & CI** | Pytest, HTTPX, ESLint, TypeScript (`tsc`), GitHub Actions |

## Datasets

The project uses three publicly available research datasets (raw images are not committed to Git):

| Dataset | Purpose |
|---|---|
| [Tomato Fruits Dataset](https://data.mendeley.com/datasets/x4s2jz55dx/1) | Preprocessing, segmentation, and 2D geometry experiments |
| [Laboro Tomato](https://github.com/laboroai/LaboroTomato) | Segmentation evaluation (Polygon masks) and 3-class ripeness training/evaluation |
| [Tomato Maturity Detection and Quality Grading](https://data.mendeley.com/datasets/s42kpg8h37/1) | Fresh/Rotten surface quality training/evaluation and supplementary checks |

See [data/README.md](data/README.md) and [reports/dataset_summary.md](reports/dataset_summary.md) for manifest details and split protocols.

## Project Structure

```text
tomatovision/
├── backend/
│   ├── app/
│   │   └── main.py                  # FastAPI endpoints (/, /api/v1/health, /api/v1/analyze)
│   ├── vision/
│   │   ├── preprocess.py            # Resizing, denoising, CLAHE, glare helpers
│   │   ├── segmentation.py          # HSV/Lab/Otsu/Watershed segmentation & morphology
│   │   ├── features.py              # 69-dim ripeness color+shape features & GrabCut mask
│   │   ├── geometry.py              # 2D size, ellipse fitting, shape metrics & overlay
│   │   ├── ripeness.py              # RipenessPredictor (3-class + UNCERTAIN)
│   │   ├── defects.py               # Suspected surface defect localization & ratio
│   │   ├── quality.py               # GLCM/LBP/roughness features & QualityPredictor
│   │   ├── metrics.py               # IoU, Dice, and segmentation metrics
│   │   └── pipeline.py              # End-to-end orchestration (phan_tich)
│   ├── tests/                       # Unit and integration tests (pytest)
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AnhDauVao.tsx        # Upload, phone camera capture, live webcam, px/cm input
│   │   │   ├── KetQuaDoChin.tsx     # Ripeness label, probabilities & color features
│   │   │   ├── KetQuaHinhHoc.tsx    # 2D geometry overlay & size/shape metrics
│   │   │   ├── KetQuaBeMat.tsx      # Surface quality & suspected defect summary
│   │   │   └── CacBuocXuLy.tsx      # Intermediate image processing steps gallery
│   │   ├── services/
│   │   │   └── api.ts               # Typed API client for FastAPI
│   │   └── App.tsx
│   ├── package.json
│   └── vite.config.ts               # LAN host enabled & /api proxy to :8000
│
├── data/
│   ├── splits/                      # Deterministic CSV manifests and splits
│   └── README.md
├── models/                          # Trained .joblib models (not committed)
├── reports/                         # Evaluation metrics, summaries, and plots
├── scripts/                         # Dataset prep, training, and evaluation scripts
├── tasks/                           # plan.md and todo.md
├── .github/workflows/ci.yml
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Root API status message |
| `GET` | `/api/v1/health` | Backend health check (`status`, `model_ready`, `quality_model_ready`) |
| `POST` | `/api/v1/analyze` | Multipart image upload (`file`, optional `single_crop`, optional `px_per_cm`) returning ripeness, 2D geometry, surface quality, warnings, and Base64 visuals |

Interactive API documentation is available at `/docs` (Swagger UI) when the backend server is running.

## Getting Started

### 1. Backend Setup & Run

```powershell
cd tomatovision
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --reload
```

Backend runs at `http://127.0.0.1:8000` (Swagger UI: `http://127.0.0.1:8000/docs`).

#### Rebuilding the models

`models/*.joblib` are not committed. Without them `GET /api/v1/health` reports `model_ready` / `quality_model_ready` as `false` and the matching analysis is skipped. With the datasets extracted under `data/raw/`, rebuild both models from the repository root (`PYTHONPATH` must be the repo root):

```powershell
$env:PYTHONPATH = "."
python scripts/extract_features.py   # writes outputs/ripeness_features.csv
python scripts/train_ripeness.py     # writes models/ripeness_best_model.joblib
python scripts/train_quality.py      # writes models/quality.joblib and reports/quality_*
```

`train_quality.py` segments with the LAB mask by default (the committed results). Set `TV_QUALITY_SEG=hybrid_grabcut` to train with the same mask the API pipeline uses.

### 2. Frontend Setup & Run

```powershell
cd tomatovision/frontend
npm ci
npm run dev
```

Frontend runs at `http://localhost:5173`. Because `server.host` is enabled in `vite.config.ts` and `/api` is proxied to `http://127.0.0.1:8000`, devices on the same Wi-Fi network can open `http://<your-computer-ip>:5173` and use **"Chụp bằng Camera"** directly from a phone.

### 3. Running Tests & Checks

```powershell
# Backend tests
cd tomatovision
python -m pytest backend/tests -q

# Frontend lint & production build
cd frontend
npm run lint
npm run build
```

## Research Scope and Limitations

- The system focuses on external quality assessment using 2D RGB images of a single tomato on a relatively simple background.
- Physical size estimation (`cm` / `cm²`) is only computed when the user supplies a valid `px_per_cm` calibration factor on the same focal plane (automatically adjusted for internal image resizing).
- Surface defect analysis highlights visually abnormal regions on the visible side of the fruit; projected defect ratios do not represent the entire 3D fruit surface.
- Internal quality characteristics and food safety are outside the scope of this project.

## Development Team

| Member | Primary Responsibilities |
|---|---|
| **Chau Huu Nghi** | Dataset preparation, preprocessing, segmentation, morphology, ripeness baseline |
| **Tran Huu Loc** | 2D geometry & calibration (`TV-04`), ripeness features/integration (`TV-05`), React input/camera/ripeness/geometry UI (`TV-06`) |
| **Le Ba Tam** | Surface defect localization (`TV-07`), texture & quality SVM (`TV-08`), surface UI, evaluation & integration testing (`TV-09`) |

## Acknowledgements

This project uses publicly available research datasets and open-source technologies. All dataset credits belong to their respective authors and research institutions.
