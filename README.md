# 🍅 TomatoVision
**Tomato Quality Assessment and Classification System**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-06B6D4?logo=tailwindcss&logoColor=white)
![Status](https://img.shields.io/badge/Status-In_Development-yellow)
![CI](https://github.com/chnghi/tomatovision/actions/workflows/ci.yml/badge.svg?branch=develop)

## Overview

TomatoVision is a full-stack computer vision application designed to assess and classify the external quality of tomatoes using traditional digital image processing techniques and Support Vector Machines (SVM).

The system combines a React-based web interface with a FastAPI backend and a modular image processing engine. It analyzes visual characteristics, including ripeness, size, shape, and surface defects, to support automated quality assessment.

This project is developed as part of a university Digital Image Processing course.

## Project Objectives

- Apply digital image processing techniques to agricultural quality assessment.
- Extract quantitative color, geometric, and texture features.
- Develop machine learning models for tomato classification.
- Evaluate and compare image processing and classification methods.
- Build an interactive web application with a modular and maintainable architecture.

## Planned Features

### Image Processing

- [ ] Image acquisition from datasets, uploads, and cameras
- [ ] Image denoising using Gaussian and Median filters
- [ ] Contrast enhancement using CLAHE
- [ ] Color space conversion (RGB, HSV, CIELAB)
- [ ] Tomato segmentation
- [ ] Morphological operations
- [ ] Contour and connected component analysis

### Quality Assessment

- [ ] Ripeness classification
- [ ] Size and dimensional analysis
- [ ] Shape and geometric analysis
- [ ] Color and texture feature extraction
- [ ] Surface defect analysis
- [ ] Overall quality classification using SVM

### Web Application

- [ ] Responsive React user interface
- [ ] Image upload and camera capture
- [ ] REST API integration
- [ ] Intermediate image processing visualization
- [ ] Interactive quality assessment results
- [ ] Model evaluation dashboard
- [ ] Multi-view inspection (optional)

### Software Engineering

- [ ] Modular frontend and backend architecture
- [ ] API documentation
- [ ] Automated testing
- [ ] Continuous integration with GitHub Actions
- [ ] Docker-based deployment (optional)

## System Architecture

```mermaid
flowchart TD
    U["User / Camera / Image Upload"] --> FE["Frontend - React + TypeScript"]
    FE <-->|REST API| BE["Backend - FastAPI"]
    BE --> P["Image Preprocessing"]
    P --> S["Image Segmentation"]
    S --> M["Morphological Processing"]
    M --> F["Feature Extraction"]

    F --> C["Color Features"]
    F --> G["Geometric Features"]
    F --> T["Texture Features"]

    C --> R["Ripeness Classification"]
    G --> SG["Size and Shape Analysis"]
    C --> D["Surface Defect Analysis"]
    T --> D

    R --> Q["Overall Quality Assessment"]
    SG --> Q
    D --> Q

    Q --> OUT["Structured Analysis Results"]
    OUT --> BE

    DS["Research Datasets"] --> TR["Model Training and Evaluation"]
    TR --> ML["Trained SVM Models"]
    ML --> R
    ML --> D
```

## Technology Stack

### Frontend

| Technology | Purpose |
|---|---|
| React | Component-based user interface |
| TypeScript | Type-safe frontend development |
| Vite | Development server and build tool |
| Tailwind CSS | Responsive styling |
| Recharts | Interactive data visualization |
| Vitest | Frontend unit testing |

### Backend

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | REST API framework |
| Uvicorn | ASGI application server |
| Pydantic | Data validation and API schemas |
| Swagger UI | Interactive API documentation |

### Computer Vision and Machine Learning

| Technology | Purpose |
|---|---|
| OpenCV | Digital image processing |
| NumPy | Numerical computation |
| Scikit-image | Image analysis and feature extraction |
| Scikit-learn | Machine learning and SVM |
| Joblib | Model serialization |
| Matplotlib | Experimental result visualization |

### Development and Testing

| Technology | Purpose |
|---|---|
| Git | Version control |
| GitHub | Source code management and collaboration |
| Pytest | Backend and algorithm testing |
| GitHub Actions | Continuous integration |
| Docker | Containerization (optional) |

## Image Processing Pipeline

| Stage | Planned Techniques |
|---|---|
| Image acquisition | Dataset, image upload, camera capture |
| Preprocessing | Gaussian filter, Median filter, CLAHE |
| Segmentation | HSV, CIELAB, Otsu thresholding |
| Morphological processing | Erosion, Dilation, Opening, Closing, Hole Filling |
| Geometric analysis | Area, Perimeter, Equivalent Diameter, Circularity, Eccentricity, Solidity |
| Color analysis | Color statistics, HSV, CIELAB, Histograms |
| Texture analysis | Gray-Level Co-occurrence Matrix (GLCM) |
| Classification | Support Vector Machine (SVM) |
| Evaluation | Accuracy, Precision, Recall, F1-score, Confusion Matrix |

## Datasets

The project plans to use three publicly available research datasets.

| Dataset | Purpose |
|---|---|
| [Tomato Fruits Dataset](https://data.mendeley.com/datasets/x4s2jz55dx/1) | Primary training and internal evaluation |
| [Laboro Tomato](https://github.com/laboroai/LaboroTomato) | Segmentation evaluation and additional ripeness data |
| [Tomato Maturity Detection and Quality Grading](https://data.mendeley.com/datasets/s42kpg8h37/1) | Independent evaluation using compatible class labels |

Each dataset is processed according to its original annotations, class definitions, and acquisition conditions.

Raw datasets are not included in this repository.

## Project Structure

The following structure represents the planned project architecture.

```text
tomatovision/
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── hooks/
│   │   ├── services/
│   │   ├── types/
│   │   └── utils/
│   ├── package.json
│   └── vite.config.ts
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── core/
│   ├── vision/
│   │   ├── preprocess.py
│   │   ├── segmentation.py
│   │   ├── geometry.py
│   │   ├── ripeness.py
│   │   ├── texture.py
│   │   ├── defects.py
│   │   ├── classifier.py
│   │   └── pipeline.py
│   ├── tests/
│   └── requirements.txt
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── annotations/
│   ├── splits/
│   └── README.md
│
├── models/
├── scripts/
├── reports/
├── docs/
├── tasks/
├── .github/
│   └── workflows/
├── .gitignore
└── README.md
```

## Planned API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Check backend status |
| POST | `/api/v1/analyze` | Analyze and classify a tomato image |
| GET | `/api/v1/models` | Retrieve model information |
| GET | `/api/v1/evaluation` | Retrieve experimental evaluation results |

Interactive API documentation will be available through Swagger UI at `/docs` once the backend is implemented.

## Model Evaluation

The experimental evaluation will focus on:

- Image preprocessing effectiveness
- Segmentation performance
- Feature extraction effectiveness
- Comparison of SVM kernel functions
- Ripeness classification performance
- Overall quality classification performance
- Generalization across independent datasets
- Image processing and inference time

Evaluation metrics will include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Intersection over Union (IoU), where ground-truth masks are available
- Dice Coefficient, where ground-truth masks are available

Experimental results will be published after model training and validation.

## Research Scope and Limitations

- The system focuses on external quality assessment using two-dimensional RGB images.
- Physical size estimation requires appropriate image calibration.
- Surface defect analysis is limited to visually observable regions.
- Estimated defect ratios represent projected image areas rather than the entire fruit surface.
- Quantitative defect localization evaluation requires ground-truth defect masks.
- Internal quality characteristics are outside the scope of this project.

## Roadmap

- [x] Problem definition
- [x] Initial technology selection
- [x] GitHub repository creation
- [ ] Dataset preparation
- [ ] Project architecture initialization
- [ ] Image preprocessing
- [ ] Image segmentation
- [ ] Feature extraction
- [ ] Machine learning model development
- [ ] FastAPI backend development
- [ ] React frontend development
- [ ] Frontend and backend integration
- [ ] Experimental evaluation
- [ ] Automated testing
- [ ] Final documentation
- [ ] Application demonstration

## Development Team

| Member | Project Role |
|---|---|
| Chau Huu Nghi | Project Contributor |
| Tran Huu Loc | Project Contributor |
| Le Ba Tam | Project Contributor |

## Project Status

**Currently under active development.**

Installation instructions, demonstration screenshots, trained models, and experimental results will be added as implementation progresses.

## Acknowledgements

This project uses publicly available research datasets and open-source technologies.

All dataset credits belong to their respective authors and research institutions.
