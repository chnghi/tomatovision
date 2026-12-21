from __future__ import annotations

import hashlib
import json
import platform
import shutil
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import pandas as pd
import torch
import torchvision
import ultralytics
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data/yolo_seg_tomato/data.yaml"
BASE_WEIGHTS = ROOT / "models/yolo11n-seg.pt"
BEST_OUT = ROOT / "models/yolo11n-seg-tomato.pt"
LAST_OUT = ROOT / "models/yolo11n-seg-tomato-last.pt"
PROJECT_DIR = ROOT / "runs/segment"
RUN_NAME = "yolo11n_tomato"
CHART_DIR = ROOT / "reports/charts"
OUT_DIR = ROOT / "outputs"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _ve_training_curves(csv_path: Path, out_path: Path) -> None:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    axes[0].plot(ep, df["train/box_loss"], label="Train Box Loss", lw=1.8)
    axes[0].plot(ep, df["train/seg_loss"], label="Train Seg Loss", lw=1.8)
    axes[0].plot(ep, df["train/cls_loss"], label="Train Cls Loss", lw=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Losses (YOLO11n-seg Fine-tune)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, df["metrics/mAP50(M)"], "o-", label="Val Mask mAP50", lw=1.8)
    axes[1].plot(ep, df["metrics/mAP50-95(M)"], "s-", label="Val Mask mAP50-95", lw=1.8)
    axes[1].plot(ep, df["metrics/precision(M)"], "--", label="Val Mask Precision", lw=1.4)
    axes[1].plot(ep, df["metrics/recall(M)"], ":", label="Val Mask Recall", lw=1.6)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Giá trị (0–1)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Validation Mask Metrics theo Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    run_dir = PROJECT_DIR / RUN_NAME
    if run_dir.exists():
        shutil.rmtree(run_dir)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(BASE_WEIGHTS))

    t0 = perf_counter()
    model.train(
        data=str(DATA_YAML),
        epochs=20,
        imgsz=640,
        batch=16,
        seed=42,
        patience=10,
        device=device,
        workers=0,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )
    train_sec = perf_counter() - t0

    best_src = run_dir / "weights/best.pt"
    last_src = run_dir / "weights/last.pt"
    shutil.copy2(best_src, BEST_OUT)
    shutil.copy2(last_src, LAST_OUT)

    results_csv = run_dir / "results.csv"
    _ve_training_curves(results_csv, CHART_DIR / "yolo_training_curves.png")

    df_res = pd.read_csv(results_csv)
    df_res.columns = [c.strip() for c in df_res.columns]
    best_row = df_res.loc[df_res["metrics/mAP50-95(M)"].idxmax()]

    meta = {
        "base_weights": str(BASE_WEIGHTS.relative_to(ROOT)).replace("\\", "/"),
        "best_weights": str(BEST_OUT.relative_to(ROOT)).replace("\\", "/"),
        "last_weights": str(LAST_OUT.relative_to(ROOT)).replace("\\", "/"),
        "best_sha256": _sha256(BEST_OUT),
        "last_sha256": _sha256(LAST_OUT),
        "config": {
            "model": "yolo11n-seg.pt",
            "classes": 1,
            "class_names": {0: "tomato"},
            "epochs": 20,
            "imgsz": 640,
            "batch": 16,
            "seed": 42,
            "patience": 10,
            "device": str(device),
        },
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__,
        },
        "training_time_sec": round(train_sec, 2),
        "best_epoch": int(best_row["epoch"]),
        "best_val_metrics": {
            "mask_map50": round(float(best_row["metrics/mAP50(M)"]), 4),
            "mask_map50_95": round(float(best_row["metrics/mAP50-95(M)"]), 4),
            "mask_precision": round(float(best_row["metrics/precision(M)"]), 4),
            "mask_recall": round(float(best_row["metrics/recall(M)"]), 4),
        },
    }
    (OUT_DIR / "yolo_finetune_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
