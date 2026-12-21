from __future__ import annotations

import copy
import json
import os
import platform
import random
import sys
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/deep_quality_cls"
CKPT_DIR = ROOT / "models/benchmark_quality"
OUT_DIR = ROOT / "outputs"
CHART_DIR = ROOT / "reports/charts"
EPOCHS = 15
BATCH_SIZE = 32
LR = 3e-4
SEED = 42


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tao_mo_hinh(ten: str, num_classes: int = 2) -> nn.Module:
    if ten == "EfficientNet-B0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        return net
    if ten == "ResNet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    if ten == "MobileNetV3-Small":
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, num_classes)
        return net
    raise ValueError(ten)


def _train_va_danh_gia(
    ten: str,
    train_ds: datasets.ImageFolder,
    val_ds: datasets.ImageFolder,
    device: torch.device,
) -> dict:
    _set_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    net = _tao_mo_hinh(ten, len(train_ds.classes)).to(device)
    n_params = sum(p.numel() for p in net.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1 = -1.0
    best_epoch = 0
    best_weights = None
    history = []

    t_train0 = perf_counter()
    for ep in range(1, EPOCHS + 1):
        net.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x.size(0)
        scheduler.step()

        net.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in val_loader:
                preds = net(x.to(device)).argmax(dim=1).cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(y.numpy().tolist())

        tr_loss = running_loss / len(train_ds)
        val_f1 = float(f1_score(y_true, y_pred, average="macro"))
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_macro_f1": round(val_f1, 4)})
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = ep
            best_weights = copy.deepcopy(net.state_dict())

    train_sec = perf_counter() - t_train0
    assert best_weights is not None
    net.load_state_dict(best_weights)

    slug = ten.lower().replace("-", "_")
    ckpt_path = CKPT_DIR / f"{slug}.pt"
    torch.save({"model_state_dict": best_weights, "classes": train_ds.classes}, ckpt_path)
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    # Đánh giá chi tiết trên best checkpoint
    net.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in val_loader:
            probs = torch.softmax(net(x.to(device)), dim=1).cpu().numpy()
            y_prob.extend(probs[:, 1].tolist())
            y_pred.extend(np.argmax(probs, axis=1).tolist())
            y_true.extend(y.numpy().tolist())

    y_true_a = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred)
    y_prob_a = np.asarray(y_prob)
    cm = confusion_matrix(y_true_a, y_pred_a, labels=[0, 1])
    rep = classification_report(y_true_a, y_pred_a, target_names=val_ds.classes, output_dict=True, zero_division=0)

    # Đánh giá theo từng video trong Val (fresh_08, rotten_07)
    val_paths = [Path(p) for p, _ in val_ds.samples]
    per_video = {}
    for vid_name in sorted({p.stem.rsplit("_f", 1)[0] for p in val_paths}):
        idxs = [i for i, p in enumerate(val_paths) if p.stem.rsplit("_f", 1)[0] == vid_name]
        per_video[vid_name] = {
            "n_frames": len(idxs),
            "accuracy": round(float(accuracy_score(y_true_a[idxs], y_pred_a[idxs])), 4),
        }

    # Đo độ trễ suy luận đơn lẻ trên Val (có warm-up 10 ảnh)
    val_tf_single = val_ds.transform
    single_imgs = [val_ds.loader(p) for p, _ in val_ds.samples]
    with torch.no_grad():
        for i in range(10):
            _ = net(val_tf_single(single_imgs[i]).unsqueeze(0).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        for im in single_imgs:
            t0 = perf_counter()
            xt = val_tf_single(im).unsqueeze(0).to(device)
            _ = torch.softmax(net(xt), dim=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((perf_counter() - t0) * 1000.0)

    return {
        "model": ten,
        "params": int(n_params),
        "ckpt_mb": round(ckpt_mb, 2),
        "ckpt_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "train_time_sec": round(train_sec, 2),
        "best_epoch": int(best_epoch),
        "val_accuracy": round(float(accuracy_score(y_true_a, y_pred_a)), 4),
        "val_balanced_accuracy": round(float(balanced_accuracy_score(y_true_a, y_pred_a)), 4),
        "val_macro_f1": round(float(f1_score(y_true_a, y_pred_a, average="macro")), 4),
        "val_roc_auc": round(float(roc_auc_score(y_true_a, y_prob_a)), 4),
        "per_class": {
            c: {
                "precision": round(float(rep[c]["precision"]), 4),
                "recall": round(float(rep[c]["recall"]), 4),
                "f1": round(float(rep[c]["f1-score"]), 4),
                "support": int(rep[c]["support"]),
            }
            for c in val_ds.classes
        },
        "per_video": per_video,
        "confusion_matrix": cm.tolist(),
        "latency_median_ms": round(float(np.median(times_ms)), 2),
        "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
        "history": history,
    }


def _ve_cac_bieu_do(results: list[dict]) -> None:
    names = [r["model"] for r in results]
    accs = [r["val_accuracy"] for r in results]
    f1s = [r["val_macro_f1"] for r in results]

    # 1. Accuracy & Macro-F1
    x = np.arange(len(names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    b1 = ax.bar(x - w / 2, accs, w, label="Val Accuracy", color="#2563eb")
    b2 = ax.bar(x + w / 2, f1s, w, label="Val Macro-F1", color="#16a34a")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0.85, 1.03)
    ax.set_xticks(x, labels=names)
    ax.set_ylabel("Điểm số (0–1)")
    ax.set_title("So sánh Accuracy và Macro-F1 trên tập Validation (n=327)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "quality_model_comparison_metrics.png", dpi=150)
    plt.close(fig)

    # 2. Số tham số & Thời gian suy luận Median
    params_m = [r["params"] / 1e6 for r in results]
    lats = [r["latency_median_ms"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
    axes[0].bar(names, params_m, color=["#2563eb", "#f59e0b", "#16a34a"])
    axes[0].set_ylabel("Triệu tham số (M)")
    axes[0].set_title("Số lượng tham số")
    for i, v in enumerate(params_m):
        axes[0].text(i, v + 0.25, f"{v:.2f}M", ha="center", fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(names, lats, color=["#2563eb", "#f59e0b", "#16a34a"])
    axes[1].set_ylabel("Thời gian suy luận Median (ms/ảnh)")
    axes[1].set_title("Độ trễ suy luận trên GPU (224x224)")
    for i, v in enumerate(lats):
        axes[1].text(i, v + 0.12, f"{v:.2f} ms", ha="center", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("So sánh độ phức tạp và tốc độ 3 kiến trúc CNN", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "quality_model_params_latency.png", dpi=150)
    plt.close(fig)

    # 3. Confusion Matrix 3 mô hình
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    cls_lbl = ["Fresh", "Rotten"]
    for ax, r in zip(axes, results):
        cm = np.asarray(r["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=cls_lbl)
        ax.set_yticks([0, 1], labels=cls_lbl)
        ax.set_title(f"{r['model']}\nAcc={r['val_accuracy']:.4f} | F1={r['val_macro_f1']:.4f}", fontsize=10)
        ng = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > ng else "black", fontsize=12, fontweight="bold")
    fig.suptitle("Ma trận nhầm lẫn trên tập Validation (n=327)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "quality_model_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 4. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    for r in results:
        eps = [h["epoch"] for h in r["history"]]
        axes[0].plot(eps, [h["train_loss"] for h in r["history"]], "o-", lw=1.6, label=r["model"])
        axes[1].plot(eps, [h["val_macro_f1"] for h in r["history"]], "s-", lw=1.6, label=r["model"])
    axes[0].set_title("Train Loss qua 15 Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_title("Validation Macro-F1 qua 15 Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.7, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "quality_model_training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=val_tf)

    results = []
    for ten in ("EfficientNet-B0", "ResNet18", "MobileNetV3-Small"):
        r = _train_va_danh_gia(ten, train_ds, val_ds, device)
        results.append(r)
        print(f"DONE {ten}: Acc={r['val_accuracy']} F1={r['val_macro_f1']} params={r['params']} t_med={r['latency_median_ms']}ms")

    _ve_cac_bieu_do(results)

    out_json = {
        "environment": {
            "os": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
        },
        "models": results,
    }
    (OUT_DIR / "quality_model_comparison.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Params": r["params"],
                "Ckpt_MB": r["ckpt_mb"],
                "Train_Sec": r["train_time_sec"],
                "Best_Epoch": r["best_epoch"],
                "Val_Accuracy": r["val_accuracy"],
                "Val_Balanced_Acc": r["val_balanced_accuracy"],
                "Val_Macro_F1": r["val_macro_f1"],
                "Val_ROC_AUC": r["val_roc_auc"],
                "Latency_Median_ms": r["latency_median_ms"],
                "Latency_P95_ms": r["latency_p95_ms"],
            }
            for r in results
        ]
    ).to_csv(OUT_DIR / "quality_model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
