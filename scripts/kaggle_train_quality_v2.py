"""Self-contained Kaggle GPU training script for EfficientNet-B0 (Fresh vs Rotten).

Inputs (Kaggle Dataset unzipped from external_quality_balanced_kaggle.zip):
  /kaggle/input/tomatovision-quality-v2/{train,val,test}/{Fresh,Rotten}/*.jpg

Outputs (/kaggle/working/quality_v2_out/):
  - quality_deep_best_v2.pt  (compatible with backend/vision/deep_quality.py)
  - quality_v2_metrics.json  (Val + independent 1,209-crop Test metrics + ROC/PR optimal threshold)
  - quality_v2_confusion_matrix.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

matplotlib.use("Agg")

RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = int(os.getenv("TOMATOVISION_EPOCHS", "20"))
NUM_WORKERS = int(os.getenv("TOMATOVISION_WORKERS", "2"))
LR = 3e-4
PATIENCE = 6
CLASSES = ["Fresh", "Rotten"]

DATA_DIR = Path(os.getenv("TOMATOVISION_QUALITY_DIR", "/kaggle/input/tomatovision-quality-v2"))
OUT_DIR = Path(os.getenv("TOMATOVISION_QUALITY_OUT", "/kaggle/working/quality_v2_out"))


def build_model(num_classes: int = 2) -> nn.Module:
    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = net.classifier[1].in_features
    net.classifier[1] = nn.Linear(in_features, num_classes)
    return net


@torch.no_grad()
def evaluate(net: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5):
    net.eval()
    y_true, p_rotten = [], []
    for x, y in loader:
        logits = net(x.to(device))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        y_true.extend(y.numpy().tolist())
        p_rotten.extend(probs.tolist())

    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(p_rotten, dtype=np.float64)
    yp = (pr >= threshold).astype(np.int64)
    rep = classification_report(yt, yp, labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0)
    return {
        "y_true": yt,
        "p_rotten": pr,
        "y_pred": yp,
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=[0, 1], average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(yt, pr)) if len(np.unique(yt)) == 2 else 0.0,
        "rotten_precision": float(rep["Rotten"]["precision"]),
        "rotten_recall": float(rep["Rotten"]["recall"]),
        "rotten_f1": float(rep["Rotten"]["f1-score"]),
        "cm": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
        "report": rep,
    }


def find_best_threshold(y_true: np.ndarray, p_rotten: np.ndarray) -> float:
    prec, rec, thrs = precision_recall_curve(y_true, p_rotten)
    if len(thrs) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    return float(thrs[int(np.argmax(f1s))])


def main() -> None:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| DATA_DIR:", DATA_DIR)

    tfm_train = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tfm_eval = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    ds_train = datasets.ImageFolder(DATA_DIR / "train", transform=tfm_train)
    ds_val = datasets.ImageFolder(DATA_DIR / "val", transform=tfm_eval)
    ds_test = datasets.ImageFolder(DATA_DIR / "test", transform=tfm_eval)
    assert ds_train.classes == CLASSES, f"Unexpected classes: {ds_train.classes}"

    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    counts = np.bincount(ds_train.targets, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)
    print(f"Train counts={counts.tolist()}, class_weights={weights.cpu().numpy().round(3).tolist()}")

    net = build_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1 = -1.0
    no_improve = 0
    best_path = OUT_DIR / "quality_deep_best_v2.pt"
    t0 = perf_counter()

    for epoch in range(1, EPOCHS + 1):
        net.train()
        loss_sum = 0.0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(y)
        scheduler.step()

        val_res = evaluate(net, dl_val, device, threshold=0.5)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | loss={loss_sum/len(ds_train):.4f} "
            f"| val_f1={val_res['macro_f1']:.4f} | val_auc={val_res['roc_auc']:.4f} "
            f"| rotten_rec={val_res['rotten_recall']:.4f}"
        )
        if val_res["macro_f1"] > best_f1:
            best_f1 = val_res["macro_f1"]
            no_improve = 0
            torch.save({"model_state_dict": net.state_dict(), "classes": CLASSES}, best_path)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])

    val_default = evaluate(net, dl_val, device, threshold=0.5)
    best_thr = find_best_threshold(val_default["y_true"], val_default["p_rotten"])
    test_default = evaluate(net, dl_test, device, threshold=0.5)
    test_cal = evaluate(net, dl_test, device, threshold=best_thr)

    metrics = {
        "train_seconds": round(perf_counter() - t0, 1),
        "splits": {"train": len(ds_train), "val": len(ds_val), "test": len(ds_test)},
        "val_at_0.5": {k: v for k, v in val_default.items() if k not in ("y_true", "p_rotten", "y_pred")},
        "calibrated_val_threshold": round(best_thr, 4),
        "test_at_0.5": {k: v for k, v in test_default.items() if k not in ("y_true", "p_rotten", "y_pred")},
        "test_at_calibrated_thr": {k: v for k, v in test_cal.items() if k not in ("y_true", "p_rotten", "y_pred")},
    }
    (OUT_DIR / "quality_v2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = np.asarray(test_default["cm"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap=plt.cm.Blues)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True", title=f"EfficientNet-B0 v2 Test CM (Acc={test_default['accuracy']:.3f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "quality_v2_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\nDONE. Test@0.5: Acc={test_default['accuracy']:.4f}, Macro-F1={test_default['macro_f1']:.4f}, AUC={test_default['roc_auc']:.4f}")
    print(f"Test@{best_thr:.3f}: Acc={test_cal['accuracy']:.4f}, Macro-F1={test_cal['macro_f1']:.4f}, Rotten-Rec={test_cal['rotten_recall']:.4f}")


if __name__ == "__main__":
    main()
