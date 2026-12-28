"""Compare 3 quality backbones (EfficientNet-B0, ResNet18, MobileNetV3-Small)
on the clean 4,600-crop external_quality_balanced dataset (Val 1,189, Test 1,134).

Reuses the already-trained outputs/quality_v2_final/quality_deep_best_v2.pt for EfficientNet-B0
and trains ResNet18 & MobileNetV3-Small under the exact same protocol, then benchmarks
size (MB) and P50/P95 single-crop GPU latency (ms).
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed/external_quality_balanced"
OUT_DIR = ROOT / "outputs/quality_backbones_v2"
EFF_CKPT = ROOT / "outputs/quality_v2_final/quality_deep_best_v2.pt"

RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 15
PATIENCE = 5
LR = 3e-4
CLASSES = ["Fresh", "Rotten"]


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    if name == "EfficientNet-B0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=w)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        return net
    if name == "ResNet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=w)
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    if name == "MobileNetV3-Small":
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=w)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, 2)
        return net
    raise ValueError(f"Unknown backbone: {name}")


@torch.no_grad()
def eval_model(net: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    net.eval()
    yt, pr = [], []
    for x, y in loader:
        probs = torch.softmax(net(x.to(device)), dim=1)[:, 1].cpu().numpy()
        yt.extend(y.numpy().tolist())
        pr.extend(probs.tolist())
    yt_a = np.asarray(yt, dtype=np.int64)
    pr_a = np.asarray(pr, dtype=np.float64)
    yp_a = (pr_a >= 0.5).astype(np.int64)
    return {
        "accuracy": round(float(accuracy_score(yt_a, yp_a)), 4),
        "macro_f1": round(float(f1_score(yt_a, yp_a, labels=[0, 1], average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(yt_a, pr_a)), 4),
        "rotten_precision": round(float(precision_score(yt_a, yp_a, pos_label=1, zero_division=0)), 4),
        "rotten_recall": round(float(recall_score(yt_a, yp_a, pos_label=1, zero_division=0)), 4),
    }


@torch.no_grad()
def benchmark_latency_ms(net: nn.Module, device: torch.device, n_runs: int = 100) -> tuple[float, float]:
    net.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(15):
        _ = net(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(n_runs):
        t0 = perf_counter()
        _ = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2), round(float(np.percentile(times, 95)), 2)


def train_backbone(name: str, dl_train: DataLoader, dl_val: DataLoader, weights: torch.Tensor, device: torch.device, save_path: Path) -> None:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    net = build_backbone(name, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_f1 = -1.0
    no_imp = 0
    for ep in range(1, EPOCHS + 1):
        net.train()
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x), y)
            loss.backward()
            opt.step()
        sched.step()
        vr = eval_model(net, dl_val, device)
        print(f"  [{name}] Ep {ep:02d}/{EPOCHS} | val_f1={vr['macro_f1']:.4f} | val_auc={vr['roc_auc']:.4f}")
        if vr["macro_f1"] > best_f1:
            best_f1 = vr["macro_f1"]
            no_imp = 0
            torch.save({"model_state_dict": net.state_dict(), "classes": CLASSES}, save_path)
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print(f"  [{name}] Early stopping at ep {ep}")
                break


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tfm_tr = transforms.Compose(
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
    tfm_ev = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    ds_tr = datasets.ImageFolder(DATA_DIR / "train", transform=tfm_tr)
    ds_va = datasets.ImageFolder(DATA_DIR / "val", transform=tfm_ev)
    ds_te = datasets.ImageFolder(DATA_DIR / "test", transform=tfm_ev)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    counts = np.bincount(ds_tr.targets, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)

    results = {}
    for name in ("EfficientNet-B0", "ResNet18", "MobileNetV3-Small"):
        ckpt_path = EFF_CKPT if name == "EfficientNet-B0" else (OUT_DIR / f"{name.lower().replace('-', '_')}.pt")
        if not ckpt_path.exists():
            print(f"Training {name}...")
            train_backbone(name, dl_tr, dl_va, weights, device, ckpt_path)
        net = build_backbone(name, pretrained=False).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model_state_dict"])
        val_m = eval_model(net, dl_va, device)
        test_m = eval_model(net, dl_te, device)
        p50, p95 = benchmark_latency_ms(net, device)
        params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
        results[name] = {
            "params_millions": params_m,
            "size_mb": size_mb,
            "p50_ms": p50,
            "p95_ms": p95,
            "val": val_m,
            "test": test_m,
        }
        print(f"==> {name}: Test Acc={test_m['accuracy']}, Macro-F1={test_m['macro_f1']}, AUC={test_m['roc_auc']}, P50={p50}ms, {size_mb}MB")

    out_json = ROOT / "outputs/quality_backbone_comparison_v2.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
