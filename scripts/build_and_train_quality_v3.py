"""Build Quality v3 dataset (re-masked with YOLO11n-seg v2 + real small-blemish Reject/Healthy
from data/raw/tomato_fruits, dHash Hamming <= 4, zero group leakage) and train EfficientNet-B0 v3
at 320x320 resolution on GPU.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import QUALITY_INPUT_SIZE, _cat_va_che_nen_crop
from backend.vision.deep_seg import phan_doan_deep
from scripts.clean_and_balance_external_quality import (
    compute_dhash_u64,
    hamming_distances,
    load_profnourasemary_rows,
)

OUT_DATA_DIR = ROOT / "data/processed/quality_v3_320"
OUT_MODEL_DIR = ROOT / "outputs/quality_v3_final"
CLASSES = ["Fresh", "Rotten"]
RANDOM_STATE = 42
BATCH_SIZE = 16  # 320x320 fits comfortably in 4GB GTX 1650 VRAM
EPOCHS = 16
PATIENCE = 5
LR = 3e-4


def assign_split(group_key: str) -> str:
    b = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if b < 70 else ("val" if b < 85 else "test")


def build_v3_dataset() -> dict[str, object]:
    if OUT_DATA_DIR.exists():
        shutil.rmtree(OUT_DATA_DIR)

    # 1. Load 3 YOLO field datasets + profnourasemary
    df_ext = pd.read_csv(ROOT / "data/splits/external_quality_crops.csv")
    df_ext["pre_segmented"] = False
    noura = load_profnourasemary_rows()
    if noura:
        df_ext = pd.concat([df_ext, pd.DataFrame(noura)], ignore_index=True)

    # 2. Add small-blemish Reject vs Healthy/Ripe/Unripe from data/raw/tomato_fruits (capped for balance)
    tf_root = ROOT / "data/raw/tomato_fruits"
    tf_rows: list[dict] = []
    rng = np.random.default_rng(RANDOM_STATE)
    if tf_root.exists():
        for folder, q_lbl, cap in (
            ("Reject", "Rotten", 700),
            ("Healthy", "Fresh", 300),
            ("Ripe", "Fresh", 200),
            ("Unripe", "Fresh", 200),
        ):
            fdir = tf_root / folder
            if not fdir.exists():
                continue
            files = sorted(fdir.glob("*.jpg")) + sorted(fdir.glob("*.png"))
            if len(files) > cap:
                idx = rng.choice(len(files), size=cap, replace=False)
                files = [files[int(i)] for i in sorted(idx)]
            for p in files:
                gkey = f"tomato_fruits:{folder}:{p.stem}"
                tf_rows.append(
                    {
                        "source_dataset": "tomato_fruits_small_defect",
                        "original_image_key": gkey,
                        "original_class": folder,
                        "quality_label": q_lbl,
                        "split": assign_split(gkey),
                        "crop_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                        "pre_segmented": False,
                    }
                )
    if tf_rows:
        df_ext = pd.concat([df_ext, pd.DataFrame(tf_rows)], ignore_index=True)

    # Filter & deduplicate (min_dim >= 48, lap_var >= 20, dHash Hamming <= 4)
    rows = []
    for r in df_ext.itertuples(index=False):
        p = ROOT / r.crop_path
        img = cv2.imread(str(p))
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        aspect = w / float(max(h, 1))
        if min(h, w) < 48 or aspect < 0.33 or aspect > 3.0:
            continue
        lap = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if lap < 20.0:
            continue
        rows.append(
            {
                "source_dataset": r.source_dataset,
                "original_image_key": r.original_image_key,
                "original_class": r.original_class,
                "quality_label": r.quality_label,
                "split": r.split,
                "crop_path": r.crop_path,
                "pre_segmented": bool(r.pre_segmented),
                "area": h * w,
                "lap": lap,
                "dhash_u64": compute_dhash_u64(img),
            }
        )

    clean = pd.DataFrame(rows).sort_values(["area", "lap"], ascending=[False, False]).reset_index(drop=True)
    kept_h, kept_l, kept_i = [], [], []
    conflict_drop: set[int] = set()
    for idx, r in enumerate(clean.itertuples(index=False)):
        hv = np.uint64(r.dhash_u64)
        if kept_h:
            dists = hamming_distances(hv, np.asarray(kept_h, dtype=np.uint64))
            ms = np.where(dists <= 4)[0]
            if ms.size > 0:
                if any(kept_l[m] != r.quality_label for m in ms):
                    for m in ms:
                        conflict_drop.add(kept_i[m])
                continue
        kept_h.append(hv)
        kept_l.append(r.quality_label)
        kept_i.append(idx)

    clean = clean.iloc[[i for i in kept_i if i not in conflict_drop]].reset_index(drop=True)

    # Verify zero group leakage
    skeys = {s: set(clean.loc[clean["split"] == s, "original_image_key"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (skeys[a] & skeys[b]), f"Leakage {a}-{b}"

    # Balance train to 1.4x Fresh : 1x Rotten, keep val/test capped at 1,800 Fresh to keep YOLO masking fast (~2 min)
    tr_rot = clean[(clean["split"] == "train") & (clean["quality_label"] == "Rotten")]
    tr_fr = clean[(clean["split"] == "train") & (clean["quality_label"] == "Fresh")]
    cap_tr_fr = min(len(tr_fr), int(round(len(tr_rot) * 1.4)))
    sel_tr_fr = tr_fr.sample(n=cap_tr_fr, random_state=RANDOM_STATE)

    export_parts = [tr_rot, sel_tr_fr]
    for sp in ("val", "test"):
        sp_rot = clean[(clean["split"] == sp) & (clean["quality_label"] == "Rotten")]
        sp_fr = clean[(clean["split"] == sp) & (clean["quality_label"] == "Fresh")]
        if len(sp_fr) > 1000:
            sp_fr = sp_fr.sample(n=1000, random_state=RANDOM_STATE)
        export_parts.extend([sp_rot, sp_fr])
    exp_df = pd.concat(export_parts, ignore_index=True)

    empty_yolo = 0
    exported_counts: dict[str, dict[str, int]] = {"train": {"Fresh": 0, "Rotten": 0}, "val": {"Fresh": 0, "Rotten": 0}, "test": {"Fresh": 0, "Rotten": 0}}
    for i, r in enumerate(exp_df.itertuples(index=False), start=1):
        src = ROOT / r.crop_path
        img = cv2.imread(str(src))
        if img is None:
            continue
        if r.pre_segmented:
            white = np.all(img >= 240, axis=2).astype(np.uint8) * 255
            h_i, w_i = white.shape
            ff = white.copy()
            ff_m = np.zeros((h_i + 2, w_i + 2), dtype=np.uint8)
            for sx, sy in ((0, 0), (w_i - 1, 0), (0, h_i - 1), (w_i - 1, h_i - 1)):
                if ff[sy, sx] == 255:
                    cv2.floodFill(ff, ff_m, (sx, sy), 128)
            fg_m = np.where(ff == 128, 0, 255).astype(np.uint8)
            masked = _cat_va_che_nen_crop(img, fg_m, pad_ratio=0.08)
        else:
            # Segment with YOLO11n-seg v2 (only 0.5% empty on diseased fruits!)
            mask = phan_doan_deep(img, conf=0.20)
            if int(np.count_nonzero(mask)) < 25:
                empty_yolo += 1
                continue
            masked = _cat_va_che_nen_crop(img, mask, pad_ratio=0.08)
        dst = OUT_DATA_DIR / r.split / r.quality_label
        dst.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst / f"{r.source_dataset}_{i}_{src.stem}.jpg"), masked, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        exported_counts[r.split][r.quality_label] += 1
        if i % 1500 == 0 or i == len(exp_df):
            print(f"Masked v3 {i}/{len(exp_df)} (empty_yolo={empty_yolo})")

    return {"exported_counts": exported_counts, "empty_yolo_v2": empty_yolo}


@torch.no_grad()
def evaluate(net: nn.Module, loader: DataLoader, device: torch.device, thr: float = 0.5):
    net.eval()
    yt, pr = [], []
    for x, y in loader:
        probs = torch.softmax(net(x.to(device)), dim=1)[:, 1].cpu().numpy()
        yt.extend(y.numpy().tolist())
        pr.extend(probs.tolist())
    yt_a = np.asarray(yt, dtype=np.int64)
    pr_a = np.asarray(pr, dtype=np.float64)
    yp_a = (pr_a >= thr).astype(np.int64)
    rep = classification_report(yt_a, yp_a, labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0)
    return {
        "y_true": yt_a,
        "p_rotten": pr_a,
        "accuracy": float(accuracy_score(yt_a, yp_a)),
        "balanced_accuracy": float(balanced_accuracy_score(yt_a, yp_a)),
        "macro_f1": float(f1_score(yt_a, yp_a, labels=[0, 1], average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(yt_a, pr_a)),
        "rotten_precision": float(rep["Rotten"]["precision"]),
        "rotten_recall": float(rep["Rotten"]["recall"]),
        "cm": confusion_matrix(yt_a, yp_a, labels=[0, 1]).tolist(),
    }


def main() -> None:
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Step 1: Building Quality v3 dataset (YOLO-seg v2 + tomato_fruits Reject) ===")
    ds_stats = build_v3_dataset()
    print("Dataset v3 stats:", json.dumps(ds_stats))

    print(f"=== Step 2: Training EfficientNet-B0 v3 at {QUALITY_INPUT_SIZE}x{QUALITY_INPUT_SIZE} ===")
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tfm_tr = transforms.Compose(
        [
            transforms.Resize((QUALITY_INPUT_SIZE, QUALITY_INPUT_SIZE)),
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
            transforms.Resize((QUALITY_INPUT_SIZE, QUALITY_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    ds_tr = datasets.ImageFolder(OUT_DATA_DIR / "train", transform=tfm_tr)
    ds_va = datasets.ImageFolder(OUT_DATA_DIR / "val", transform=tfm_ev)
    ds_te = datasets.ImageFolder(OUT_DATA_DIR / "test", transform=tfm_ev)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    counts = np.bincount(ds_tr.targets, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)

    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
    net.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_f1 = -1.0
    no_imp = 0
    best_path = OUT_MODEL_DIR / "quality_deep_best_v3.pt"
    t0 = perf_counter()

    for ep in range(1, EPOCHS + 1):
        net.train()
        loss_s = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x), y)
            loss.backward()
            opt.step()
            loss_s += float(loss.item()) * len(y)
        sched.step()
        vr = evaluate(net, dl_va, device)
        print(f"Ep {ep:02d}/{EPOCHS} | loss={loss_s/len(ds_tr):.4f} | val_f1={vr['macro_f1']:.4f} | val_auc={vr['roc_auc']:.4f} | rot_rec={vr['rotten_recall']:.4f}")
        if vr["macro_f1"] > best_f1:
            best_f1 = vr["macro_f1"]
            no_imp = 0
            torch.save({"model_state_dict": net.state_dict(), "classes": CLASSES, "input_size": QUALITY_INPUT_SIZE}, best_path)
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print(f"Early stopping at epoch {ep}")
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    vr = evaluate(net, dl_va, device)
    prec, rec, thrs = precision_recall_curve(vr["y_true"], vr["p_rotten"])
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    best_thr = float(thrs[int(np.argmax(f1s))]) if len(thrs) else 0.5
    te_05 = evaluate(net, dl_te, device, thr=0.5)
    te_cal = evaluate(net, dl_te, device, thr=best_thr)

    out_m = {
        "input_size": QUALITY_INPUT_SIZE,
        "train_seconds": round(perf_counter() - t0, 1),
        "dataset": ds_stats,
        "val_at_0.5": {k: v for k, v in vr.items() if k not in ("y_true", "p_rotten")},
        "calibrated_val_thr": round(best_thr, 4),
        "test_at_0.5": {k: v for k, v in te_05.items() if k not in ("y_true", "p_rotten")},
        "test_at_cal_thr": {k: v for k, v in te_cal.items() if k not in ("y_true", "p_rotten")},
    }
    (OUT_MODEL_DIR / "quality_v3_metrics.json").write_text(json.dumps(out_m, indent=2), encoding="utf-8")
    print(json.dumps(out_m, indent=2))

    # Backup v2 and deploy v3 -> models/quality_deep_best.pt
    dst = ROOT / "models/quality_deep_best.pt"
    bak_v2 = ROOT / "models/quality_deep_best_v2_backup.pt"
    if not bak_v2.exists() and dst.exists():
        shutil.copy2(dst, bak_v2)
    shutil.copy2(best_path, dst)
    print("Deployed Quality v3 (320x320) -> models/quality_deep_best.pt")


if __name__ == "__main__":
    main()
