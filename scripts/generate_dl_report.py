from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import (
    DEFAULT_DEEP_QUALITY_PATH,
    _cat_va_che_nen_crop,
    du_doan_chat_luong_deep,
    nap_mo_hinh_chat_luong_deep,
)
from backend.vision.deep_seg import phan_doan_deep
from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.preprocess import resize_anh
from backend.vision.quality import DEFAULT_QUALITY_MODEL_PATH, du_doan_chat_luong

DATA_DIR = ROOT / "data/deep_quality_cls"
OUT_DIR = ROOT / "reports/charts"
RAW_VIDEOS_DIR = ROOT / "raw_videos"


def _doc_frame_video(video_path: Path, vi_tri_ty_le: float = 0.2) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    tong = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = max(0, min(tong - 1, int(tong * vi_tri_ty_le)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Không đọc được frame từ {video_path}")
    return frame


def danh_gia_tap_val() -> tuple[dict, np.ndarray, np.ndarray]:
    goi = nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    net = goi["net"]
    device = goi["device"]

    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            probs = torch.softmax(net(x), dim=1).cpu().numpy()
            y_prob.extend(probs[:, 1].tolist())
            y_pred.extend(np.argmax(probs, axis=1).tolist())
            y_true.extend(y.numpy().tolist())

    y_true_arr = np.array(y_true, dtype=int)
    y_pred_arr = np.array(y_pred, dtype=int)
    y_prob_arr = np.array(y_prob, dtype=float)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    rep = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=val_ds.classes,
        output_dict=True,
        digits=4,
    )

    metrics = {
        "model_path": str(DEFAULT_DEEP_QUALITY_PATH.relative_to(ROOT)).replace("\\", "/"),
        "val_dir": str((DATA_DIR / "val").relative_to(ROOT)).replace("\\", "/"),
        "num_samples": int(len(val_ds)),
        "classes": list(val_ds.classes),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "macro_f1": round(float(f1_score(y_true_arr, y_pred_arr, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "average_precision": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()},
        "per_class": {
            cls: {
                "precision": round(float(rep[cls]["precision"]), 4),
                "recall": round(float(rep[cls]["recall"]), 4),
                "f1": round(float(rep[cls]["f1-score"]), 4),
                "support": int(rep[cls]["support"]),
            }
            for cls in val_ds.classes
        },
    }
    (OUT_DIR / "quality_deep_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics, y_true_arr, y_prob_arr


def ve_confusion_matrix(metrics: dict) -> None:
    cm = np.array(metrics["confusion_matrix"]["matrix"])
    labels_tag = [["TN", "FP"], ["FN", "TP"]]
    classes = ["Fresh (0)", "Rotten (1)"]

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1], labels=classes)
    ax.set_yticks([0, 1], labels=classes)
    ax.set_xlabel("Nhãn dự đoán", fontsize=11)
    ax.set_ylabel("Nhãn thực tế", fontsize=11)
    ax.set_title(
        f"Confusion Matrix - EfficientNet-B0 (Val n={metrics['num_samples']})\n"
        f"Acc={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f}",
        fontsize=11,
        pad=12,
    )

    nguong = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            mau = "white" if cm[i, j] > nguong else "black"
            ax.text(
                j,
                i,
                f"{labels_tag[i][j]}\n{cm[i, j]}",
                ha="center",
                va="center",
                color=mau,
                fontsize=13,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_deep.png", dpi=150)
    plt.close(fig)


def ve_roc_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, metrics: dict) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    axes[0].plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve (Rotten vs Fresh)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        rec,
        prec,
        color="#dc2626",
        lw=2,
        label=f"AP = {metrics['average_precision']:.4f}",
    )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve (Rotten)")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "roc_pr_curve_deep.png", dpi=150)
    plt.close(fig)


def ve_phan_bo_du_lieu() -> None:
    dem: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0})
    for split in ("train", "val"):
        for cls in ("fresh", "rotten"):
            for p in (DATA_DIR / split / cls).glob("*"):
                if p.is_file():
                    vid = p.stem.rsplit("_f", 1)[0]
                    dem[vid][split] += 1

    videos = sorted(dem.keys())
    train_vals = [dem[v]["train"] for v in videos]
    val_vals = [dem[v]["val"] for v in videos]

    x = np.arange(len(videos))
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    b1 = ax.bar(x, train_vals, width=0.65, label="Train (n=1,281)", color="#16a34a")
    b2 = ax.bar(
        x,
        val_vals,
        width=0.65,
        bottom=train_vals,
        label="Val (n=327)",
        color="#f59e0b",
    )

    for i, (tr, va) in enumerate(zip(train_vals, val_vals)):
        ax.text(i, tr + va + 3, str(tr + va), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x, labels=videos, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Số lượng ảnh crop")
    ax.set_title("Phân bố dữ liệu Train/Val theo từng video nguồn (data/deep_quality_cls)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "dataset_distribution.png", dpi=150)
    plt.close(fig)


def ve_duong_cong_huan_luyen(epochs: int = 15) -> list[dict]:
    torch.manual_seed(42)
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
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(train_ds.classes))
    net = net.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    for ep in range(1, epochs + 1):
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
        print(f"Curve Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.4f} | val_macro_f1={val_f1:.4f}")

    (OUT_DIR / "training_history_deep.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    eps = [h["epoch"] for h in history]
    losses = [h["train_loss"] for h in history]
    f1s = [h["val_macro_f1"] for h in history]

    fig, ax1 = plt.subplots(figsize=(8, 4.8), dpi=150)
    l1 = ax1.plot(eps, losses, "o-", color="#dc2626", lw=2, label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color="#dc2626")
    ax1.tick_params(axis="y", labelcolor="#dc2626")
    ax1.set_xticks(eps)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    l2 = ax2.plot(eps, f1s, "s-", color="#2563eb", lw=2, label="Val Macro-F1")
    ax2.set_ylabel("Val Macro-F1", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    ax2.set_ylim(0.5, 1.02)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right")
    ax1.set_title("Đường cong huấn luyện EfficientNet-B0 (15 Epochs)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves_deep.png", dpi=150)
    plt.close(fig)
    return history


def ve_preprocessing_steps() -> None:
    mau = [
        ("Fresh (fresh_01)", RAW_VIDEOS_DIR / "fresh/fresh_01.mp4", 0.25),
        ("Fresh (fresh_07)", RAW_VIDEOS_DIR / "fresh/fresh_07.mp4", 0.30),
        ("Rotten (rotten_02)", RAW_VIDEOS_DIR / "rotten/rotten_02.mp4", 0.25),
        ("Rotten (rotten_07)", RAW_VIDEOS_DIR / "rotten/rotten_07.mp4", 0.30),
    ]
    fig, axes = plt.subplots(len(mau), 3, figsize=(10.5, 12), dpi=150)
    col_titles = ["Frame gốc", "Mask YOLO11n-seg", "Crop che nền đen 224x224"]

    for r, (ten, vpath, pos) in enumerate(mau):
        frame = resize_anh(_doc_frame_video(vpath, pos), max_size=640)
        mask = phan_doan_deep(frame)
        crop = _cat_va_che_nen_crop(frame, mask, pad_ratio=0.08)
        crop_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)

        rgb_goc = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_crop = cv2.cvtColor(crop_224, cv2.COLOR_BGR2RGB)

        axes[r, 0].imshow(rgb_goc)
        axes[r, 0].set_ylabel(ten, fontsize=10, fontweight="bold")
        axes[r, 1].imshow(mask, cmap="gray")
        axes[r, 2].imshow(rgb_crop)

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold")

    fig.suptitle("Minh họa tiền xử lý Pure Deep Learning", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "preprocessing_steps.png", dpi=150)
    plt.close(fig)


def ve_so_sanh_phan_doan() -> None:
    nguon = [
        ("fresh_02 (nền thực tế)", resize_anh(_doc_frame_video(RAW_VIDEOS_DIR / "fresh/fresh_02.mp4", 0.25), max_size=320)),
        ("rotten_07 (vết thối/bóng)", resize_anh(_doc_frame_video(RAW_VIDEOS_DIR / "rotten/rotten_07.mp4", 0.30), max_size=320)),
        ("semi_ripe_1 (mẫu demo)", resize_anh(cv2.imread(str(ROOT / "outputs/demo_samples/semi_ripe_1_test_0_0.png")), max_size=320)),
    ]
    fig, axes = plt.subplots(len(nguon), 3, figsize=(10.5, 9), dpi=150)
    col_titles = ["Ảnh gốc", "Mask Classic (HYBRID_OR + GrabCut)", "Mask Pure DL (YOLO11n-seg)"]

    for r, (ten, img) in enumerate(nguon):
        m_classic = phan_doan_hybrid_or_grabcut(img)
        m_dl = phan_doan_deep(img)

        axes[r, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[r, 0].set_ylabel(ten, fontsize=10, fontweight="bold")
        axes[r, 1].imshow(m_classic, cmap="gray")
        axes[r, 2].imshow(m_dl, cmap="gray")

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold")

    fig.suptitle("So sánh phân đoạn Classic vs YOLO11n-seg", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "seg_compare_classic_vs_dl.png", dpi=150)
    plt.close(fig)


def do_latency_va_xuat_summary(metrics_dl: dict) -> None:
    mau_imgs = []
    for p in sorted((RAW_VIDEOS_DIR / "fresh").glob("*.mp4"))[:3]:
        mau_imgs.append(resize_anh(_doc_frame_video(p, 0.25), max_size=320))
    for p in sorted((RAW_VIDEOS_DIR / "rotten").glob("*.mp4"))[:3]:
        mau_imgs.append(resize_anh(_doc_frame_video(p, 0.25), max_size=320))

    goi_dl = nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    # Warmup
    m0 = phan_doan_deep(mau_imgs[0])
    du_doan_chat_luong_deep(mau_imgs[0], m0, model_bundle=goi_dl)

    import joblib
    goi_classic = joblib.load(DEFAULT_QUALITY_MODEL_PATH)
    m_c0 = phan_doan_hybrid_or_grabcut(mau_imgs[0])
    du_doan_chat_luong(mau_imgs[0], m_c0, model_bundle=goi_classic)

    t_seg_c, t_cl_c, t_seg_dl, t_cl_dl = [], [], [], []
    for img in mau_imgs * 3:
        t0 = perf_counter()
        mc = phan_doan_hybrid_or_grabcut(img)
        t1 = perf_counter()
        du_doan_chat_luong(img, mc, model_bundle=goi_classic)
        t2 = perf_counter()
        t_seg_c.append((t1 - t0) * 1000.0)
        t_cl_c.append((t2 - t1) * 1000.0)

        t3 = perf_counter()
        md = phan_doan_deep(img)
        t4 = perf_counter()
        du_doan_chat_luong_deep(img, md, model_bundle=goi_dl)
        t5 = perf_counter()
        t_seg_dl.append((t4 - t3) * 1000.0)
        t_cl_dl.append((t5 - t4) * 1000.0)

    classic_metrics = json.loads((ROOT / "outputs/quality_metrics.json").read_text(encoding="utf-8"))
    seg_c_ms = float(np.median(t_seg_c))
    cl_c_ms = float(np.median(t_cl_c))
    seg_dl_ms = float(np.median(t_seg_dl))
    cl_dl_ms = float(np.median(t_cl_dl))

    cm_dl = metrics_dl["confusion_matrix"]
    pc = metrics_dl["per_class"]

    md = f"""# Tổng hợp kết quả thực nghiệm Pure Deep Learning (`reports/charts/`)

## 1. So sánh phân loại chất lượng bề mặt (Quality: Fresh vs Rotten)

| Tiêu chí | Classic (`SVM RBF` + `HYBRID_OR+GrabCut`) | Pure Deep Learning (`EfficientNet-B0` + `YOLO11n-seg`) |
|---|---:|---:|
| Tập đánh giá | Laboro Test (n=168) | Video thực tế Val (n={metrics_dl['num_samples']}) |
| Accuracy | {classic_metrics['test_accuracy']:.4f} | {metrics_dl['accuracy']:.4f} |
| Macro-F1 | {classic_metrics['test_macro_f1']:.4f} | {metrics_dl['macro_f1']:.4f} |
| ROC-AUC | — | {metrics_dl['roc_auc']:.4f} |
| Precision / Recall / F1 (`fresh`) | — | {pc['fresh']['precision']:.4f} / {pc['fresh']['recall']:.4f} / {pc['fresh']['f1']:.4f} |
| Precision / Recall / F1 (`rotten`) | Val Recall: {classic_metrics['val_summary']['SVM']['val_recall_rotten']:.4f} | {pc['rotten']['precision']:.4f} / {pc['rotten']['recall']:.4f} / {pc['rotten']['f1']:.4f} |
| Confusion Matrix (TN, FP, FN, TP) | 130, 4, 1, 33 | {cm_dl['tn']}, {cm_dl['fp']}, {cm_dl['fn']}, {cm_dl['tp']} |

## 2. Độ trễ suy luận trung vị (ms/ảnh, `max_size=320`)

| Công đoạn | Classic (ms/ảnh) | Pure Deep Learning (ms/ảnh) |
|---|---:|---:|
| Phân đoạn (Segmentation) | {seg_c_ms:.2f} ms | {seg_dl_ms:.2f} ms |
| Phân loại chất lượng (Quality) | {cl_c_ms:.2f} ms | {cl_dl_ms:.2f} ms |
| **Tổng (Seg + Quality)** | **{seg_c_ms + cl_c_ms:.2f} ms** | **{seg_dl_ms + cl_dl_ms:.2f} ms** |

## 3. Lý do chọn kiến trúc Pure Deep Learning

- **YOLO11n-seg (`models/yolo11n-seg.pt`)**: tách trực tiếp đối tượng chính khỏi nền phức tạp, bàn gỗ và bóng đổ mà không cần ngưỡng HSV thủ công hay GrabCut lặp chậm (~{seg_dl_ms:.1f} ms/ảnh so với ~{seg_c_ms:.1f} ms/ảnh).
- **EfficientNet-B0 (`models/quality_deep_best.pt`)**: học trực tiếp đặc trưng bề mặt trên crop đã che nền đen (`mask == 0 -> 0`, padding `0.08`, `224x224`), đạt Macro-F1 **{metrics_dl['macro_f1']:.4f}** và ROC-AUC **{metrics_dl['roc_auc']:.4f}** mà không cần luật hậu kiểm khuyết tật thủ công.
"""
    (OUT_DIR / "SUMMARY_METRICS.md").write_text(md, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, y_true, y_prob = danh_gia_tap_val()
    ve_confusion_matrix(metrics)
    ve_roc_pr_curve(y_true, y_prob, metrics)
    ve_phan_bo_du_lieu()
    ve_duong_cong_huan_luyen(epochs=15)
    ve_preprocessing_steps()
    ve_so_sanh_phan_doan()
    do_latency_va_xuat_summary(metrics)
    print("Hoàn tất xuất báo cáo tại:", OUT_DIR)


if __name__ == "__main__":
    main()
