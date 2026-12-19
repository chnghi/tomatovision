from __future__ import annotations

import json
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
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from backend.vision.deep_quality import (
    DEEP_QUALITY_CLASSES,
    DEFAULT_DEEP_QUALITY_PATH,
    tao_backbone_chat_luong,
)
from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.preprocess import doc_anh, resize_anh

RANDOM_STATE = 42
NHAN_MAP = {"fresh": 0, "rotten": 1}


class TapChatLuong(Dataset):
    def __init__(self, ds: pd.DataFrame, goc: Path, tfm: transforms.Compose) -> None:
        self.mau_anh: list[np.ndarray] = []
        self.nhan: list[int] = []
        self.tfm = tfm

        for mau in ds.itertuples(index=False):
            anh = resize_anh(doc_anh(goc / "data/raw" / mau.duong_dan), max_size=320)
            mask = phan_doan_hybrid_or_grabcut(anh)
            anh_tach = cv2.bitwise_and(anh, anh, mask=mask)
            rgb = cv2.cvtColor(anh_tach, cv2.COLOR_BGR2RGB)
            self.mau_anh.append(rgb)
            self.nhan.append(NHAN_MAP[str(mau.nhan).lower()])

    def __len__(self) -> int:
        return len(self.mau_anh)

    def __getitem__(self, i: int):
        return self.tfm(self.mau_anh[i]), self.nhan[i]


def danh_gia(net: nn.Module, loader: DataLoader, thiet_bi: torch.device):
    net.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = net(x.to(thiet_bi))
            pred = logits.argmax(dim=1).cpu().numpy()
            y_true.extend(y.numpy().tolist())
            y_pred.extend(pred.tolist())
    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    mf1 = float(f1_score(y_t, y_p, labels=[0, 1], average="macro", zero_division=0))
    rep = classification_report(
        y_t, y_p, labels=[0, 1], target_names=DEEP_QUALITY_CLASSES, output_dict=True, zero_division=0
    )
    return {
        "y_true": y_t,
        "y_pred": y_p,
        "accuracy": float(accuracy_score(y_t, y_p)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "macro_f1": mf1,
        "recall_rotten": float(rep["Rotten"]["recall"]),
        "cm": confusion_matrix(y_t, y_p, labels=[0, 1]),
    }


def main() -> None:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    goc = Path(__file__).resolve().parents[1]
    ds = pd.read_csv(goc / "data/splits/quality_split.csv")

    tfm_train = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tfm_eval = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    print("Đang chuẩn bị dữ liệu (mask HYBRID_OR_GC)...")
    t0 = perf_counter()
    tap_train = TapChatLuong(ds[ds["split"] == "train"], goc, tfm_train)
    tap_val = TapChatLuong(ds[ds["split"] == "val"], goc, tfm_eval)
    tap_test = TapChatLuong(ds[ds["split"] == "test"], goc, tfm_eval)
    print(f"Chuẩn bị xong sau {perf_counter() - t0:.1f}s")

    dl_train = DataLoader(tap_train, batch_size=32, shuffle=True)
    dl_val = DataLoader(tap_val, batch_size=32, shuffle=False)
    dl_test = DataLoader(tap_test, batch_size=32, shuffle=False)

    thiet_bi = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Huấn luyện EfficientNet-B0 trên: {thiet_bi}")

    net = tao_backbone_chat_luong(num_classes=2, pretrained=True).to(thiet_bi)
    dem_lop = np.bincount(tap_train.nhan, minlength=2)
    trong_so = torch.tensor(
        len(tap_train) / (2.0 * dem_lop), dtype=torch.float32, device=thiet_bi
    )
    ham_mat_mat = nn.CrossEntropyLoss(weight=trong_so)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    so_epoch = 12
    lich = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=so_epoch)

    diem_tot = -1.0
    state_tot = None
    val_tot = {}

    for ep in range(1, so_epoch + 1):
        net.train()
        tong_loss = 0.0
        for x, y in dl_train:
            opt.zero_grad()
            loss = ham_mat_mat(net(x.to(thiet_bi)), y.to(thiet_bi))
            loss.backward()
            opt.step()
            tong_loss += float(loss.item()) * len(y)
        lich.step()

        kq_val = danh_gia(net, dl_val, thiet_bi)
        diem = kq_val["macro_f1"] + 0.35 * kq_val["recall_rotten"]
        print(
            f"Epoch {ep:02d}/{so_epoch} | loss={tong_loss/len(tap_train):.4f} | "
            f"Val MacroF1={kq_val['macro_f1']:.4f} | Recall_Rotten={kq_val['recall_rotten']:.4f}"
        )
        if diem > diem_tot:
            diem_tot = diem
            state_tot = {k: v.cpu() for k, v in net.state_dict().items()}
            val_tot = kq_val

    assert state_tot is not None
    net.load_state_dict({k: v.to(thiet_bi) for k, v in state_tot.items()})
    kq_test = danh_gia(net, dl_test, thiet_bi)

    print("\n=== Kết quả Deep Quality (Test Set, N=168) ===")
    print(
        f"Test Accuracy={kq_test['accuracy']:.4f}, "
        f"BalancedAcc={kq_test['balanced_accuracy']:.4f}, "
        f"MacroF1={kq_test['macro_f1']:.4f}, "
        f"Recall_Rotten={kq_test['recall_rotten']:.4f}"
    )
    print("Confusion Matrix [Fresh, Rotten]:")
    print(kq_test["cm"])

    DEFAULT_DEEP_QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state_tot,
            "classes": DEEP_QUALITY_CLASSES,
            "backbone": "efficientnet_b0",
            "val_macro_f1": val_tot["macro_f1"],
            "val_recall_rotten": val_tot["recall_rotten"],
            "test_accuracy": kq_test["accuracy"],
            "test_macro_f1": kq_test["macro_f1"],
        },
        DEFAULT_DEEP_QUALITY_PATH,
    )
    print(f"Đã lưu trọng số tại {DEFAULT_DEEP_QUALITY_PATH}")

    (goc / "outputs/quality_deep_metrics.json").write_text(
        json.dumps(
            {
                "backbone": "efficientnet_b0",
                "val_macro_f1": round(val_tot["macro_f1"], 4),
                "val_recall_rotten": round(val_tot["recall_rotten"], 4),
                "test_accuracy": round(kq_test["accuracy"], 4),
                "test_balanced_accuracy": round(kq_test["balanced_accuracy"], 4),
                "test_macro_f1": round(kq_test["macro_f1"], 4),
                "test_recall_rotten": round(kq_test["recall_rotten"], 4),
                "test_confusion_matrix": kq_test["cm"].tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
