from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

DEFAULT_DEEP_QUALITY_PATH = (
    Path(__file__).resolve().parents[2] / "models/quality_deep_best.pt"
)
DEEP_QUALITY_CLASSES = ["Fresh", "Rotten"]

_CHUAN_HOA = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

_CACHE_DEEP_QUALITY: dict[str, Any] = {}


def tao_backbone_chat_luong(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    net = models.efficientnet_b0(weights=weights)
    in_features = net.classifier[1].in_features
    net.classifier[1] = nn.Linear(in_features, num_classes)
    return net


def nap_mo_hinh_chat_luong_deep(
    model_path: str | Path = DEFAULT_DEEP_QUALITY_PATH,
) -> dict[str, Any]:
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Thiếu model chất lượng V2: {p}")

    key = str(p.resolve())
    if key in _CACHE_DEEP_QUALITY:
        return _CACHE_DEEP_QUALITY[key]

    thiet_bi = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(p, map_location=thiet_bi, weights_only=False)
    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if state_dict is None:
        raise KeyError("Checkpoint thiếu model_state_dict/state_dict")

    ds_lop_raw = ckpt.get("classes", DEEP_QUALITY_CLASSES)
    ds_lop = [_chuan_hoa_ten_lop(str(c)) for c in ds_lop_raw]

    net = tao_backbone_chat_luong(num_classes=len(ds_lop), pretrained=False)
    net.load_state_dict(state_dict)
    net.to(thiet_bi)
    net.eval()

    goi = {
        "net": net,
        "device": thiet_bi,
        "classes": ds_lop,
    }
    _CACHE_DEEP_QUALITY[key] = goi
    return goi


def _chuan_hoa_ten_lop(ten: str) -> str:
    t = ten.strip().lower()
    if t == "fresh":
        return "Fresh"
    if t == "rotten":
        return "Rotten"
    return ten.strip()


def _cat_va_che_nen_crop(
    img: np.ndarray, mask: np.ndarray, pad_ratio: float = 0.08
) -> np.ndarray:
    cao, rong = img.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return img

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))

    x1p = max(0, x1 - pad_x)
    y1p = max(0, y1 - pad_y)
    x2p = min(rong, x2 + 1 + pad_x)
    y2p = min(cao, y2 + 1 + pad_y)

    anh_che = np.where(mask[:, :, None] > 0, img, 0).astype(np.uint8)
    return anh_che[y1p:y2p, x1p:x2p]


def du_doan_chat_luong_deep(
    img: np.ndarray,
    mask: np.ndarray,
    model_bundle: dict[str, Any] | None = None,
    nguong_tin_cay: float = 0.55,
    kq_khuyet_tat: dict[str, object] | None = None,
) -> dict[str, object]:
    _ = (nguong_tin_cay, kq_khuyet_tat)
    if int(np.count_nonzero(mask)) < 25:
        return {
            "nhan": "UNCERTAIN",
            "nhan_goc": "UNCERTAIN",
            "do_tin_cay": 0.0,
            "p_rotten": 0.0,
            "xac_suat": {"Fresh": 0.0, "Rotten": 0.0},
            "ly_do": "Vùng trái quá nhỏ",
            "nguon_quyet_dinh": "deep_model",
        }

    goi = (
        model_bundle
        if model_bundle is not None
        else nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    )
    net = goi["net"]
    thiet_bi = goi["device"]
    ds_lop: list[str] = [_chuan_hoa_ten_lop(str(c)) for c in goi["classes"]]

    crop = _cat_va_che_nen_crop(img, mask, pad_ratio=0.08)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = _CHUAN_HOA(rgb).unsqueeze(0).to(thiet_bi)

    with torch.no_grad():
        logits = net(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    xac_suat = {ds_lop[i]: float(probs[i]) for i in range(len(ds_lop))}
    p_rotten = float(xac_suat.get("Rotten", 0.0))
    idx_max = int(np.argmax(probs))
    nhan_goc = ds_lop[idx_max]
    do_tin_cay = float(probs[idx_max])

    return {
        "nhan": nhan_goc,
        "nhan_goc": nhan_goc,
        "do_tin_cay": round(do_tin_cay, 4),
        "p_rotten": round(p_rotten, 4),
        "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
        "ly_do": None,
        "nguon_quyet_dinh": "deep_model",
    }
