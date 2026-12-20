from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from backend.vision.defects import phat_hien_khuyet_tat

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
    ckpt = torch.load(p, map_location=thiet_bi, weights_only=True)
    net = tao_backbone_chat_luong(num_classes=2, pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(thiet_bi)
    net.eval()

    goi = {
        "net": net,
        "device": thiet_bi,
        "classes": ckpt.get("classes", DEEP_QUALITY_CLASSES),
    }
    _CACHE_DEEP_QUALITY[key] = goi
    return goi


def du_doan_chat_luong_deep(
    img: np.ndarray,
    mask: np.ndarray,
    model_bundle: dict[str, Any] | None = None,
    nguong_tin_cay: float = 0.55,
    kq_khuyet_tat: dict[str, object] | None = None,
) -> dict[str, object]:
    if int(np.count_nonzero(mask)) < 25:
        return {
            "nhan": "UNCERTAIN",
            "nhan_goc": "UNCERTAIN",
            "do_tin_cay": 0.0,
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
    ds_lop: list[str] = list(goi["classes"])

    anh_tach = cv2.bitwise_and(img, img, mask=mask)
    rgb = cv2.cvtColor(anh_tach, cv2.COLOR_BGR2RGB)
    x = _CHUAN_HOA(rgb).unsqueeze(0).to(thiet_bi)

    with torch.no_grad():
        logits = net(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    xac_suat = {ds_lop[i]: float(probs[i]) for i in range(len(ds_lop))}
    p_rotten = float(xac_suat.get("Rotten", 0.0))
    idx_max = int(np.argmax(probs))
    nhan_goc = ds_lop[idx_max]
    do_tin_cay = float(probs[idx_max])

    ly_do = None
    if do_tin_cay < nguong_tin_cay:
        ly_do = f"Độ tin cậy thấp ({do_tin_cay:.2f} < {nguong_tin_cay:.2f})"

    nhan_cuoi = "UNCERTAIN" if ly_do else nhan_goc
    nguon_quyet_dinh = "deep_model"

    kt = kq_khuyet_tat if kq_khuyet_tat is not None else phat_hien_khuyet_tat(img, mask)
    ty_le_kt = float(kt.get("ty_le_pct", 0.0))
    ty_le_den = float(kt.get("ty_le_tham_den_pct", 0.0))
    if nhan_cuoi in ("Fresh", "UNCERTAIN") and (
        p_rotten >= 0.40
        or (p_rotten >= 0.20 and ty_le_den >= 0.8)
        or (ty_le_den >= 4.0 and p_rotten >= 0.15)
    ):
        nhan_cuoi = "Rotten"
        do_tin_cay = max(0.65, min(0.95, 0.55 + p_rotten * 0.4 + ty_le_kt / 40.0))
        ly_do = "Kết hợp AI và khuyết tật bề mặt"
        nguon_quyet_dinh = "defect_fusion"
    elif (
        nhan_cuoi == "Rotten"
        and ty_le_kt < 3.0
        and ty_le_den < 1.0
        and do_tin_cay < 0.80
    ):
        nhan_cuoi = "Fresh"
        do_tin_cay = max(0.65, 1.0 - do_tin_cay)
        ly_do = "Khuyết tật nhỏ, có thể do bóng đổ"
        nguon_quyet_dinh = "defect_fusion"

    return {
        "nhan": nhan_cuoi,
        "nhan_goc": nhan_goc,
        "do_tin_cay": round(do_tin_cay, 4),
        "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
        "ly_do": ly_do,
        "nguon_quyet_dinh": nguon_quyet_dinh,
    }
