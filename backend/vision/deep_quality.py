from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
) -> dict[str, object]:
    if int(np.count_nonzero(mask)) < 25:
        return {
            "nhan": "UNCERTAIN",
            "nhan_goc": "UNCERTAIN",
            "do_tin_cay": 0.0,
            "xac_suat": {"Fresh": 0.0, "Rotten": 0.0},
            "ly_do": "Vùng trái quá nhỏ",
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
    idx_max = int(np.argmax(probs))
    nhan_goc = ds_lop[idx_max]
    do_tin_cay = float(probs[idx_max])

    ly_do = None
    if do_tin_cay < nguong_tin_cay:
        ly_do = f"Độ tin cậy thấp ({do_tin_cay:.2f} < {nguong_tin_cay:.2f})"

    return {
        "nhan": "UNCERTAIN" if ly_do else nhan_goc,
        "nhan_goc": nhan_goc,
        "do_tin_cay": round(do_tin_cay, 4),
        "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
        "ly_do": ly_do,
    }


def tao_gradcam_chat_luong(
    img: np.ndarray,
    mask: np.ndarray,
    model_bundle: dict[str, Any] | None = None,
) -> np.ndarray:
    if int(np.count_nonzero(mask)) < 25:
        return img.copy()

    goi = (
        model_bundle
        if model_bundle is not None
        else nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    )
    net = goi["net"]
    thiet_bi = goi["device"]

    anh_tach = cv2.bitwise_and(img, img, mask=mask)
    rgb = cv2.cvtColor(anh_tach, cv2.COLOR_BGR2RGB)
    x = _CHUAN_HOA(rgb).unsqueeze(0).to(thiet_bi)

    act_store: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        out.retain_grad()
        act_store.append(out)

    handle = net.features[-1].register_forward_hook(_hook)
    try:
        net.zero_grad(set_to_none=True)
        logits = net(x)
        idx_max = int(logits.argmax(dim=1).item())
        logits[0, idx_max].backward()

        act = act_store[0]
        grad = act.grad
        if grad is None:
            return img.copy()

        trong_so = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((trong_so * act).sum(dim=1, keepdim=True))
        cam_np = cam.squeeze().detach().cpu().numpy()
    finally:
        handle.remove()
        net.zero_grad(set_to_none=True)

    cao, rong = img.shape[:2]
    cam_rs = cv2.resize(cam_np, (rong, cao), interpolation=cv2.INTER_LINEAR)
    cam_rs[mask == 0] = 0.0
    max_v = float(cam_rs.max())
    if max_v > 1e-8:
        cam_rs = cam_rs / max_v

    jet = cv2.applyColorMap(np.uint8(255 * cam_rs), cv2.COLORMAP_JET)
    chong = cv2.addWeighted(img, 0.55, jet, 0.45, 0)
    kq = img.copy()
    fg = mask > 0
    kq[fg] = chong[fg]
    return kq
