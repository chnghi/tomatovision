from __future__ import annotations

from pathlib import Path
import threading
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
_DEEP_QUALITY_LOCK = threading.Lock()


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
        raise FileNotFoundError(f"Thiếu model chất lượng: {p}")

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

    with _DEEP_QUALITY_LOCK:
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


def du_doan_chat_luong_deep_batch(
    img: np.ndarray,
    masks: list[np.ndarray],
    model_bundle: dict[str, Any] | None = None,
) -> list[dict[str, object]]:
    if not masks:
        return []

    goi = (
        model_bundle
        if model_bundle is not None
        else nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    )
    net = goi["net"]
    thiet_bi = goi["device"]
    ds_lop: list[str] = [_chuan_hoa_ten_lop(str(c)) for c in goi["classes"]]

    ket_qua: list[dict[str, object] | None] = [None] * len(masks)
    tensors: list[torch.Tensor] = []
    valid_indices: list[int] = []

    for i, mask in enumerate(masks):
        if int(np.count_nonzero(mask)) < 25:
            ket_qua[i] = {
                "nhan": "UNCERTAIN",
                "nhan_goc": "UNCERTAIN",
                "do_tin_cay": 0.0,
                "p_rotten": 0.0,
                "xac_suat": {"Fresh": 0.0, "Rotten": 0.0},
                "ly_do": "Vùng trái quá nhỏ",
                "nguon_quyet_dinh": "deep_model",
            }
            continue
        crop = _cat_va_che_nen_crop(img, mask, pad_ratio=0.08)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensors.append(_CHUAN_HOA(rgb))
        valid_indices.append(i)

    if tensors:
        batch = torch.stack(tensors, dim=0).to(thiet_bi)
        with _DEEP_QUALITY_LOCK:
            with torch.no_grad():
                logits = net(batch)
                probs_all = torch.softmax(logits, dim=1).cpu().numpy()

        for pos, idx_orig in enumerate(valid_indices):
            probs = probs_all[pos]
            xac_suat = {ds_lop[j]: float(probs[j]) for j in range(len(ds_lop))}
            p_rotten = float(xac_suat.get("Rotten", 0.0))
            idx_max = int(np.argmax(probs))
            ket_qua[idx_orig] = {
                "nhan": ds_lop[idx_max],
                "nhan_goc": ds_lop[idx_max],
                "do_tin_cay": round(float(probs[idx_max]), 4),
                "p_rotten": round(p_rotten, 4),
                "xac_suat": {k: round(v, 4) for k, v in xac_suat.items()},
                "ly_do": None,
                "nguon_quyet_dinh": "deep_model",
            }

    return [item for item in ket_qua if item is not None]


def tao_gradcam_rotten(
    img: np.ndarray,
    mask: np.ndarray,
    model_bundle: dict[str, Any] | None = None,
    pad_ratio: float = 0.08,
) -> np.ndarray:
    crop = _cat_va_che_nen_crop(img, mask, pad_ratio=pad_ratio)
    if crop.size == 0 or int(np.count_nonzero(mask)) < 25:
        return crop

    goi = (
        model_bundle
        if model_bundle is not None
        else nap_mo_hinh_chat_luong_deep(DEFAULT_DEEP_QUALITY_PATH)
    )
    net = goi["net"]
    thiet_bi = goi["device"]
    ds_lop: list[str] = [_chuan_hoa_ten_lop(str(c)) for c in goi["classes"]]
    idx_rotten = ds_lop.index("Rotten") if "Rotten" in ds_lop else min(1, len(ds_lop) - 1)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = _CHUAN_HOA(rgb).unsqueeze(0).to(thiet_bi).requires_grad_(True)

    acts: list[torch.Tensor] = []

    def _luu_act(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        out.retain_grad()
        acts.append(out)

    with _DEEP_QUALITY_LOCK:
        handle = net.features[-1].register_forward_hook(_luu_act)
        try:
            with torch.enable_grad():
                net.zero_grad(set_to_none=True)
                logits = net(x)
                logits[0, idx_rotten].backward()
            if not acts or acts[0].grad is None:
                return crop
            act = acts[0].detach()
            grad = acts[0].grad.detach()
        finally:
            handle.remove()
            net.zero_grad(set_to_none=True)

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1)).squeeze(0).cpu().numpy()
    cam_max = float(cam.max()) if cam.size else 0.0
    if cam_max <= 1e-8:
        return crop

    cam_norm = np.uint8(np.clip((cam / cam_max) * 255.0, 0, 255))
    cam_resized = cv2.resize(
        cam_norm, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR
    )
    heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(crop, 0.55, heatmap, 0.45, 0)
    fg = np.any(crop > 0, axis=2, keepdims=True)
    return np.where(fg, blended, crop).astype(np.uint8)
