"""Thử nghiệm giảm báo giả (cuống xanh và vùng chói) cho TV-07 trên tập Validation Quality (166 ảnh)."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from backend.vision.defects import vung_nghi_loi
from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.preprocess import resize_anh

GOC = Path(__file__).resolve().parents[1]


def loc_cuong_va_choi(
    anh: np.ndarray,
    mask_qua: np.ndarray,
    mask_loi: np.ndarray,
    bo_xanh: bool = False,
    s_choi: int = 45,
    v_choi: int = 225,
) -> float:
    hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    choi = (hsv[:, :, 1] <= s_choi) & (hsv[:, :, 2] >= v_choi)
    m = (mask_loi > 0) & (~choi)
    if bo_xanh:
        # Loại vùng xanh lục (thường là cuống/đài cà chua) khỏi vùng nghi ngờ lỗi
        xanh_cuong = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 40)
        m = m & (~xanh_cuong)
    fg = int(np.count_nonzero(mask_qua))
    return 100.0 * float(np.count_nonzero(m)) / max(1, fg)


def main() -> None:
    with (GOC / "data/splits/quality_split.csv").open(encoding="utf-8-sig") as f:
        ds = [r for r in csv.DictReader(f) if r["split"].strip().lower() == "val"]

    cac_cach = {
        "BASE (S<=45, V>=225)": dict(bo_xanh=False, s_choi=45, v_choi=225),
        "glare_rong (S<=60, V>=210)": dict(bo_xanh=False, s_choi=60, v_choi=210),
        "bo_cuong_xanh": dict(bo_xanh=True, s_choi=45, v_choi=225),
        "glare_rong + bo_cuong_xanh": dict(bo_xanh=True, s_choi=60, v_choi=210),
    }
    kq: dict[str, dict[str, list[float]]] = {
        k: {"FRESH": [], "ROTTEN": []} for k in cac_cach
    }

    for r in ds:
        anh = resize_anh(cv2.imread(str(GOC / "data/raw" / r["duong_dan"])), max_size=320)
        mask_qua = phan_doan_hybrid_or_grabcut(anh)
        if np.count_nonzero(mask_qua) < 25:
            continue
        loi = vung_nghi_loi(anh, mask_qua)["mask_loi"]
        nhan = r["nhan"].strip().upper()
        for ten, tham_so in cac_cach.items():
            kq[ten][nhan].append(loc_cuong_va_choi(anh, mask_qua, loi, **tham_so))

    dong = [
        "# Thử giảm báo giả vùng nghi ngờ khuyết tật (Validation Quality)",
        "",
        "| Cấu hình | Trung vị Fresh | Trung vị Rotten | Chênh lệch (R − F) | Fresh max | Rotten min |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ten in cac_cach:
        f_vals = np.array(kq[ten]["FRESH"])
        r_vals = np.array(kq[ten]["ROTTEN"])
        fm, rm = float(np.median(f_vals)), float(np.median(r_vals))
        dong.append(
            f"| {ten} | {fm:.2f}% | {rm:.2f}% | {rm - fm:.2f}% | {f_vals.max():.2f}% | {r_vals.min():.2f}% |"
        )
    text = "\n".join(dong) + "\n"
    (GOC / "reports/defects_tuning_val.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
