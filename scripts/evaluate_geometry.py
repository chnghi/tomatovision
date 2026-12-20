from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.geometry import hinh_hoc, ve_hinh_hoc
from backend.vision.preprocess import doc_anh, resize_anh

ROOT = Path(__file__).resolve().parents[1]
SPLITS_CSV = ROOT / "data/splits/laboro_objects.csv"
REPORTS_DIR = ROOT / "reports"


def danh_gia_mask_tong_hop() -> pd.DataFrame:
    """Đánh giá sai số hình học trên mask hình tròn/elip biết trước ở nhiều độ phân giải."""
    rows = []
    for size in [64, 128, 256, 512]:
        r = int(size * 0.32)
        mask_c = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(mask_c, (size // 2, size // 2), r, 255, -1)
        kq_c = hinh_hoc(mask_c)
        gt_area_c = float(np.pi * r * r)
        gt_diam_c = float(2 * r)
        rows.append(
            {
                "experiment": "synthetic_circle",
                "size_px": size,
                "gt_diameter_px": gt_diam_c,
                "measured_diameter_px": kq_c["equivalent_diameter_px"],
                "diameter_rel_err_pct": abs(kq_c["equivalent_diameter_px"] - gt_diam_c)
                / gt_diam_c
                * 100.0,
                "gt_area_px": gt_area_c,
                "measured_area_px": kq_c["area_px"],
                "circularity": kq_c["circularity"],
                "eccentricity": kq_c["eccentricity"],
                "solidity": kq_c["solidity"],
            }
        )

        a, b = int(size * 0.36), int(size * 0.22)
        mask_e = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask_e, (size // 2, size // 2), (a, b), 20, 0, 360, 255, -1)
        kq_e = hinh_hoc(mask_e)
        gt_ecc = float(np.sqrt(1.0 - (b / a) ** 2))
        gt_diam_e = float(2.0 * np.sqrt(a * b))
        rows.append(
            {
                "experiment": "synthetic_ellipse",
                "size_px": size,
                "gt_diameter_px": gt_diam_e,
                "measured_diameter_px": kq_e["equivalent_diameter_px"],
                "diameter_rel_err_pct": abs(kq_e["equivalent_diameter_px"] - gt_diam_e)
                / gt_diam_e
                * 100.0,
                "gt_area_px": float(np.pi * a * b),
                "measured_area_px": kq_e["area_px"],
                "circularity": kq_e["circularity"],
                "eccentricity": kq_e["eccentricity"],
                "solidity": kq_e["solidity"],
                "gt_eccentricity": gt_ecc,
                "eccentricity_abs_err": abs(kq_e["eccentricity"] - gt_ecc),
            }
        )
    return pd.DataFrame(rows)


def danh_gia_laboro_val(max_samples: int = 80) -> tuple[pd.DataFrame, list[tuple[np.ndarray, str]]]:
    """So sánh chỉ số hình học giữa mask chuẩn Polygon và mask phân đoạn tự động trên Laboro Val."""
    if not SPLITS_CSV.exists():
        return pd.DataFrame(), []

    df = pd.read_csv(SPLITS_CSV)
    val_df = df[df["split"] == "val"].copy()

    rows = []
    overlays: list[tuple[np.ndarray, str]] = []
    for _, rec in val_df.iterrows():
        if len(rows) >= max_samples:
            break
        anh_path = ROOT / str(rec["anh"])
        mask_path = ROOT / str(rec["mask"])
        if not anh_path.exists() or not mask_path.exists():
            continue

        img = doc_anh(anh_path)
        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if gt_mask is None or min(img.shape[:2]) < 32:
            continue

        img_rs = resize_anh(img, max_size=320)
        gt_rs = cv2.resize(
            gt_mask,
            (img_rs.shape[1], img_rs.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        auto_mask = phan_doan_hybrid_or_grabcut(img_rs)

        kq_gt = hinh_hoc(gt_rs)
        kq_auto = hinh_hoc(auto_mask)
        if not kq_gt["valid"]:
            continue

        row = {
            "id_anh": rec["id_anh"],
            "nhan": rec["nhan"],
            "gt_diameter_px": kq_gt["equivalent_diameter_px"],
            "gt_circularity": kq_gt["circularity"],
            "gt_solidity": kq_gt["solidity"],
            "gt_eccentricity": kq_gt["eccentricity"],
            "auto_valid": kq_auto["valid"],
            "auto_diameter_px": kq_auto["equivalent_diameter_px"],
            "auto_circularity": kq_auto["circularity"],
            "auto_solidity": kq_auto["solidity"],
            "auto_eccentricity": kq_auto["eccentricity"],
        }
        if kq_auto["valid"]:
            row["diam_abs_err_px"] = abs(
                kq_auto["equivalent_diameter_px"] - kq_gt["equivalent_diameter_px"]
            )
            row["diam_rel_err_pct"] = (
                row["diam_abs_err_px"] / kq_gt["equivalent_diameter_px"] * 100.0
            )
            row["circ_abs_err"] = abs(kq_auto["circularity"] - kq_gt["circularity"])
            row["sol_abs_err"] = abs(kq_auto["solidity"] - kq_gt["solidity"])
        rows.append(row)

        if len(overlays) < 6 and kq_auto["valid"]:
            vis = ve_hinh_hoc(img_rs, auto_mask, kq_auto)
            overlays.append((vis, f"{rec['nhan']} | {kq_auto['shape_label']}"))

    return pd.DataFrame(rows), overlays


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df_syn = danh_gia_mask_tong_hop()
    df_syn.to_csv(REPORTS_DIR / "geometry_metrics.csv", index=False)

    df_val, overlays = danh_gia_laboro_val(max_samples=80)
    if not df_val.empty:
        df_val.to_csv(REPORTS_DIR / "geometry_laboro_val.csv", index=False)

    if overlays:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        for ax, (bgr, title) in zip(axes.flat, overlays):
            ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        for ax in axes.flat[len(overlays) :]:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(REPORTS_DIR / "geometry_overlay.png", dpi=150)
        plt.close(fig)

    lines = [
        "# Báo cáo thực nghiệm Hình học 2D (TV-04)",
        "",
        "## 1. Kiểm chứng trên mask hình học chuẩn và độ nhạy theo độ phân giải (resize)",
        "",
        df_syn.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]

    if not df_val.empty:
        valid_auto = df_val[df_val["auto_valid"] == True]  # noqa: E712
        lines.extend(
            [
                "## 2. So sánh trên tập Validation Laboro (ROI chuẩn vs phân đoạn tự động)",
                "",
                f"- Số mẫu đánh giá: {len(df_val)} (hợp lệ phân đoạn tự động: {len(valid_auto)}/{len(df_val)})",
                f"- Sai số đường kính tương đương trung bình (MAE): {valid_auto['diam_abs_err_px'].mean():.2f} px ({valid_auto['diam_rel_err_pct'].mean():.2f}%)",
                f"- Sai số Circularity trung bình (MAE): {valid_auto['circ_abs_err'].mean():.3f}",
                f"- Sai số Solidity trung bình (MAE): {valid_auto['sol_abs_err'].mean():.3f}",
                "",
                "Lưu ý: Kết quả đo trên hình chiếu 2D; không quy đổi sang cm nếu chưa có vật chuẩn hiệu chuẩn `px_per_cm`.",
            ]
        )

    (REPORTS_DIR / "geometry_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved geometry reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
