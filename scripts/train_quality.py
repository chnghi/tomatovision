"""Script huấn luyện và đánh giá mô hình SVM phân loại chất lượng bề mặt (TV-08)
kèm xuất minh họa khoanh vùng nghi ngờ khuyết tật (TV-07).

Giao thức thực nghiệm nghiêm ngặt (theo tasks/plan.md & tasks/todo.md):
- Sử dụng đúng file chia dữ liệu cố định `data/splits/quality_split.csv`
  (756 Train, 166 Validation, 168 Test), KHÔNG tự chia lại dữ liệu.
- So sánh có kiểm soát trên tập Validation:
  1. Chỉ đặc trưng màu (COLOR_QUALITY_COLUMNS)
  2. Màu + Kết cấu GLCM/LBP/Độ nhám (COLOR + TEXTURE)
  3. Màu + Kết cấu + Vùng nghi ngờ (COLOR + TEXTURE + DEFECT)
  với hai nhân SVM (Linear, RBF), các giá trị C và class_weight (None, balanced).
- Khóa cấu hình tốt nhất chỉ dựa trên Validation (macro-F1, ưu tiên Recall Rotten khi hòa).
- Chỉ chạy đánh giá MỘT LẦN trên tập Test sau khi khóa mô hình.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.vision.defects import vung_nghi_loi
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.quality import (
    COLOR_QUALITY_COLUMNS,
    QUALITY_FEATURE_COLUMNS,
    TEXTURE_QUALITY_COLUMNS,
    dac_trung_be_mat,
    tach_mask_chat_luong,
)

matplotlib.use("Agg")

GOC = Path(__file__).resolve().parents[1]
SPLIT_CSV = GOC / "data/splits/quality_split.csv"
RAW_DIR = GOC / "data/raw"
MODEL_OUT = GOC / "models/quality.joblib"
REPORTS_DIR = GOC / "reports"

RANDOM_STATE = 42
MAX_SIZE = 320
# Mặc định giữ mask LAB của mô hình đã chốt; đặt TV_QUALITY_SEG=hybrid_grabcut để huấn luyện theo mask của pipeline.
SEGMENTATION_METHOD = os.environ.get("TV_QUALITY_SEG", "lab")
CLASSES = ["FRESH", "ROTTEN"]

NHOM_DAC_TRUNG: dict[str, list[str]] = {
    "color_only": list(COLOR_QUALITY_COLUMNS),
    "color_texture": list(COLOR_QUALITY_COLUMNS) + list(TEXTURE_QUALITY_COLUMNS),
    "color_texture_defect": list(QUALITY_FEATURE_COLUMNS),
}

TEN_NHOM_VI: dict[str, str] = {
    "color_only": "Chỉ màu (HSV/Lab)",
    "color_texture": "Màu + Kết cấu (GLCM/LBP/Độ nhám)",
    "color_texture_defect": "Màu + Kết cấu + Vùng nghi ngờ",
}


def doc_danh_sach_split() -> list[dict[str, str]]:
    """Đọc và kiểm tra định dạng tệp quality_split.csv."""
    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy {SPLIT_CSV}")

    with SPLIT_CSV.open(encoding="utf-8-sig") as f:
        dong = list(csv.DictReader(f))

    cot_bat_buoc = {"duong_dan", "nhan", "group_id", "split"}
    if not dong or not cot_bat_buoc.issubset(dong[0].keys()):
        raise ValueError("Định dạng quality_split.csv không hợp lệ")

    return dong


def trich_toan_bo_dac_trung(
    ds_mau: list[dict[str, str]],
) -> tuple[pd.DataFrame, float]:
    """Trích đặc trưng cho toàn bộ ảnh trong quality_split.csv với ROI nhất quán."""
    ban_ghi: list[dict[str, Any]] = []
    tong_tg_ms = 0.0

    for idx, mau in enumerate(ds_mau, start=1):
        duong_dan = RAW_DIR / mau["duong_dan"]
        t0 = perf_counter()
        anh = resize_anh(doc_anh(duong_dan), max_size=MAX_SIZE)
        mask = tach_mask_chat_luong(anh, phuong_phap=SEGMENTATION_METHOD)

        # Dự phòng nếu mask Lab quá nhỏ
        if np.count_nonzero(mask) < 25:
            mask = tach_mask_chat_luong(anh, phuong_phap="hybrid_grabcut")

        kq_loi = vung_nghi_loi(anh, mask)
        dt = dac_trung_be_mat(anh, mask, ket_qua_loi=kq_loi)
        tong_tg_ms += (perf_counter() - t0) * 1000.0

        dong_moi: dict[str, Any] = {
            "duong_dan": mau["duong_dan"],
            "label": mau["nhan"].strip().upper(),
            "group_id": mau["group_id"],
            "split": mau["split"].strip().lower(),
            "mask_px": int(np.count_nonzero(mask)),
            "defect_ratio_pct": float(kq_loi["ty_le_loi"] or 0.0),
        }
        dong_moi.update(dt)
        ban_ghi.append(dong_moi)

        if idx % 200 == 0 or idx == len(ds_mau):
            print(f"  Đã trích đặc trưng {idx}/{len(ds_mau)} ảnh...")

    tg_tb_ms = tong_tg_ms / max(1, len(ds_mau))
    return pd.DataFrame(ban_ghi), tg_tb_ms


def danh_gia_du_doan(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Tính đầy đủ các chỉ số đánh giá cho bài toán Fresh / Rotten."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    prec_tung_lop = precision_score(
        y_true, y_pred, labels=CLASSES, average=None, zero_division=0
    )
    rec_tung_lop = recall_score(
        y_true, y_pred, labels=CLASSES, average=None, zero_division=0
    )
    f1_tung_lop = f1_score(
        y_true, y_pred, labels=CLASSES, average=None, zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
        ),
        "precision_fresh": float(prec_tung_lop[0]),
        "recall_fresh": float(rec_tung_lop[0]),
        "f1_fresh": float(f1_tung_lop[0]),
        "precision_rotten": float(prec_tung_lop[1]),
        "recall_rotten": float(rec_tung_lop[1]),
        "f1_rotten": float(f1_tung_lop[1]),
        "confusion_matrix": cm.tolist(),
    }


def tao_pipeline_svm(kernel: str, c_val: float, class_weight: str | None) -> Pipeline:
    """Xây dựng Pipeline(StandardScaler, CalibratedClassifierCV(SVC))."""
    svc = SVC(
        kernel=kernel,
        C=c_val,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(svc, cv=3, ensemble=False)),
        ]
    )


def ve_confusion_matrix(cm: list[list[int]], duong_dan_luu: Path) -> None:
    """Vẽ và lưu biểu đồ Confusion Matrix trên tập Test."""
    mang = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(mang, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fresh", "Rotten"])
    ax.set_yticklabels(["Fresh", "Rotten"])
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title("Confusion Matrix – Phân loại chất lượng (Test)")

    nguong_mau = mang.max() / 2.0
    for i in range(2):
        for j in range(2):
            mau_chu = "white" if mang[i, j] > nguong_mau else "black"
            ax.text(j, i, str(mang[i, j]), ha="center", va="center", color=mau_chu, fontsize=13)

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=150)
    plt.close(fig)


def ve_so_sanh_nhom_dac_trung(
    ket_qua_nhom: dict[str, dict[str, Any]], duong_dan_luu: Path
) -> None:
    """Vẽ biểu đồ so sánh Validation macro-F1 và Recall Rotten giữa các nhóm đặc trưng."""
    nhom = list(ket_qua_nhom.keys())
    nhan_x = [TEN_NHOM_VI[k] for k in nhom]
    acc = [ket_qua_nhom[k]["val_metrics"]["accuracy"] * 100 for k in nhom]
    mf1 = [ket_qua_nhom[k]["val_metrics"]["macro_f1"] * 100 for k in nhom]
    rec_r = [ket_qua_nhom[k]["val_metrics"]["recall_rotten"] * 100 for k in nhom]

    x = np.arange(len(nhom))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    b1 = ax.bar(x - w, acc, width=w, label="Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x, mf1, width=w, label="Macro-F1 (%)", color="#16a34a")
    b3 = ax.bar(x + w, rec_r, width=w, label="Recall Rotten (%)", color="#dc2626")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(nhan_x, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("So sánh nhóm đặc trưng trên Validation (SVM tốt nhất mỗi nhóm)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=150)
    plt.close(fig)


def tao_minh_hoa_vung_loi(df_val: pd.DataFrame, duong_dan_luu: Path) -> list[dict[str, Any]]:
    """Xuất lưới ảnh minh họa TV-07 trên tập Validation (Fresh sạch, Fresh dễ nhầm, Rotten rõ, Rotten khó)."""
    fresh_val = df_val[df_val["label"] == "FRESH"].sort_values("defect_ratio_pct")
    rotten_val = df_val[df_val["label"] == "ROTTEN"].sort_values("defect_ratio_pct")

    mau_chon = [
        ("Fresh – bề mặt sạch", fresh_val.iloc[0]),
        ("Fresh – có vùng nghi ngờ (dễ nhầm bóng/cuống)", fresh_val.iloc[-1]),
        ("Rotten – phát hiện vùng bất thường rõ", rotten_val.iloc[-1]),
        ("Rotten – tỷ lệ khoanh thấp (trường hợp khó)", rotten_val.iloc[0]),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(10.5, 12))
    thong_tin: list[dict[str, Any]] = []

    for row_idx, (tieu_de, row) in enumerate(mau_chon):
        anh = resize_anh(doc_anh(RAW_DIR / row["duong_dan"]), max_size=MAX_SIZE)
        mask = tach_mask_chat_luong(anh, phuong_phap=SEGMENTATION_METHOD)
        kq = vung_nghi_loi(anh, mask)

        anh_rgb = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
        ov_rgb = cv2.cvtColor(kq["overlay"], cv2.COLOR_BGR2RGB)

        axes[row_idx, 0].imshow(anh_rgb)
        axes[row_idx, 0].set_title(f"{tieu_de}\n({Path(row['duong_dan']).name})", fontsize=8.5)
        axes[row_idx, 1].imshow(kq["mask_loi"], cmap="gray")
        axes[row_idx, 1].set_title(
            f"Mask nghi ngờ ({kq['ty_le_loi']:.1f}%, {kq['so_vung_nghi_ngo']} vùng)",
            fontsize=8.5,
        )
        axes[row_idx, 2].imshow(ov_rgb)
        axes[row_idx, 2].set_title("Overlay (xanh: quả, vàng-đỏ: nghi ngờ)", fontsize=8.5)

        for col_idx in range(3):
            axes[row_idx, col_idx].axis("off")

        thong_tin.append(
            {
                "nhom": tieu_de,
                "duong_dan": row["duong_dan"],
                "label": row["label"],
                "ty_le_loi_pct": kq["ty_le_loi"],
                "so_vung": kq["so_vung_nghi_ngo"],
            }
        )

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=140)
    plt.close(fig)
    return thong_tin


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    MODEL_OUT.parent.mkdir(exist_ok=True)

    print("1. Đọc danh sách chia dữ liệu từ quality_split.csv...")
    ds_mau = doc_danh_sach_split()
    print(f"   Tổng số mẫu một trái: {len(ds_mau)}")

    print("2. Trích đặc trưng màu, kết cấu (GLCM/LBP/Độ nhám) và vùng nghi ngờ...")
    df, tg_trich_tb_ms = trich_toan_bo_dac_trung(ds_mau)
    print(f"   Thời gian trích đặc trưng trung bình: {tg_trich_tb_ms:.2f} ms/ảnh")

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    y_train = df_train["label"].to_numpy()
    y_val = df_val["label"].to_numpy()
    y_test = df_test["label"].to_numpy()

    print(
        f"   Phân bố split: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}"
    )

    print("3. So sánh nhóm đặc trưng và tham số SVM trên Validation...")
    tat_ca_ket_qua: list[dict[str, Any]] = []
    tot_nhat_moi_nhom: dict[str, dict[str, Any]] = {}
    ung_vien_tot_nhat: dict[str, Any] | None = None
    model_tot_nhat: Pipeline | None = None

    for ten_nhom, ds_cot in NHOM_DAC_TRUNG.items():
        X_tr = df_train[ds_cot].to_numpy(dtype=np.float64)
        X_va = df_val[ds_cot].to_numpy(dtype=np.float64)

        best_nhom: dict[str, Any] | None = None
        for kernel in ("linear", "rbf"):
            for c_val in (0.1, 1.0, 3.0, 10.0):
                for cw in (None, "balanced"):
                    pipe = tao_pipeline_svm(kernel, c_val, cw)
                    pipe.fit(X_tr, y_train)
                    pred_va = pipe.predict(X_va)
                    m_va = danh_gia_du_doan(y_val, pred_va)

                    ban_ghi_kq = {
                        "feature_group": ten_nhom,
                        "num_features": len(ds_cot),
                        "kernel": kernel,
                        "C": c_val,
                        "class_weight": cw if cw is not None else "none",
                        "val_metrics": m_va,
                    }
                    tat_ca_ket_qua.append(ban_ghi_kq)

                    khoa_so_sanh = (m_va["macro_f1"], m_va["recall_rotten"], m_va["accuracy"])
                    if best_nhom is None or khoa_so_sanh > (
                        best_nhom["val_metrics"]["macro_f1"],
                        best_nhom["val_metrics"]["recall_rotten"],
                        best_nhom["val_metrics"]["accuracy"],
                    ):
                        best_nhom = ban_ghi_kq

                    if ung_vien_tot_nhat is None or khoa_so_sanh > (
                        ung_vien_tot_nhat["val_metrics"]["macro_f1"],
                        ung_vien_tot_nhat["val_metrics"]["recall_rotten"],
                        ung_vien_tot_nhat["val_metrics"]["accuracy"],
                    ):
                        ung_vien_tot_nhat = ban_ghi_kq
                        model_tot_nhat = pipe

        assert best_nhom is not None
        tot_nhat_moi_nhom[ten_nhom] = best_nhom
        vm = best_nhom["val_metrics"]
        print(
            f"   [{ten_nhom}] tốt nhất: SVM({best_nhom['kernel']}, C={best_nhom['C']}, "
            f"cw={best_nhom['class_weight']}) | Val Acc={vm['accuracy']:.4f}, "
            f"Macro-F1={vm['macro_f1']:.4f}, Recall Rotten={vm['recall_rotten']:.4f}"
        )

    assert ung_vien_tot_nhat is not None and model_tot_nhat is not None

    print("4. Khóa mô hình tốt nhất và đánh giá MỘT LẦN trên tập Test...")
    nhom_chot = ung_vien_tot_nhat["feature_group"]
    cot_chot = NHOM_DAC_TRUNG[nhom_chot]
    X_test = df_test[cot_chot].to_numpy(dtype=np.float64)

    t0_inf = perf_counter()
    y_test_pred = model_tot_nhat.predict(X_test)
    y_test_proba = model_tot_nhat.predict_proba(X_test)
    tg_suy_luan_svm_ms = ((perf_counter() - t0_inf) * 1000.0) / max(1, len(df_test))

    test_metrics = danh_gia_du_doan(y_test, y_test_pred)
    print(
        f"   TEST ({len(df_test)} ảnh): Acc={test_metrics['accuracy']:.4f}, "
        f"Macro-F1={test_metrics['macro_f1']:.4f}, "
        f"Precision Rotten={test_metrics['precision_rotten']:.4f}, "
        f"Recall Rotten={test_metrics['recall_rotten']:.4f}"
    )
    print(f"   Confusion Matrix (Fresh/Rotten): {test_metrics['confusion_matrix']}")

    # Xuất các mẫu dự đoán sai trên Test để phân tích lỗi
    ds_lop_model = list(model_tot_nhat.classes_)
    idx_rotten = ds_lop_model.index("ROTTEN")
    mau_sai = []
    for i in range(len(df_test)):
        if y_test[i] != y_test_pred[i]:
            mau_sai.append(
                {
                    "duong_dan": df_test.loc[i, "duong_dan"],
                    "group_id": df_test.loc[i, "group_id"],
                    "true_label": str(y_test[i]),
                    "pred_label": str(y_test_pred[i]),
                    "prob_rotten": round(float(y_test_proba[i, idx_rotten]), 4),
                    "defect_ratio_pct": round(float(df_test.loc[i, "defect_ratio_pct"]), 2),
                    "laplacian_std": round(float(df_test.loc[i, "laplacian_std"]), 2),
                    "glcm_d1_contrast": round(float(df_test.loc[i, "glcm_d1_contrast"]), 3),
                }
            )
    pd.DataFrame(mau_sai).to_csv(
        REPORTS_DIR / "quality_misclassified.csv", index=False, encoding="utf-8-sig"
    )

    # Lưu mô hình và metadata đầy đủ
    ten_model = (
        f"SVM_{ung_vien_tot_nhat['kernel'].upper()}_C{ung_vien_tot_nhat['C']}_"
        f"cw-{ung_vien_tot_nhat['class_weight']}_{nhom_chot}"
    )
    goi_model = {
        "model": model_tot_nhat,
        "model_name": ten_model,
        "feature_group": nhom_chot,
        "feature_columns": cot_chot,
        "classes": CLASSES,
        "segmentation_method": SEGMENTATION_METHOD,
        "max_size": MAX_SIZE,
        "random_state": RANDOM_STATE,
        "val_metrics": ung_vien_tot_nhat["val_metrics"],
        "test_metrics": test_metrics,
    }
    joblib.dump(goi_model, MODEL_OUT)
    print(f"   Đã lưu mô hình tại {MODEL_OUT}")

    # Vẽ biểu đồ thực nghiệm
    ve_confusion_matrix(
        test_metrics["confusion_matrix"], REPORTS_DIR / "quality_confusion_matrix.png"
    )
    ve_so_sanh_nhom_dac_trung(
        tot_nhat_moi_nhom, REPORTS_DIR / "quality_ablation.png"
    )
    thong_tin_vi_du_loi = tao_minh_hoa_vung_loi(
        df_val, REPORTS_DIR / "defects_examples.png"
    )

    # Thống kê định lượng vùng nghi ngờ khuyết tật (TV-07) trên Validation
    thong_ke_loi_val = {}
    for lop in CLASSES:
        arr = df_val.loc[df_val["label"] == lop, "defect_ratio_pct"].to_numpy()
        thong_ke_loi_val[lop] = {
            "count": int(len(arr)),
            "mean_pct": round(float(np.mean(arr)), 2),
            "median_pct": round(float(np.median(arr)), 2),
            "p25_pct": round(float(np.percentile(arr, 25)), 2),
            "p75_pct": round(float(np.percentile(arr, 75)), 2),
        }

    # Lưu JSON số liệu thật cho scripts/evaluate.py
    du_lieu_json = {
        "task": "TV-08 Quality Classification (Fresh vs Rotten)",
        "dataset": "Quality Grading - Original (single-fruit filtered)",
        "split_source": "data/splits/quality_split.csv",
        "seed": RANDOM_STATE,
        "segmentation_method": SEGMENTATION_METHOD,
        "max_size": MAX_SIZE,
        "counts": {
            "train": {
                "total": int(len(df_train)),
                "FRESH": int((y_train == "FRESH").sum()),
                "ROTTEN": int((y_train == "ROTTEN").sum()),
            },
            "val": {
                "total": int(len(df_val)),
                "FRESH": int((y_val == "FRESH").sum()),
                "ROTTEN": int((y_val == "ROTTEN").sum()),
            },
            "test": {
                "total": int(len(df_test)),
                "FRESH": int((y_test == "FRESH").sum()),
                "ROTTEN": int((y_test == "ROTTEN").sum()),
            },
        },
        "avg_feature_extraction_ms": round(tg_trich_tb_ms, 2),
        "avg_svm_inference_ms": round(tg_suy_luan_svm_ms, 4),
        "avg_total_inference_ms": round(tg_trich_tb_ms + tg_suy_luan_svm_ms, 2),
        "best_per_feature_group": tot_nhat_moi_nhom,
        "selected_model": {
            "model_name": ten_model,
            "feature_group": nhom_chot,
            "num_features": len(cot_chot),
            "kernel": ung_vien_tot_nhat["kernel"],
            "C": ung_vien_tot_nhat["C"],
            "class_weight": ung_vien_tot_nhat["class_weight"],
            "val_metrics": ung_vien_tot_nhat["val_metrics"],
            "test_metrics": test_metrics,
        },
        "misclassified_test_count": len(mau_sai),
        "defects_val_summary": thong_ke_loi_val,
    }
    (REPORTS_DIR / "quality_metrics.json").write_text(
        json.dumps(du_lieu_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Tạo báo cáo Markdown TV-08
    cm = test_metrics["confusion_matrix"]
    dong_md = [
        "# Kết quả thực nghiệm phân loại chất lượng bề mặt (TV-08)",
        "",
        "## 1. Dữ liệu và giao thức",
        "",
        "- Nguồn dữ liệu: Quality Grading – Original (đã lọc ảnh một trái trong TV-01, không dùng ảnh tăng cường).",
        "- Tệp phân chia cố định: `data/splits/quality_split.csv` (seed 42, chia theo 41 nhóm).",
        f"- Số lượng mẫu: Train {len(df_train)} ({int((y_train=='FRESH').sum())} Fresh, {int((y_train=='ROTTEN').sum())} Rotten); "
        f"Validation {len(df_val)} ({int((y_val=='FRESH').sum())} Fresh, {int((y_val=='ROTTEN').sum())} Rotten); "
        f"Test {len(df_test)} ({int((y_test=='FRESH').sum())} Fresh, {int((y_test=='ROTTEN').sum())} Rotten).",
        f"- Tiền xử lý và tách vùng: resize cạnh dài tối đa {MAX_SIZE} px, tách mask quả bằng `{SEGMENTATION_METHOD}`, mọi đặc trưng màu/GLCM/LBP chỉ tính trong mask quả.",
        "- Chọn đặc trưng và siêu tham số hoàn toàn trên tập Validation; tập Test chỉ đánh giá một lần sau khi khóa mô hình.",
        "",
        "## 2. So sánh nhóm đặc trưng trên tập Validation",
        "",
        "| Nhóm đặc trưng | Số đặc trưng | Cấu hình SVM tốt nhất | Val Accuracy | Val Macro-F1 | Val Recall Rotten |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for k, info in tot_nhat_moi_nhom.items():
        vm = info["val_metrics"]
        cfg = f"{info['kernel']}, C={info['C']}, cw={info['class_weight']}"
        dong_md.append(
            f"| {TEN_NHOM_VI[k]} | {info['num_features']} | `{cfg}` | "
            f"{vm['accuracy']*100:.2f}% | {vm['macro_f1']*100:.2f}% | {vm['recall_rotten']*100:.2f}% |"
        )

    dong_md += [
        "",
        "![So sánh nhóm đặc trưng trên Validation](quality_ablation.png)",
        "",
        "## 3. Kết quả đánh giá trên tập Test (sau khi khóa mô hình)",
        "",
        f"- Mô hình chọn: `{ten_model}`.",
        f"- Accuracy: **{test_metrics['accuracy']*100:.2f}%**",
        f"- Macro-F1: **{test_metrics['macro_f1']*100:.2f}%**",
        f"- Lớp Fresh: Precision {test_metrics['precision_fresh']*100:.2f}%, Recall {test_metrics['recall_fresh']*100:.2f}%, F1 {test_metrics['f1_fresh']*100:.2f}%.",
        f"- Lớp Rotten: Precision {test_metrics['precision_rotten']*100:.2f}%, Recall {test_metrics['recall_rotten']*100:.2f}%, F1 {test_metrics['f1_rotten']*100:.2f}%.",
        f"- Số mẫu dự đoán sai trên Test: {len(mau_sai)}/{len(df_test)} (chi tiết lưu tại `reports/quality_misclassified.csv`).",
        f"- Thời gian xử lý trung bình: {tg_trich_tb_ms + tg_suy_luan_svm_ms:.2f} ms/ảnh (trích đặc trưng {tg_trich_tb_ms:.2f} ms, suy luận SVM {tg_suy_luan_svm_ms:.3f} ms).",
        "",
        "### Confusion Matrix (Test)",
        "",
        "| Thực tế \\ Dự đoán | Fresh | Rotten |",
        "|---|---:|---:|",
        f"| Fresh | {cm[0][0]} | {cm[0][1]} |",
        f"| Rotten | {cm[1][0]} | {cm[1][1]} |",
        "",
        "![Confusion Matrix Test](quality_confusion_matrix.png)",
        "",
        "## 4. Giới hạn cần lưu ý",
        "",
        "- Quality Grading gốc không có mã định danh từng trái; theo báo cáo TV-01 vẫn tồn tại 82 cặp gần trùng khác tập (63 cặp chưa duyệt), nên kết quả Test có thể chịu ảnh hưởng rò rỉ dữ liệu nhất định.",
        "- Mô hình chỉ phân loại Fresh/Rotten theo nhãn nguồn trên mặt quả nhìn thấy, không mặc định đồng nhất với nhãn Reject của Tomato Fruits.",
    ]
    (REPORTS_DIR / "quality_results.md").write_text("\n".join(dong_md) + "\n", encoding="utf-8")

    # Tạo báo cáo định tính TV-07
    f_stat = thong_ke_loi_val["FRESH"]
    r_stat = thong_ke_loi_val["ROTTEN"]
    md_loi = [
        "# Phân tích khoanh vùng nghi ngờ khuyết tật bề mặt (TV-07)",
        "",
        "## 1. Phương pháp",
        "",
        "Module `backend/vision/defects.py` thực hiện khoanh vùng bất thường theo bốn bước xử lý ảnh số truyền thống bên trong mask quả:",
        "1. Phát hiện và loại bỏ vùng phản xạ chói sáng (HSV: độ bão hòa thấp `S <= 45`, độ sáng rất cao `V >= 225`, cắt gọn trong mask quả trước khi giãn).",
        "2. Tính màu đại diện của chính trái cà chua bằng trung vị (median) trong CIELAB và khoảng cách màu cục bộ Delta E.",
        "3. Kết hợp bốn dấu hiệu bất thường trong vùng nội tại của quả: vùng tối/thâm, vùng nâu/úng mất sắc tố, vùng mốc xám/trắng (không phải chói) và vùng nhăn/nứt có biên độ Laplacian cục bộ cao.",
        "4. Làm sạch bằng Opening/Closing, loại đốm nhiễu nhỏ và cắt tuyệt đối theo mask quả (`mask_loi` không bao giờ vượt ra ngoài `mask_qua`).",
        "",
        "## 2. Thống kê ước tính trên tập Validation (Quality Grading)",
        "",
        "Do bộ dữ liệu không có ground-truth mask khuyết tật từng pixel, không tính IoU/Dice vùng lỗi mà chỉ báo cáo phân bố tỷ lệ vùng nghi ngờ ước tính và đánh giá định tính trên ảnh overlay:",
        "",
        "| Lớp ảnh (Validation) | Số ảnh | Trung bình (%) | Trung vị (%) | Phân vị 25% | Phân vị 75% |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Fresh | {f_stat['count']} | {f_stat['mean_pct']:.2f}% | {f_stat['median_pct']:.2f}% | {f_stat['p25_pct']:.2f}% | {f_stat['p75_pct']:.2f}% |",
        f"| Rotten | {r_stat['count']} | {r_stat['mean_pct']:.2f}% | {r_stat['median_pct']:.2f}% | {r_stat['p25_pct']:.2f}% | {r_stat['p75_pct']:.2f}% |",
        "",
        "## 3. Minh họa trường hợp đúng và dễ nhầm",
        "",
        "![Minh họa khoanh vùng nghi ngờ khuyết tật](defects_examples.png)",
        "",
    ]
    for item in thong_tin_vi_du_loi:
        md_loi.append(
            f"- {item['nhom']} (`{Path(item['duong_dan']).name}`): tỷ lệ nghi ngờ {item['ty_le_loi_pct']:.2f}%, {item['so_vung']} vùng liên thông."
        )
    md_loi += [
        "",
        "## 4. Các hiện tượng dễ gây nhầm lẫn",
        "",
        "- Cuống lá hoặc đài xanh đậm trên trái tươi: có màu tối và độ nhám cục bộ cao nên dễ bị khoanh thành vùng nghi ngờ.",
        "- Bóng đổ gắt ở phần tiếp xúc mặt bàn: làm kênh L* giảm sâu cục bộ, dễ nhầm thành vết thâm.",
        "- Phản xạ sáng mạnh ở mép điểm chói: vùng chuyển tiếp quanh điểm chói có độ bão hòa giảm nên đôi khi bị khoanh nhẹ nếu ánh sáng gắt.",
        "- Vùng chuyển màu tự nhiên ở quả đang chín: độ lệch màu Lab so với trung vị có thể lớn nếu quả nửa xanh nửa đỏ.",
        "- Vùng nghi ngờ không đồng nghĩa với kết luận bệnh học; phân loại Fresh/Rotten được thực hiện riêng bởi mô hình SVM ở TV-08.",
    ]
    (REPORTS_DIR / "defects_analysis.md").write_text("\n".join(md_loi) + "\n", encoding="utf-8")

    print("Hoàn tất huấn luyện TV-08 và xuất báo cáo TV-07/TV-08.")


if __name__ == "__main__":
    main()
