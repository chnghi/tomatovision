"""Self-contained Phase 2 Ripeness training script for Kaggle.

What it fixes compared to v1:
1. Same preprocessing at train & eval: resize crop to 320px + tightened glare inpainting
   (S <= 60, V >= 200, 5x5 ellipse dilate, inpaintRadius=3).
2. Clean, non-overlapping color features:
   - Drops hsv_h_circular_mean_deg (0/360 jump; keeps sin/cos).
   - Non-overlapping Hue bands: pure_red (<=8 or >=172), orange (9..24),
     yellow (25..34), green (35..85).
   - Drops duplicate red_ratio / yellow_orange_ratio.
   - Applies GaussianBlur(3x3) before Sobel to suppress JPEG noise.
3. Ablation: color_only vs color_plus_shape (verifies shape isn't a Laboro shortcut).
4. Uses ground-truth masks from laboro_objects.csv when available (no global RNG seed).

Usage on Kaggle:
  1. Upload a dataset containing `laboro_objects.csv` and `processed/laboro/...`
     (keep the same relative paths stored in the CSV, or adjust DATA_ROOT below).
  2. Run this script as a Kaggle notebook cell or `python kaggle_phase2_ripeness.py`.
  3. Download outputs from `/kaggle/working/phase2_out/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")

RANDOM_STATE = 42
TARGET_MAX_SIZE = 320
LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
LABEL_MAP = {"unripe": "UNRIPE", "semi_ripe": "SEMI_RIPE", "ripe": "RIPE"}

# Auto-detect Kaggle vs local path; override via env var if needed.
DATA_ROOT = Path(os.getenv("TOMATOVISION_DATA_ROOT", "/kaggle/input/tomatovision-laboro"))
CSV_PATH = Path(os.getenv("TOMATOVISION_CSV_PATH", str(DATA_ROOT / "data/splits/laboro_objects.csv")))
OUT_DIR = Path(os.getenv("TOMATOVISION_OUT_DIR", "/kaggle/working/phase2_out"))

COLOR_FEATURES_V2 = [
    "rgb_r_mean", "rgb_r_std", "rgb_g_mean", "rgb_g_std", "rgb_b_mean", "rgb_b_std",
    "hsv_h_sin_mean", "hsv_h_cos_mean", "hsv_h_circular_std",
    "hsv_s_mean", "hsv_s_std", "hsv_v_mean", "hsv_v_std",
    "lab_l_mean", "lab_l_std", "lab_a_mean", "lab_a_std", "lab_b_mean", "lab_b_std",
    "pure_red_ratio", "orange_ratio", "yellow_ratio", "green_ratio", "red_to_green_ratio",
    "lab_a_p10", "lab_a_p25", "lab_a_p50", "lab_a_p75", "lab_a_p90", "lab_a_iqr",
    "lab_b_p10", "lab_b_p50", "lab_b_p90",
    "rg_diff_mean", "rg_diff_std", "rg_diff_p10", "rg_diff_p50", "rg_diff_p90",
    "norm_rg_mean", "norm_rg_std",
    "center_lab_a_mean", "rim_lab_a_mean", "center_minus_rim_lab_a",
    "grad_mag_mean", "grad_mag_std",
    *[f"hist_h_{i}" for i in range(8)],
    *[f"hist_a_{i}" for i in range(8)],
]

SHAPE_FEATURES_V2 = ["area_px", "area_ratio", "circularity", "aspect_ratio", "solidity"]


def resize_max(img: np.ndarray, max_size: int = TARGET_MAX_SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(
        img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )


def khu_choi_inpaint_v2(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fg = mask > 0
    if not np.any(fg):
        return img.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Tighter specular highlight gate avoids erasing pale-yellow/pink flesh or white mold.
    choi = np.where(
        fg & (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 200), 255, 0
    ).astype(np.uint8)
    if not np.any(choi):
        return img.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    choi = cv2.dilate(choi, kernel, iterations=1)
    return cv2.inpaint(img, choi, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def extract_features_v2(img: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    fg = mask > 0
    if not np.any(fg):
        raise ValueError("Empty mask")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    rgb_fg = rgb[fg].astype(np.float32)
    hsv_fg = hsv[fg].astype(np.float32)
    lab_fg = lab[fg].astype(np.float32)

    r_fg, g_fg, b_fg = rgb_fg[:, 0], rgb_fg[:, 1], rgb_fg[:, 2]
    h_fg, s_fg, v_fg = hsv_fg[:, 0], hsv_fg[:, 1], hsv_fg[:, 2]
    l_fg, a_fg, lab_b_fg = lab_fg[:, 0], lab_fg[:, 1], lab_fg[:, 2]

    theta = 2.0 * np.pi * (h_fg / 180.0)
    sin_m = float(np.mean(np.sin(theta)))
    cos_m = float(np.mean(np.cos(theta)))
    r_bar = float(np.hypot(sin_m, cos_m))
    h_circ_std = float(np.sqrt(-2.0 * np.log(max(min(r_bar, 1.0), 1e-8))))

    n_px = float(len(h_fg))
    valid_color = (s_fg >= 40.0) & (v_fg >= 40.0)
    # Non-overlapping Hue bands on OpenCV [0, 179].
    pure_red = float(np.sum(valid_color & ((h_fg <= 8.0) | (h_fg >= 172.0))) / n_px)
    orange = float(np.sum(valid_color & (h_fg >= 9.0) & (h_fg <= 24.0)) / n_px)
    yellow = float(np.sum(valid_color & (h_fg >= 25.0) & (h_fg <= 34.0)) / n_px)
    green = float(np.sum(valid_color & (h_fg >= 35.0) & (h_fg <= 85.0)) / n_px)

    a_p10, a_p25, a_p50, a_p75, a_p90 = np.percentile(a_fg, [10, 25, 50, 75, 90])
    b_p10, b_p50, b_p90 = np.percentile(lab_b_fg, [10, 50, 90])
    rg_diff = r_fg - g_fg
    rg_p10, rg_p50, rg_p90 = np.percentile(rg_diff, [10, 50, 90])
    norm_rg = rg_diff / (r_fg + g_fg + 1e-5)

    fg_u8 = fg.astype(np.uint8) * 255
    k_tam = max(3, min(fg.shape) // 8)
    if k_tam % 2 == 0:
        k_tam += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tam, k_tam))
    center_m = cv2.erode(fg_u8, kernel, iterations=1) > 0
    rim_m = fg & (~center_m)
    a_ch = lab[:, :, 1].astype(np.float32)
    c_a = float(np.mean(a_ch[center_m])) if np.any(center_m) else float(np.mean(a_fg))
    r_a = float(np.mean(a_ch[rim_m])) if np.any(rim_m) else float(np.mean(a_fg))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)[fg]

    feats: dict[str, float] = {
        "rgb_r_mean": float(np.mean(r_fg)), "rgb_r_std": float(np.std(r_fg)),
        "rgb_g_mean": float(np.mean(g_fg)), "rgb_g_std": float(np.std(g_fg)),
        "rgb_b_mean": float(np.mean(b_fg)), "rgb_b_std": float(np.std(b_fg)),
        "hsv_h_sin_mean": sin_m, "hsv_h_cos_mean": cos_m, "hsv_h_circular_std": h_circ_std,
        "hsv_s_mean": float(np.mean(s_fg)), "hsv_s_std": float(np.std(s_fg)),
        "hsv_v_mean": float(np.mean(v_fg)), "hsv_v_std": float(np.std(v_fg)),
        "lab_l_mean": float(np.mean(l_fg)), "lab_l_std": float(np.std(l_fg)),
        "lab_a_mean": float(np.mean(a_fg)), "lab_a_std": float(np.std(a_fg)),
        "lab_b_mean": float(np.mean(lab_b_fg)), "lab_b_std": float(np.std(lab_b_fg)),
        "pure_red_ratio": pure_red, "orange_ratio": orange, "yellow_ratio": yellow, "green_ratio": green,
        "red_to_green_ratio": float((pure_red + orange + 1e-4) / (green + 1e-4)),
        "lab_a_p10": float(a_p10), "lab_a_p25": float(a_p25), "lab_a_p50": float(a_p50),
        "lab_a_p75": float(a_p75), "lab_a_p90": float(a_p90), "lab_a_iqr": float(a_p75 - a_p25),
        "lab_b_p10": float(b_p10), "lab_b_p50": float(b_p50), "lab_b_p90": float(b_p90),
        "rg_diff_mean": float(np.mean(rg_diff)), "rg_diff_std": float(np.std(rg_diff)),
        "rg_diff_p10": float(rg_p10), "rg_diff_p50": float(rg_p50), "rg_diff_p90": float(rg_p90),
        "norm_rg_mean": float(np.mean(norm_rg)), "norm_rg_std": float(np.std(norm_rg)),
        "center_lab_a_mean": c_a, "rim_lab_a_mean": r_a, "center_minus_rim_lab_a": c_a - r_a,
        "grad_mag_mean": float(np.mean(gmag)), "grad_mag_std": float(np.std(gmag)),
    }

    hist_h, _ = np.histogram(h_fg, bins=8, range=(0.0, 180.0))
    for i, val in enumerate(hist_h.astype(np.float64) / n_px):
        feats[f"hist_h_{i}"] = float(val)
    hist_a, _ = np.histogram(a_fg, bins=8, range=(0.0, 256.0))
    for i, val in enumerate(hist_a.astype(np.float64) / n_px):
        feats[f"hist_a_{i}"] = float(val)

    area_px = float(np.count_nonzero(fg))
    area_ratio = area_px / float(mask.shape[0] * mask.shape[1])
    contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        ca = float(cv2.contourArea(c))
        perim = float(cv2.arcLength(c, True))
        circ = float(4.0 * np.pi * ca / (perim**2)) if perim > 0 else 0.0
        _, _, bw, bh = cv2.boundingRect(c)
        aspect = float(bw / bh) if bh > 0 else 0.0
        hull_a = float(cv2.contourArea(cv2.convexHull(c)))
        solidity = float(ca / hull_a) if hull_a > 0 else 0.0
    else:
        circ = aspect = solidity = 0.0
    feats.update(
        area_px=area_px, area_ratio=area_ratio, circularity=circ, aspect_ratio=aspect, solidity=solidity
    )
    return feats


def build_candidates() -> dict[str, list[tuple[str, Pipeline]]]:
    return {
        "KNN": [
            (
                f"k={k}, weights={w}",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=k, weights=w))]),
            )
            for k in (9, 15, 21)
            for w in ("uniform", "distance")
        ],
        "SVM": [
            (
                f"C={c}, cw={cw}",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", CalibratedClassifierCV(SVC(C=c, kernel="rbf", class_weight=cw, random_state=RANDOM_STATE), cv=3, ensemble=False))]),
            )
            for c in (1.0, 3.0, 5.0)
            for cw in (None, "balanced")
        ],
        "RandomForest": [
            (
                f"d={d}, cw={cw}",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=300, max_depth=d, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1))]),
            )
            for d in (None, 18)
            for cw in (None, "balanced", "balanced_subsample")
        ],
        "ExtraTrees": [
            (
                f"d={d}, cw={cw}",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=300, max_depth=d, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1))]),
            )
            for d in (None, 20)
            for cw in (None, "balanced")
        ],
        "HistGradientBoosting": [
            (
                f"lr={lr}, cw={cw}",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(learning_rate=lr, max_iter=250, max_depth=8, class_weight=cw, random_state=RANDOM_STATE))]),
            )
            for lr in (0.05, 0.1)
            for cw in (None, "balanced")
        ],
    }


def extract_dataset_df(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    skipped = 0
    t0 = perf_counter()
    for i, r in enumerate(df.itertuples(index=False), start=1):
        img = cv2.imread(str(DATA_ROOT / r.anh))
        mask = cv2.imread(str(DATA_ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            skipped += 1
            continue
        img = resize_max(img, TARGET_MAX_SIZE)
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        if not np.any(mask):
            skipped += 1
            continue
        img_clean = khu_choi_inpaint_v2(img, mask)
        feats = extract_features_v2(img_clean, mask)
        feats.update(
            original_image_id=r.id_anh,
            split=r.split,
            ripeness_label=LABEL_MAP[str(r.nhan).lower()],
        )
        rows.append(feats)
        if i % 1000 == 0 or i == len(df):
            print(f"Extracted {i}/{len(df)} ({perf_counter() - t0:.1f}s), skipped={skipped}")
    return pd.DataFrame(rows)


def train_and_eval(feat_df: pd.DataFrame, feature_cols: list[str], tag: str):
    tr = feat_df[feat_df["split"] == "train"]
    va = feat_df[feat_df["split"] == "val"]
    te = feat_df[feat_df["split"] == "test"]
    X_tr, y_tr = tr[feature_cols].to_numpy(np.float64), tr["ripeness_label"].to_numpy()
    X_va, y_va = va[feature_cols].to_numpy(np.float64), va["ripeness_label"].to_numpy()
    X_te, y_te = te[feature_cols].to_numpy(np.float64), te["ripeness_label"].to_numpy()

    best_per_family = {}
    summary_rows = []
    for fam, cands in build_candidates().items():
        best_score, best_obj = -1.0, None
        for cfg, pipe in cands:
            pipe.fit(X_tr, y_tr)
            pv = pipe.predict(X_va)
            vf1 = float(f1_score(y_va, pv, labels=LABELS, average="macro", zero_division=0))
            vbal = float(balanced_accuracy_score(y_va, pv))
            score = vf1 + 0.05 * vbal
            if score > best_score:
                best_score = score
                best_obj = (cfg, vf1, vbal, pipe)
        cfg, vf1, vbal, pipe = best_obj
        best_per_family[fam] = {"config": cfg, "val_macro_f1": vf1, "val_bal_acc": vbal, "pipeline": pipe}

    top3 = sorted(
        [(k, v) for k, v in best_per_family.items() if k != "KNN"],
        key=lambda kv: kv[1]["val_macro_f1"],
        reverse=True,
    )[:3]
    vote = VotingClassifier(estimators=[(k, v["pipeline"]) for k, v in top3], voting="soft")
    vote.fit(X_tr, y_tr)
    pv = vote.predict(X_va)
    best_per_family["SoftVotingTop3"] = {
        "config": "+".join(k for k, _ in top3),
        "val_macro_f1": float(f1_score(y_va, pv, labels=LABELS, average="macro", zero_division=0)),
        "val_bal_acc": float(balanced_accuracy_score(y_va, pv)),
        "pipeline": vote,
    }

    for fam, info in best_per_family.items():
        pt = info["pipeline"].predict(X_te)
        summary_rows.append(
            {
                "FeatureSet": tag,
                "Model": fam,
                "Best_Params": info["config"],
                "Val_Macro_F1": round(info["val_macro_f1"], 4),
                "Test_Accuracy": round(float(accuracy_score(y_te, pt)), 4),
                "Test_Macro_F1": round(float(f1_score(y_te, pt, labels=LABELS, average="macro", zero_division=0)), 4),
            }
        )
        info["test_pred"] = pt
        info["test_cm"] = confusion_matrix(y_te, pt, labels=LABELS)
        info["test_report"] = classification_report(y_te, pt, labels=LABELS, output_dict=True, zero_division=0)

    win_name = max(
        best_per_family.keys(),
        key=lambda k: best_per_family[k]["val_macro_f1"] + 0.05 * best_per_family[k]["val_bal_acc"],
    )
    return win_name, best_per_family[win_name], pd.DataFrame(summary_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    # Verify zero group leakage across splits.
    splits = {s: set(df.loc[df["split"] == s, "id_anh"].unique()) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if splits[a] & splits[b]:
            raise ValueError(f"Group leakage between {a} and {b}")

    feat_df = extract_dataset_df(df)
    feat_df.to_csv(OUT_DIR / "ripeness_features_v2.csv", index=False)

    # Ablation: color_only vs color_plus_shape.
    w_color, info_color, tbl_color = train_and_eval(feat_df, COLOR_FEATURES_V2, "color_only")
    w_full, info_full, tbl_full = train_and_eval(
        feat_df, COLOR_FEATURES_V2 + SHAPE_FEATURES_V2, "color_plus_shape"
    )
    cmp_df = pd.concat([tbl_color, tbl_full], ignore_index=True)
    cmp_df.to_csv(OUT_DIR / "model_comparison_v2.csv", index=False)
    print(cmp_df.to_string(index=False))

    # Pick winner based on validation Macro-F1.
    if info_color["val_macro_f1"] >= info_full["val_macro_f1"]:
        chosen_tag, chosen_name, chosen_info, chosen_cols = "color_only", w_color, info_color, COLOR_FEATURES_V2
    else:
        chosen_tag, chosen_name, chosen_info, chosen_cols = "color_plus_shape", w_full, info_full, COLOR_FEATURES_V2 + SHAPE_FEATURES_V2

    bundle = {
        "model": chosen_info["pipeline"],
        "model_name": chosen_name,
        "best_params": chosen_info["config"],
        "feature_set": chosen_tag,
        "feature_columns": chosen_cols,
        "classes": LABELS,
        "random_state": RANDOM_STATE,
        "val_macro_f1": chosen_info["val_macro_f1"],
        "inpaint_version": "v2_s60_v200_k5_r3",
        "feature_version": "v2_non_overlap_hue_blur_sobel",
        "target_max_size": TARGET_MAX_SIZE,
    }
    joblib.dump(bundle, OUT_DIR / "ripeness_best_model_v2.joblib")

    summary = {
        "chosen_feature_set": chosen_tag,
        "chosen_model": chosen_name,
        "chosen_params": chosen_info["config"],
        "num_features": len(chosen_cols),
        "color_only_val_f1": info_color["val_macro_f1"],
        "color_plus_shape_val_f1": info_full["val_macro_f1"],
        "test_report": chosen_info["test_report"],
        "test_confusion_matrix": chosen_info["test_cm"].tolist(),
    }
    (OUT_DIR / "classification_metrics_v2.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    cm = chosen_info["test_cm"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap=plt.cm.Blues)
    ax.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="True", title=f"{chosen_name} ({chosen_tag}) Test CM")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_v2.png", dpi=150)
    plt.close(fig)
    print(f"\nDONE. Best: {chosen_name} ({chosen_tag}), Val Macro-F1={chosen_info['val_macro_f1']:.4f}")
    print(f"Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
