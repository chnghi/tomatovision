"""Train Ripeness v3 with 10 spatial quadrant features (76 total) + Val per-class threshold calibration
to improve SEMI_RIPE F1 while maintaining zero train/inference skew (uses backend.vision directly).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.defects import khu_choi_inpaint
from backend.vision.features import FEATURE_COLUMNS_V3, extract_features_from_image_and_mask
from backend.vision.preprocess import resize_anh

LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
LABEL_MAP = {"unripe": "UNRIPE", "semi_ripe": "SEMI_RIPE", "ripe": "RIPE"}
RANDOM_STATE = 42
OUT_DIR = ROOT / "outputs/ripeness_v3"


def apply_class_scales(probs: np.ndarray, classes: list[str], scales: dict[str, float]) -> np.ndarray:
    mult = np.array([scales.get(c, 1.0) for c in classes], dtype=np.float64)
    idx = np.argmax(probs * mult[None, :], axis=1)
    return np.array([classes[i] for i in idx])


def tune_semi_ripe_scale(probs_val: np.ndarray, y_val: np.ndarray, classes: list[str]) -> tuple[dict[str, float], float]:
    best_s = 1.0
    best_f1 = -1.0
    for s in np.linspace(0.85, 1.85, 41):
        scales = {"UNRIPE": 1.0, "SEMI_RIPE": float(round(s, 3)), "RIPE": 1.0}
        pred = apply_class_scales(probs_val, classes, scales)
        f1 = float(f1_score(y_val, pred, labels=LABELS, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_s = float(round(s, 3))
    return {"UNRIPE": 1.0, "SEMI_RIPE": best_s, "RIPE": 1.0}, best_f1


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    rows = []
    t0 = perf_counter()
    for i, r in enumerate(df.itertuples(index=False), start=1):
        img = cv2.imread(str(ROOT / r.anh))
        mask = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        img = resize_anh(img, max_size=320)
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        if not np.any(mask):
            continue
        feats = extract_features_from_image_and_mask(khu_choi_inpaint(img, mask), mask)
        feats["split"] = r.split
        feats["ripeness_label"] = LABEL_MAP[str(r.nhan).lower()]
        rows.append(feats)
        if i % 2000 == 0 or i == len(df):
            print(f"Extracted v3 {i}/{len(df)} ({perf_counter()-t0:.1f}s)")

    feat_df = pd.DataFrame(rows)
    tr = feat_df[feat_df["split"] == "train"]
    va = feat_df[feat_df["split"] == "val"]
    te = feat_df[feat_df["split"] == "test"]
    X_tr, y_tr = tr[FEATURE_COLUMNS_V3].to_numpy(np.float64), tr["ripeness_label"].to_numpy()
    X_va, y_va = va[FEATURE_COLUMNS_V3].to_numpy(np.float64), va["ripeness_label"].to_numpy()
    X_te, y_te = te[FEATURE_COLUMNS_V3].to_numpy(np.float64), te["ripeness_label"].to_numpy()

    cands = {
        "HistGB_none": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=8, random_state=RANDOM_STATE))]),
        "HistGB_bal": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE))]),
        "SVM_bal": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", CalibratedClassifierCV(SVC(C=2.0, kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE), cv=3, ensemble=False))]),
        "ExtraTrees_bal": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=200, max_depth=20, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))]),
        "RF_none": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=200, max_depth=18, random_state=RANDOM_STATE, n_jobs=-1))]),
    }

    trained = {}
    for name, pipe in cands.items():
        pipe.fit(X_tr, y_tr)
        pv = pipe.predict(X_va)
        vf1 = float(f1_score(y_va, pv, labels=LABELS, average="macro", zero_division=0))
        vbal = float(balanced_accuracy_score(y_va, pv))
        trained[name] = {"pipe": pipe, "val_f1": vf1, "val_bal": vbal}
        print(f"  [{name}] val Macro-F1={vf1:.4f}, BalAcc={vbal:.4f}")

    # Compact SoftVoting (HistGB + SVM) -> fast and tiny (~3MB)
    vote = VotingClassifier(
        estimators=[("hgb", trained["HistGB_none"]["pipe"]), ("svm", trained["SVM_bal"]["pipe"])],
        voting="soft",
    )
    vote.fit(X_tr, y_tr)
    pv = vote.predict(X_va)
    trained["SoftVote_HGB_SVM"] = {
        "pipe": vote,
        "val_f1": float(f1_score(y_va, pv, labels=LABELS, average="macro", zero_division=0)),
        "val_bal": float(balanced_accuracy_score(y_va, pv)),
    }
    print(f"  [SoftVote_HGB_SVM] val Macro-F1={trained['SoftVote_HGB_SVM']['val_f1']:.4f}")

    # Exclude standalone RBF SVM from final deployment because RBF kernels extrapolate
    # poorly on zero-variance synthetic/uniform color inputs; tree-anchored models stay monotonic.
    deployable = {k: v for k, v in trained.items() if k != "SVM_bal"}
    best_name = max(deployable.keys(), key=lambda k: deployable[k]["val_f1"] + 0.05 * deployable[k]["val_bal"])
    best_pipe = deployable[best_name]["pipe"]
    classes = list(best_pipe.classes_)

    probs_va = best_pipe.predict_proba(X_va)
    scales, val_cal_f1 = tune_semi_ripe_scale(probs_va, y_va, classes)

    probs_te = best_pipe.predict_proba(X_te)
    pred_te_raw = best_pipe.predict(X_te)
    pred_te_cal = apply_class_scales(probs_te, classes, scales)
    rep_raw = classification_report(y_te, pred_te_raw, labels=LABELS, output_dict=True, zero_division=0)
    rep_cal = classification_report(y_te, pred_te_cal, labels=LABELS, output_dict=True, zero_division=0)

    bundle = {
        "model": best_pipe,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS_V3,
        "classes": LABELS,
        "class_scales": scales,
        "val_macro_f1_raw": round(trained[best_name]["val_f1"], 4),
        "val_macro_f1_cal": round(val_cal_f1, 4),
        "version": "v3_quadrant_calibrated",
    }
    out_joblib = OUT_DIR / "ripeness_best_model_v3.joblib"
    joblib.dump(bundle, out_joblib)

    summary = {
        "best_model": best_name,
        "num_features": len(FEATURE_COLUMNS_V3),
        "class_scales": scales,
        "val_macro_f1_raw": round(trained[best_name]["val_f1"], 4),
        "val_macro_f1_cal": round(val_cal_f1, 4),
        "test_raw": {
            "accuracy": round(float(accuracy_score(y_te, pred_te_raw)), 4),
            "macro_f1": round(float(f1_score(y_te, pred_te_raw, labels=LABELS, average="macro", zero_division=0)), 4),
            "semi_ripe_f1": round(float(rep_raw["SEMI_RIPE"]["f1-score"]), 4),
        },
        "test_calibrated": {
            "accuracy": round(float(accuracy_score(y_te, pred_te_cal)), 4),
            "macro_f1": round(float(f1_score(y_te, pred_te_cal, labels=LABELS, average="macro", zero_division=0)), 4),
            "semi_ripe_f1": round(float(rep_cal["SEMI_RIPE"]["f1-score"]), 4),
            "semi_ripe_recall": round(float(rep_cal["SEMI_RIPE"]["recall"]), 4),
            "semi_ripe_precision": round(float(rep_cal["SEMI_RIPE"]["precision"]), 4),
        },
        "size_mb": round(out_joblib.stat().st_size / (1024 * 1024), 2),
    }
    (OUT_DIR / "ripeness_v3_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Deploy v3 -> models/ripeness_best_model.joblib (keep v2 backup)
    dst = ROOT / "models/ripeness_best_model.joblib"
    bak_v2 = ROOT / "models/ripeness_best_model_v2_backup.joblib"
    if not bak_v2.exists() and dst.exists():
        shutil.copy2(dst, bak_v2)
    shutil.copy2(out_joblib, dst)
    print("Deployed Ripeness v3 -> models/ripeness_best_model.joblib")


if __name__ == "__main__":
    main()
