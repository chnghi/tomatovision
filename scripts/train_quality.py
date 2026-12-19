from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.quality import (
    DEFAULT_QUALITY_MODEL_PATH,
    QUALITY_FEATURE_COLUMNS,
    trich_dac_trung_chat_luong,
)

RANDOM_STATE = 42
LABELS = ["Fresh", "Rotten"]
NHAN_MAP = {"fresh": "Fresh", "rotten": "Rotten"}


def trich_tap_du_lieu(goc: Path) -> pd.DataFrame:
    file_csv = goc / "data/splits/quality_split.csv"
    ds = pd.read_csv(file_csv)
    cot_bat_buoc = {"duong_dan", "nhan", "group_id", "split"}
    if not cot_bat_buoc.issubset(ds.columns):
        raise ValueError(f"Thiếu cột trong {file_csv}: {cot_bat_buoc - set(ds.columns)}")

    ban_ghi = []
    tong = len(ds)
    t0 = perf_counter()
    for i, mau in enumerate(ds.itertuples(index=False), start=1):
        anh_goc = doc_anh(goc / "data/raw" / mau.duong_dan)
        anh = resize_anh(anh_goc, max_size=320)
        mask = phan_doan_hybrid_or_grabcut(anh)
        dt = trich_dac_trung_chat_luong(anh, mask)
        row = {
            "duong_dan": mau.duong_dan,
            "group_id": mau.group_id,
            "split": mau.split,
            "nhan": NHAN_MAP[str(mau.nhan).lower()],
        }
        row.update(dt)
        ban_ghi.append(row)
        if i % 200 == 0 or i == tong:
            print(f"[{i}/{tong}] extracted ({perf_counter() - t0:.1f}s)")

    return pd.DataFrame(ban_ghi)


def main() -> None:
    goc = Path(__file__).resolve().parents[1]
    ds = trich_tap_du_lieu(goc)

    tap_train = ds[ds["split"] == "train"].reset_index(drop=True)
    tap_val = ds[ds["split"] == "val"].reset_index(drop=True)
    tap_test = ds[ds["split"] == "test"].reset_index(drop=True)

    X_train = tap_train[QUALITY_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = tap_train["nhan"].to_numpy()
    X_val = tap_val[QUALITY_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_val = tap_val["nhan"].to_numpy()
    X_test = tap_test[QUALITY_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = tap_test["nhan"].to_numpy()

    ung_vien: dict[str, list[tuple[str, Pipeline]]] = {
        "SVM": [],
        "ExtraTrees": [],
        "HistGradientBoosting": [],
    }

    for c_val in (0.5, 1.0, 3.0, 5.0, 10.0):
        for cw in (None, "balanced"):
            svc = SVC(C=c_val, kernel="rbf", class_weight=cw, random_state=RANDOM_STATE)
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", CalibratedClassifierCV(svc, cv=3, ensemble=False)),
                ]
            )
            ung_vien["SVM"].append((f"C={c_val}, cw={cw}", pipe))

    for cw in (None, "balanced"):
        pipe_et = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=300, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        )
        ung_vien["ExtraTrees"].append((f"n=300, cw={cw}", pipe_et))

    for lr in (0.05, 0.1):
        for cw in (None, "balanced"):
            pipe_hgb = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            learning_rate=lr,
                            max_iter=200,
                            max_depth=6,
                            class_weight=cw,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            ung_vien["HistGradientBoosting"].append((f"lr={lr}, cw={cw}", pipe_hgb))

    tot_nhat: dict[str, dict[str, object]] = {}
    print("\n=== Validation Selection (Macro F1 + Recall Rotten) ===")
    for ho, ds_ch in ung_vien.items():
        diem_max = -1.0
        for ten_ch, pipe in ds_ch:
            pipe.fit(X_train, y_train)
            pred_val = pipe.predict(X_val)
            mf1 = float(f1_score(y_val, pred_val, labels=LABELS, average="macro", zero_division=0))
            rep = classification_report(y_val, pred_val, labels=LABELS, output_dict=True, zero_division=0)
            rec_rot = float(rep["Rotten"]["recall"])
            diem = mf1 + 0.35 * rec_rot
            print(f"  [{ho}] {ten_ch} -> Val MacroF1={mf1:.4f}, Recall_Rotten={rec_rot:.4f}")
            if diem > diem_max:
                diem_max = diem
                tot_nhat[ho] = {
                    "config": ten_ch,
                    "val_macro_f1": mf1,
                    "val_recall_rotten": rec_rot,
                    "score": diem,
                    "pipeline": pipe,
                }

    vote = VotingClassifier(
        estimators=[(ho, tt["pipeline"]) for ho, tt in tot_nhat.items()],
        voting="soft",
    )
    vote.fit(X_train, y_train)
    pred_v_val = vote.predict(X_val)
    mf1_v = float(f1_score(y_val, pred_v_val, labels=LABELS, average="macro", zero_division=0))
    rep_v = classification_report(y_val, pred_v_val, labels=LABELS, output_dict=True, zero_division=0)
    rec_rot_v = float(rep_v["Rotten"]["recall"])
    tot_nhat["SoftVoting"] = {
        "config": "SVM+ExtraTrees+HistGB",
        "val_macro_f1": mf1_v,
        "val_recall_rotten": rec_rot_v,
        "score": mf1_v + 0.35 * rec_rot_v,
        "pipeline": vote,
    }
    print(f"  [SoftVoting] -> Val MacroF1={mf1_v:.4f}, Recall_Rotten={rec_rot_v:.4f}")

    ho_chon = max(tot_nhat.keys(), key=lambda k: float(tot_nhat[k]["score"]))
    mh_chon = tot_nhat[ho_chon]["pipeline"]

    pred_test = mh_chon.predict(X_test)
    acc_test = float(accuracy_score(y_test, pred_test))
    bal_test = float(balanced_accuracy_score(y_test, pred_test))
    mf1_test = float(f1_score(y_test, pred_test, labels=LABELS, average="macro", zero_division=0))
    cm_test = confusion_matrix(y_test, pred_test, labels=LABELS)
    rep_test = classification_report(y_test, pred_test, labels=LABELS, digits=4, zero_division=0)

    print(f"\n=== Selected Model on Validation: {ho_chon} ({tot_nhat[ho_chon]['config']}) ===")
    print(f"Test Accuracy={acc_test:.4f}, BalancedAcc={bal_test:.4f}, MacroF1={mf1_test:.4f}")
    print("Test Confusion Matrix (rows=true [Fresh, Rotten], cols=pred):")
    print(cm_test)
    print("\nTest Classification Report:")
    print(rep_test)

    DEFAULT_QUALITY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": mh_chon,
            "model_name": ho_chon,
            "best_params": tot_nhat[ho_chon]["config"],
            "feature_columns": QUALITY_FEATURE_COLUMNS,
            "classes": LABELS,
            "random_state": RANDOM_STATE,
            "val_macro_f1": float(tot_nhat[ho_chon]["val_macro_f1"]),
            "val_recall_rotten": float(tot_nhat[ho_chon]["val_recall_rotten"]),
            "test_accuracy": acc_test,
            "test_macro_f1": mf1_test,
        },
        DEFAULT_QUALITY_MODEL_PATH,
    )
    print(f"Saved quality model to {DEFAULT_QUALITY_MODEL_PATH}")

    out_dir = goc / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality_metrics.json").write_text(
        json.dumps(
            {
                "selected_model": ho_chon,
                "best_params": tot_nhat[ho_chon]["config"],
                "val_summary": {
                    k: {
                        "config": v["config"],
                        "val_macro_f1": round(float(v["val_macro_f1"]), 4),
                        "val_recall_rotten": round(float(v["val_recall_rotten"]), 4),
                    }
                    for k, v in tot_nhat.items()
                },
                "test_accuracy": round(acc_test, 4),
                "test_balanced_accuracy": round(bal_test, 4),
                "test_macro_f1": round(mf1_test, 4),
                "test_confusion_matrix": cm_test.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
