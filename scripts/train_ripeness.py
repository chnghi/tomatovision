from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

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
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.vision.features import FEATURE_COLUMNS

matplotlib.use("Agg")

RANDOM_STATE = 42
LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]


def build_candidates() -> dict[str, list[tuple[str, Pipeline]]]:
    ung_vien: dict[str, list[tuple[str, Pipeline]]] = {
        "KNN": [],
        "SVM": [],
        "RandomForest": [],
        "ExtraTrees": [],
        "HistGradientBoosting": [],
    }

    for k in (9, 15, 21):
        for trong_so in ("uniform", "distance"):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=k, weights=trong_so)),
                ]
            )
            ung_vien["KNN"].append((f"k={k}, weights={trong_so}", pipe))

    for gia_tri_c in (1.0, 3.0, 5.0):
        for trong_so_lop in (None, "balanced"):
            svc_goc = SVC(
                C=gia_tri_c,
                kernel="rbf",
                class_weight=trong_so_lop,
                random_state=RANDOM_STATE,
            )
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", CalibratedClassifierCV(svc_goc, cv=3, ensemble=False)),
                ]
            )
            ung_vien["SVM"].append((f"C={gia_tri_c}, class_weight={trong_so_lop}", pipe))

    for do_sau in (None, 18):
        for trong_so_lop in (None, "balanced", "balanced_subsample"):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=do_sau,
                            class_weight=trong_so_lop,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            ung_vien["RandomForest"].append(
                (f"n=300, max_depth={do_sau}, class_weight={trong_so_lop}", pipe)
            )

    for do_sau in (None, 20):
        for trong_so_lop in (None, "balanced"):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        ExtraTreesClassifier(
                            n_estimators=300,
                            max_depth=do_sau,
                            class_weight=trong_so_lop,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            ung_vien["ExtraTrees"].append(
                (f"n=300, max_depth={do_sau}, class_weight={trong_so_lop}", pipe)
            )

    for toc_do_hoc in (0.05, 0.1):
        for trong_so_lop in (None, "balanced"):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            learning_rate=toc_do_hoc,
                            max_iter=250,
                            max_depth=8,
                            class_weight=trong_so_lop,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            ung_vien["HistGradientBoosting"].append(
                (f"lr={toc_do_hoc}, max_iter=250, class_weight={trong_so_lop}", pipe)
            )

    return ung_vien


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_time_ms: float,
) -> dict[str, object]:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    bao_cao = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
        ),
        "semi_ripe_recall": float(bao_cao["SEMI_RIPE"]["recall"]),
        "pred_time_total_ms": float(pred_time_ms),
        "pred_time_per_sample_ms": float(pred_time_ms / len(y_true)),
        "confusion_matrix": cm.tolist(),
        "classification_report": bao_cao,
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(LABELS)),
        yticks=np.arange(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    nguong_mau = cm.max() / 2.0 if cm.size else 0.0
    tong_hang = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ty_le = (cm[i, j] / tong_hang[i, 0] * 100.0) if tong_hang[i, 0] > 0 else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({ty_le:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > nguong_mau else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    goc = Path(__file__).resolve().parents[1]
    file_dt = goc / "outputs/ripeness_features.csv"
    thu_muc_kq = goc / "outputs"
    thu_muc_mh = goc / "models"
    thu_muc_kq.mkdir(parents=True, exist_ok=True)
    thu_muc_mh.mkdir(parents=True, exist_ok=True)

    ds = pd.read_csv(file_dt)

    tap_anh = {
        s: set(ds.loc[ds["split"] == s, "original_image_id"].unique())
        for s in ("train", "val", "test")
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if tap_anh[a] & tap_anh[b]:
            raise ValueError(f"Group leakage detected between {a} and {b}")

    tap_train = ds[ds["split"] == "train"].reset_index(drop=True)
    tap_val = ds[ds["split"] == "val"].reset_index(drop=True)
    tap_test = ds[ds["split"] == "test"].reset_index(drop=True)

    X_train = tap_train[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = tap_train["ripeness_label"].to_numpy()
    X_val = tap_val[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_val = tap_val["ripeness_label"].to_numpy()
    X_test = tap_test[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = tap_test["ripeness_label"].to_numpy()

    ung_vien = build_candidates()
    tot_nhat_moi_ho: dict[str, dict[str, object]] = {}
    bang_so_sanh: list[dict[str, object]] = []

    print("=== Model Selection on Validation Set (Macro F1 & Balanced Acc) ===")
    for ho_mh, ds_cau_hinh in ung_vien.items():
        diem_cao_nhat = -1.0
        val_f1_tot = -1.0
        val_bal_tot = -1.0
        val_semi_tot = -1.0
        ten_ch_tot = ""
        pipe_tot: Pipeline | None = None

        for ten_ch, pipe in ds_cau_hinh:
            pipe.fit(X_train, y_train)
            du_doan_val = pipe.predict(X_val)
            val_f1 = float(
                f1_score(y_val, du_doan_val, labels=LABELS, average="macro", zero_division=0)
            )
            val_bal = float(balanced_accuracy_score(y_val, du_doan_val))
            bao_cao_val = classification_report(
                y_val, du_doan_val, labels=LABELS, output_dict=True, zero_division=0
            )
            val_semi = float(bao_cao_val["SEMI_RIPE"]["recall"])
            # Ưu tiên Macro F1 trên Validation và dùng Balanced Accuracy để phá vỡ thế hòa
            diem_chon = val_f1 + 0.05 * val_bal
            print(
                f"  [{ho_mh}] {ten_ch} -> val Macro F1={val_f1:.4f}, "
                f"BalAcc={val_bal:.4f}, SEMI_RIPE_Rec={val_semi:.4f}"
            )
            if diem_chon > diem_cao_nhat:
                diem_cao_nhat = diem_chon
                val_f1_tot = val_f1
                val_bal_tot = val_bal
                val_semi_tot = val_semi
                ten_ch_tot = ten_ch
                pipe_tot = pipe

        assert pipe_tot is not None
        tot_nhat_moi_ho[ho_mh] = {
            "config": ten_ch_tot,
            "val_macro_f1": val_f1_tot,
            "val_bal_acc": val_bal_tot,
            "val_semi_rec": val_semi_tot,
            "pipeline": pipe_tot,
        }

    top3_mo_hinh = sorted(
        [(k, v) for k, v in tot_nhat_moi_ho.items() if k != "KNN"],
        key=lambda kv: float(kv[1]["val_macro_f1"]),
        reverse=True,
    )[:3]
    bo_vote = VotingClassifier(
        estimators=[(ten, tt["pipeline"]) for ten, tt in top3_mo_hinh],
        voting="soft",
    )
    bo_vote.fit(X_train, y_train)
    vote_val_pred = bo_vote.predict(X_val)
    vote_val_f1 = float(
        f1_score(y_val, vote_val_pred, labels=LABELS, average="macro", zero_division=0)
    )
    vote_val_bal = float(balanced_accuracy_score(y_val, vote_val_pred))
    vote_val_rep = classification_report(
        y_val, vote_val_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    vote_val_semi = float(vote_val_rep["SEMI_RIPE"]["recall"])
    print(
        f"  [SoftVotingTop3] ({'+'.join(n for n, _ in top3_mo_hinh)}) -> "
        f"val Macro F1={vote_val_f1:.4f}, BalAcc={vote_val_bal:.4f}, "
        f"SEMI_RIPE_Rec={vote_val_semi:.4f}"
    )
    tot_nhat_moi_ho["SoftVotingTop3"] = {
        "config": "+".join(n for n, _ in top3_mo_hinh),
        "val_macro_f1": vote_val_f1,
        "val_bal_acc": vote_val_bal,
        "val_semi_rec": vote_val_semi,
        "pipeline": bo_vote,
    }

    for ho_mh, tt in tot_nhat_moi_ho.items():
        pipe = tt["pipeline"]
        t0 = perf_counter()
        du_doan_test = pipe.predict(X_test)
        tg_ms = (perf_counter() - t0) * 1000.0
        chi_so_test = evaluate_predictions(y_test, du_doan_test, tg_ms)
        tt["test_metrics"] = chi_so_test
        tt["test_pred"] = du_doan_test

        bang_so_sanh.append(
            {
                "Model": ho_mh,
                "Best_Params": tt["config"],
                "Val_Macro_F1": round(float(tt["val_macro_f1"]), 4),
                "Val_Bal_Acc": round(float(tt["val_bal_acc"]), 4),
                "Val_SEMI_RIPE_Recall": round(float(tt["val_semi_rec"]), 4),
                "Test_Accuracy": round(chi_so_test["accuracy"], 4),
                "Test_Balanced_Accuracy": round(chi_so_test["balanced_accuracy"], 4),
                "Test_Macro_F1": round(chi_so_test["macro_f1"], 4),
                "Test_Weighted_F1": round(chi_so_test["weighted_f1"], 4),
                "Test_SEMI_RIPE_Recall": round(chi_so_test["semi_ripe_recall"], 4),
                "Test_Pred_Time_ms": round(chi_so_test["pred_time_total_ms"], 2),
                "Test_Pred_ms_per_sample": round(
                    chi_so_test["pred_time_per_sample_ms"], 4
                ),
            }
        )

        save_confusion_matrix_plot(
            np.array(chi_so_test["confusion_matrix"]),
            f"{ho_mh} Test Confusion Matrix",
            thu_muc_kq / f"confusion_matrix_{ho_mh.lower()}.png",
        )

    ho_tot_nhat = max(
        tot_nhat_moi_ho.keys(),
        key=lambda k: float(tot_nhat_moi_ho[k]["val_macro_f1"])
        + 0.05 * float(tot_nhat_moi_ho[k]["val_bal_acc"]),
    )
    mo_hinh_chon = tot_nhat_moi_ho[ho_tot_nhat]
    pipe_chon = mo_hinh_chon["pipeline"]

    save_confusion_matrix_plot(
        np.array(mo_hinh_chon["test_metrics"]["confusion_matrix"]),
        f"Best Model ({ho_tot_nhat}) Test Confusion Matrix",
        thu_muc_kq / "confusion_matrix.png",
    )

    df_so_sanh = pd.DataFrame(bang_so_sanh)
    df_so_sanh.to_csv(thu_muc_kq / "model_comparison.csv", index=False)
    print("\n=== Test Set Comparison (Selected by Val Macro F1) ===")
    print(df_so_sanh.to_string(index=False))
    print(
        f"\nSelected Best Model: {ho_tot_nhat} ({mo_hinh_chon['config']}) "
        f"[Val Macro F1 = {mo_hinh_chon['val_macro_f1']:.4f}]"
    )

    duong_dan_mh = thu_muc_mh / "ripeness_best_model.joblib"
    joblib.dump(
        {
            "model": pipe_chon,
            "model_name": ho_tot_nhat,
            "best_params": mo_hinh_chon["config"],
            "feature_columns": FEATURE_COLUMNS,
            "classes": LABELS,
            "random_state": RANDOM_STATE,
            "val_macro_f1": float(mo_hinh_chon["val_macro_f1"]),
            "use_grabcut": True,
        },
        duong_dan_mh,
    )
    print(f"Saved best model bundle to {duong_dan_mh}")

    xs_test = pipe_chon.predict_proba(X_test)
    ds_lop_mh = list(pipe_chon.classes_)
    du_doan_cuoi = mo_hinh_chon["test_pred"]
    mat_na_sai = du_doan_cuoi != y_test
    df_sai = tap_test.loc[
        mat_na_sai,
        [
            "image_id",
            "original_image_id",
            "crop_id",
            "ripeness_label",
            "image_path",
            "red_ratio",
            "green_ratio",
            "yellow_orange_ratio",
            "lab_a_mean",
            "hsv_h_circular_mean_deg",
        ],
    ].copy()
    df_sai["predicted_label"] = du_doan_cuoi[mat_na_sai]
    for ten_lop in LABELS:
        chi_muc_lop = ds_lop_mh.index(ten_lop)
        df_sai[f"prob_{ten_lop}"] = np.round(xs_test[mat_na_sai, chi_muc_lop], 4)
    df_sai.to_csv(thu_muc_kq / "test_misclassified.csv", index=False)

    tong_ket_json = {
        "best_model": ho_tot_nhat,
        "best_params": mo_hinh_chon["config"],
        "selection_criterion": "val_macro_f1 + 0.05*val_bal_acc",
        "num_features": len(FEATURE_COLUMNS),
        "splits": {
            s: {
                "crops": int((ds["split"] == s).sum()),
                "original_images": int(len(tap_anh[s])),
                "class_counts": ds.loc[ds["split"] == s, "ripeness_label"]
                .value_counts()
                .to_dict(),
            }
            for s in ("train", "val", "test")
        },
        "models": {
            ho: {
                "best_params": tt["config"],
                "val_macro_f1": tt["val_macro_f1"],
                "val_bal_acc": tt["val_bal_acc"],
                "val_semi_rec": tt["val_semi_rec"],
                "test_metrics": tt["test_metrics"],
            }
            for ho, tt in tot_nhat_moi_ho.items()
        },
    }
    (thu_muc_kq / "classification_metrics.json").write_text(
        json.dumps(tong_ket_json, indent=2), encoding="utf-8"
    )
    print("\n=== Best Model Classification Report (Test Set) ===")
    print(
        classification_report(
            y_test,
            du_doan_cuoi,
            labels=LABELS,
            digits=4,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
