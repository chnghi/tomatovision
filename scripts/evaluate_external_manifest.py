"""Evaluate frozen RipenessPredictor on an external labeled manifest CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

ALLOWED_LABELS = ("UNRIPE", "SEMI_RIPE", "RIPE", "NON_TOMATO")
EVAL_CLASSES = ["UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen TomatoVision model on an external manifest CSV."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/external/manifest_template.csv",
        help="Path to CSV with columns: image_path,label,lighting,notes",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path

    if not manifest_path.exists():
        print(f"External validation status: PENDING (manifest not found: {manifest_path})")
        return

    df = pd.read_csv(manifest_path)
    if df.empty:
        print(f"External validation status: PENDING (0 labeled samples in {manifest_path.name})")
        return

    invalid = set(df["label"].astype(str)) - set(ALLOWED_LABELS)
    if invalid:
        raise ValueError(f"Unsupported labels in manifest: {invalid}. Allowed: {ALLOWED_LABELS}")

    predictor = RipenessPredictor(DEFAULT_MODEL_PATH)
    y_true = []
    y_pred = []
    for row in df.itertuples(index=False):
        img_path = Path(str(row.image_path))
        if not img_path.is_absolute():
            img_path = root / img_path
        res = predictor.predict_path(img_path, single_crop=True)[0]
        expected = "UNCERTAIN" if row.label == "NON_TOMATO" else str(row.label)
        y_true.append(expected)
        y_pred.append(res["label"])

    print(f"External samples evaluated: {len(y_true)}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro F1: {f1_score(y_true, y_pred, labels=EVAL_CLASSES, average='macro', zero_division=0):.4f}")
    print("\nConfusion Matrix (rows=true, cols=pred):", EVAL_CLASSES)
    print(confusion_matrix(y_true, y_pred, labels=EVAL_CLASSES))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=EVAL_CLASSES, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
