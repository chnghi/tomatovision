"""Generate representative success, failure, and segmentation visualizations."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

matplotlib.use("Agg")


def plot_case_grid(
    rows: list[dict[str, object]],
    title: str,
    out_path: Path,
    predictor: RipenessPredictor,
    root: Path,
) -> None:
    if not rows:
        return
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.8 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, row in enumerate(rows):
        img = cv2.imread(str(root / str(row["image_path"])))
        res = predictor.predict_crop(img, return_visuals=True)
        crop_rgb = cv2.cvtColor(res["crop"], cv2.COLOR_BGR2RGB)
        seg_rgb = cv2.cvtColor(res["segmented"], cv2.COLOR_BGR2RGB)
        mask = res["mask"]

        axes[i, 0].imshow(crop_rgb)
        axes[i, 0].set_title(f"{row['image_id']}\nTrue: {row['true_label']}", fontsize=9)
        axes[i, 1].imshow(mask, cmap="gray")
        axes[i, 1].set_title("HYBRID_OR_GC Mask", fontsize=9)
        axes[i, 2].imshow(seg_rgb)
        axes[i, 2].set_title(
            f"Pred: {res['label']} (p={res['confidence']:.2f})", fontsize=9
        )
        for j in range(3):
            axes[i, j].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    predictor = RipenessPredictor(DEFAULT_MODEL_PATH)

    feat_df = pd.read_csv(root / "outputs/ripeness_features.csv")
    test_df = feat_df[feat_df["split"] == "test"].copy()
    err_df = pd.read_csv(root / "outputs/test_misclassified.csv")
    err_ids = set(err_df["image_id"].tolist())

    # 1. Success cases: 1 per class from test set (not in err_ids)
    success_rows = []
    for cls in ("UNRIPE", "SEMI_RIPE", "RIPE"):
        sub = test_df[(test_df["ripeness_label"] == cls) & (~test_df["image_id"].isin(err_ids))]
        if not sub.empty:
            r = sub.iloc[0]
            success_rows.append(
                {
                    "image_id": r["image_id"],
                    "image_path": r["image_path"],
                    "true_label": r["ripeness_label"],
                }
            )
    plot_case_grid(
        success_rows,
        "Representative Test Success Cases",
        root / "outputs/success_cases.png",
        predictor,
        root,
    )

    # 2. Failure cases: up to 3 representative misclassified test cases (focus on SEMI_RIPE)
    failure_rows = []
    for _, r in err_df.head(3).iterrows():
        failure_rows.append(
            {
                "image_id": r["image_id"],
                "image_path": r["image_path"],
                "true_label": r["ripeness_label"],
            }
        )
    plot_case_grid(
        failure_rows,
        "Representative Test Failure Cases",
        root / "outputs/failure_cases.png",
        predictor,
        root,
    )

    # 3. Demo dataset folder (local, isolated, 2 per class from test)
    demo_dir = root / "outputs/demo_samples"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for cls in ("UNRIPE", "SEMI_RIPE", "RIPE"):
        sub = test_df[test_df["ripeness_label"] == cls].head(2)
        for idx, (_, r) in enumerate(sub.iterrows(), start=1):
            src = root / str(r["image_path"])
            dst = demo_dir / f"{cls.lower()}_{idx}_{src.name}"
            dst.write_bytes(src.read_bytes())

    print("Generated success_cases.png, failure_cases.png, and outputs/demo_samples/")


if __name__ == "__main__":
    main()
