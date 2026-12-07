"""Evaluate real-world generalization on external datasets and multi-tomato scenes."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor


def eval_folder(
    predictor: RipenessPredictor,
    paths: list[Path],
    true_label: str,
) -> dict[str, object]:
    counts: dict[str, int] = {"UNRIPE": 0, "SEMI_RIPE": 0, "RIPE": 0, "UNCERTAIN": 0}
    raw_counts: dict[str, int] = {"UNRIPE": 0, "SEMI_RIPE": 0, "RIPE": 0}
    for p in paths:
        res = predictor.predict_path(p, single_crop=True)[0]
        counts[res["label"]] = counts.get(res["label"], 0) + 1
        raw_lbl = res["raw_label"]
        if raw_lbl in raw_counts:
            raw_counts[raw_lbl] += 1
    n = len(paths)
    return {
        "n": n,
        "true_label": true_label,
        "pred_counts": counts,
        "raw_pred_counts": raw_counts,
        "exact_match_rate": round(counts.get(true_label, 0) / n, 4) if n else 0.0,
        "raw_match_rate": round(raw_counts.get(true_label, 0) / n, 4) if n else 0.0,
        "uncertain_rate": round(counts.get("UNCERTAIN", 0) / n, 4) if n else 0.0,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    predictor = RipenessPredictor(DEFAULT_MODEL_PATH)

    # 1. External dataset: tomato_fruits/Three Classes (Ripe vs Unripe)
    tf_ripe = sorted((root / "data/raw/tomato_fruits/Three Classes/Ripe").glob("*.jpg"))[:100]
    tf_unripe = sorted((root / "data/raw/tomato_fruits/Three Classes/Unripe").glob("*.jpg"))[:93]

    res_tf_ripe = eval_folder(predictor, tf_ripe, "RIPE")
    res_tf_unripe = eval_folder(predictor, tf_unripe, "UNRIPE")

    # 2. External dataset: maturity_detection/Original Dataset (Immature vs Mature)
    md_imm = sorted(
        (root / "data/raw/tomato_maturity_quality/maturity_detection/Original Dataset/Immature").glob("*")
    )[:100]
    md_mat = sorted(
        (root / "data/raw/tomato_maturity_quality/maturity_detection/Original Dataset/Mature").glob("*")
    )[:100]

    res_md_imm = eval_folder(predictor, md_imm, "UNRIPE")
    res_md_mat = eval_folder(predictor, md_mat, "RIPE")

    # 3. Multi-tomato localization check on 20 unseen Laboro test full images (no GT boxes)
    img_df = pd.read_csv(root / "data/splits/laboro_images.csv")
    obj_df = pd.read_csv(root / "data/splits/laboro_objects.csv")
    test_imgs = img_df[img_df["split"] == "test"].head(20)
    gt_counts = obj_df[obj_df["split"] == "test"].groupby("id_anh").size().to_dict()

    loc_rows = []
    for row in test_imgs.itertuples(index=False):
        img = cv2.imread(str(root / row.anh))
        boxes = predictor.find_candidate_bboxes(img)
        gt_n = int(gt_counts.get(row.id_anh, 0))
        loc_rows.append(
            {
                "id_anh": row.id_anh,
                "gt_tomatoes": gt_n,
                "detected_regions": len(boxes),
                "abs_count_error": abs(len(boxes) - gt_n),
            }
        )
    loc_df = pd.DataFrame(loc_rows)

    summary = {
        "tomato_fruits_Ripe": res_tf_ripe,
        "tomato_fruits_Unripe": res_tf_unripe,
        "maturity_detection_Immature": res_md_imm,
        "maturity_detection_Mature": res_md_mat,
        "multi_tomato_localization_20_test_images": {
            "mean_gt_tomatoes": round(float(loc_df["gt_tomatoes"].mean()), 2),
            "mean_detected_regions": round(float(loc_df["detected_regions"].mean()), 2),
            "mean_abs_count_error": round(float(loc_df["abs_count_error"].mean()), 2),
            "exact_count_matches": int((loc_df["abs_count_error"] == 0).sum()),
        },
    }
    (root / "outputs/real_world_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
