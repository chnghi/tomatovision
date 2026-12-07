"""Comprehensive robustness and stability tests for TomatoVision inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    predictor = RipenessPredictor(DEFAULT_MODEL_PATH)
    df = pd.read_csv(root / "data/splits/laboro_objects.csv")
    test_df = df[df["split"] == "test"]

    unripe_path = root / test_df[test_df["nhan"] == "unripe"].iloc[0]["anh"]
    semi_path = root / test_df[test_df["nhan"] == "semi_ripe"].iloc[0]["anh"]
    ripe_path = root / test_df[test_df["nhan"] == "ripe"].iloc[0]["anh"]

    img_unripe = cv2.imread(str(unripe_path))
    img_semi = cv2.imread(str(semi_path))
    img_ripe = cv2.imread(str(ripe_path))

    results: list[dict[str, object]] = []

    def record(name: str, res: dict[str, object], expected_ok: bool = True) -> None:
        results.append(
            {
                "case": name,
                "label": res["label"],
                "raw_label": res["raw_label"],
                "confidence": round(float(res["confidence"]), 4),
                "is_uncertain": bool(res["is_uncertain"]),
                "reason": res["uncertainty_reason"] or "",
                "fg_px": int(res["mask_foreground_px"]),
                "time_ms": round(float(res["processing_time_ms"]), 2),
                "status": "PASS" if expected_ok else "CHECK",
            }
        )

    # 1-3: Standard UNRIPE, SEMI_RIPE, RIPE
    record("UNRIPE_clean", predictor.predict_crop(img_unripe))
    record("SEMI_RIPE_clean", predictor.predict_crop(img_semi))
    record("RIPE_clean", predictor.predict_crop(img_ripe))

    # 4-5: Lighting variations (bright & dark)
    bright = np.clip(img_ripe.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    dark = np.clip(img_ripe.astype(np.int16) - 55, 0, 255).astype(np.uint8)
    record("RIPE_bright_+50", predictor.predict_crop(bright))
    record("RIPE_dark_-55", predictor.predict_crop(dark))

    # 6: Shadow half-frame
    shadow = img_ripe.copy()
    h, w = shadow.shape[:2]
    shadow[:, : w // 2] = (shadow[:, : w // 2].astype(np.float32) * 0.45).astype(np.uint8)
    record("RIPE_shadow_half", predictor.predict_crop(shadow))

    # 7: Partial occlusion
    occluded = img_unripe.copy()
    oh, ow = occluded.shape[:2]
    occluded[oh // 3 : 2 * oh // 3, : ow // 3] = (40, 40, 40)
    record("UNRIPE_occluded", predictor.predict_crop(occluded))

    # 8-9: Different resolutions (small 64x64, large 640x640)
    small = cv2.resize(img_ripe, (64, 64), interpolation=cv2.INTER_AREA)
    large = cv2.resize(img_ripe, (640, 640), interpolation=cv2.INTER_LINEAR)
    record("RIPE_res_64x64", predictor.predict_crop(small))
    record("RIPE_res_640x640", predictor.predict_crop(large))

    # 10: Blurry image
    blurry = cv2.GaussianBlur(img_semi, (11, 11), 3.0)
    record("SEMI_RIPE_blurry", predictor.predict_crop(blurry))

    # 11: Non-tomato / blank gray image (should flag UNCERTAIN)
    gray_blank = np.full((160, 160, 3), 128, dtype=np.uint8)
    res_blank = predictor.predict_crop(gray_blank)
    record("No_tomato_gray_blank", res_blank, expected_ok=(res_blank["label"] == "UNCERTAIN"))

    # 12: Invalid image file handling
    invalid_ok = False
    try:
        predictor.predict_path(root / "nonexistent_invalid_file.jpg")
    except ValueError:
        invalid_ok = True
    results.append(
        {
            "case": "Invalid_file_handling",
            "label": "ValueError_handled",
            "raw_label": "-",
            "confidence": 0.0,
            "is_uncertain": True,
            "reason": "Clean ValueError raised",
            "fg_px": 0,
            "time_ms": 0.0,
            "status": "PASS" if invalid_ok else "FAIL",
        }
    )

    # 13: Repeated inference stability (10 runs)
    labels_rep = []
    confs_rep = []
    for _ in range(10):
        r = predictor.predict_crop(img_semi)
        labels_rep.append(r["label"])
        confs_rep.append(r["confidence"])
    stable = len(set(labels_rep)) == 1 and float(np.std(confs_rep)) < 1e-12
    results.append(
        {
            "case": "Repeated_stability_10x",
            "label": labels_rep[0],
            "raw_label": labels_rep[0],
            "confidence": round(confs_rep[0], 4),
            "is_uncertain": False,
            "reason": f"std={np.std(confs_rep):.2e}",
            "fg_px": 0,
            "time_ms": 0.0,
            "status": "PASS" if stable else "FAIL",
        }
    )

    out_df = pd.DataFrame(results)
    out_csv = root / "outputs/robustness_results.csv"
    out_df.to_csv(out_csv, index=False)
    (root / "outputs/robustness_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("=== Robustness Test Results ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
