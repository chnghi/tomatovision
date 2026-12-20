from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor

LABEL_MAP = {
    "unripe": "UNRIPE",
    "semi_ripe": "SEMI_RIPE",
    "ripe": "RIPE",
}


def run_unseen_test_verification(n_per_class: int = 3) -> None:
    goc = Path(__file__).resolve().parents[1]
    bo_du_doan = RipenessPredictor(DEFAULT_MODEL_PATH)
    ds = pd.read_csv(goc / "data/splits/laboro_objects.csv")
    tap_test = ds[ds["split"] == "test"]

    print(
        f"Loaded model: {bo_du_doan.model_name} | "
        f"Features: {len(bo_du_doan.feature_columns)} | "
        f"Classes: {bo_du_doan.classes}"
    )

    ds_mau = pd.concat(
        [tap_test[tap_test["nhan"] == nhan].head(n_per_class) for nhan in ("unripe", "semi_ripe", "ripe")],
        ignore_index=True,
    )

    sl_dung = 0
    print("\n=== Unseen Test Crop Inference ===")
    for mau in ds_mau.itertuples(index=False):
        duong_dan = goc / mau.anh
        kq = bo_du_doan.predict_path(duong_dan, single_crop=True)[0]
        nhan_that = LABEL_MAP[mau.nhan]
        nhan_du_doan = kq["label"]
        sl_dung += int(nhan_du_doan == nhan_that)
        chuoi_xs = ", ".join(f"{k}:{v:.2f}" for k, v in kq["probabilities"].items())
        print(
            f"  {Path(mau.anh).name:<18} | True={nhan_that:<9} | "
            f"Pred={nhan_du_doan:<9} | [{chuoi_xs}]"
        )
    print(f"Sample accuracy: {sl_dung}/{len(ds_mau)}")

    ds_anh_goc = pd.read_csv(goc / "data/splits/laboro_images.csv")
    anh_test = ds_anh_goc[ds_anh_goc["split"] == "test"].iloc[0]
    duong_dan_goc = goc / anh_test["anh"]
    ket_qua_nhieu = bo_du_doan.predict_path(duong_dan_goc, single_crop=False)
    print(f"\n=== Unseen Full Image Multi-Tomato Inference ({Path(duong_dan_goc).name}) ===")
    print(f"Detected candidate regions: {len(ket_qua_nhieu)}")
    for i, kq in enumerate(ket_qua_nhieu[:10], start=1):
        print(
            f"  Region {i}: bbox={kq['bbox']} -> {kq['label']} "
            f"(p={kq['probabilities'][kq['label']]:.2f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tomato ripeness inference CLI")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument(
        "--single-crop",
        action="store_true",
        help="Treat the input image as a single tomato crop",
    )
    tham_so = parser.parse_args()

    if tham_so.image is None:
        run_unseen_test_verification()
        return

    bo_du_doan = RipenessPredictor(DEFAULT_MODEL_PATH)
    ket_qua = bo_du_doan.predict_path(tham_so.image, single_crop=tham_so.single_crop)
    for i, kq in enumerate(ket_qua, start=1):
        print(f"[{i}] bbox={kq['bbox']} -> {kq['label']} | probs={kq['probabilities']}")


if __name__ == "__main__":
    main()
