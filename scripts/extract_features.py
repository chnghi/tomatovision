from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import cv2
import pandas as pd

from backend.vision.features import FEATURE_COLUMNS, extract_features_with_hybrid_or

LABEL_MAP = {
    "unripe": "UNRIPE",
    "semi_ripe": "SEMI_RIPE",
    "ripe": "RIPE",
}


def verify_splits(df: pd.DataFrame) -> None:
    tap_anh = {
        s: set(df.loc[df["split"] == s, "id_anh"].unique())
        for s in ("train", "val", "test")
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        giao = tap_anh[a] & tap_anh[b]
        if giao:
            raise ValueError(
                f"Data leakage detected between {a} and {b}: {len(giao)} shared id_anh"
            )

    print("=== Split & Class Distribution ===")
    thong_ke = df.groupby(["split", "nhan"]).size().unstack(fill_value=0)
    thong_ke["total_crops"] = thong_ke.sum(axis=1)
    thong_ke["unique_original_images"] = [len(tap_anh[s]) for s in thong_ke.index]
    print(thong_ke)


def main() -> None:
    goc = Path(__file__).resolve().parents[1]
    duong_dan_csv = goc / "data/splits/laboro_objects.csv"
    file_xuat = goc / "outputs/ripeness_features.csv"
    file_xuat.parent.mkdir(parents=True, exist_ok=True)

    ds = pd.read_csv(duong_dan_csv)
    verify_splits(ds)

    ket_qua: list[dict[str, object]] = []
    sl_mask_rong = 0
    sl_thieu_anh = 0
    sl_loi = 0

    t0 = perf_counter()
    tong = len(ds)

    for i, mau in enumerate(ds.itertuples(index=False), start=1):
        duong_dan = goc / mau.anh
        anh = cv2.imread(str(duong_dan))
        if anh is None:
            sl_thieu_anh += 1
            sl_loi += 1
            continue

        try:
            dac_trung, _ = extract_features_with_hybrid_or(anh)
        except ValueError as loi:
            if "zero foreground" in str(loi).lower():
                sl_mask_rong += 1
            sl_loi += 1
            print(f"[WARN] Skipping {mau.anh}: {loi}")
            continue

        ma_anh_cat = Path(mau.anh).stem
        ma_cat = ma_anh_cat.rsplit("_", 1)[-1]

        ban_ghi: dict[str, object] = {
            "image_id": ma_anh_cat,
            "original_image_id": mau.id_anh,
            "crop_id": ma_cat,
            "split": mau.split,
            "ripeness_label": LABEL_MAP[mau.nhan],
            "image_path": mau.anh,
        }
        ban_ghi.update(dac_trung)
        ket_qua.append(ban_ghi)

        if i % 1000 == 0 or i == tong:
            tg = perf_counter() - t0
            print(f"[{i}/{tong}] extracted ({tg:.1f}s)")

    bang_kq = pd.DataFrame(ket_qua)
    so_nan = int(bang_kq[FEATURE_COLUMNS].isna().sum().sum())
    if so_nan > 0:
        raise ValueError(f"Found {so_nan} NaN values in extracted features")

    cot_xuat = [
        "image_id",
        "original_image_id",
        "crop_id",
        "split",
        "ripeness_label",
        "image_path",
        *FEATURE_COLUMNS,
    ]
    bang_kq[cot_xuat].to_csv(file_xuat, index=False, quoting=csv.QUOTE_MINIMAL)

    print(f"\nSaved {len(bang_kq)} rows x {len(FEATURE_COLUMNS)} features to {file_xuat}")
    print(
        f"Missing images: {sl_thieu_anh}, Empty masks: {sl_mask_rong}, "
        f"Errors: {sl_loi}, NaNs: {so_nan}"
    )


if __name__ == "__main__":
    main()
