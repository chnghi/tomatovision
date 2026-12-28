"""Filter, deduplicate (exact + near-duplicate Hamming <= 4), include profnourasemary,
balance, and apply YOLO black-background masking matching inference (deep_quality.py).

Inputs:
  - data/splits/external_quality_crops.csv (3 YOLO field datasets)
  - data/external/staging/kaggle_profnourasemary_tomato_dataset/Tomato Data set/
    (Dataset anotations.xls + Manualy Segmented/)

Outputs:
  - data/splits/external_quality_clean.csv (full clean deduplicated manifest)
  - data/processed/external_quality_balanced/{train,val,test}/{Fresh,Rotten}/
    (black-background masked crops matching inference, balanced train 1.5:1)
  - outputs/external_quality_clean_report.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import xlrd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import _cat_va_che_nen_crop
from backend.vision.deep_seg import phan_doan_deep

IN_CSV = ROOT / "data/splits/external_quality_crops.csv"
PROFNOURA_DIR = (
    ROOT / "data/external/staging/kaggle_profnourasemary_tomato_dataset/Tomato Data set"
)
OUT_CSV = ROOT / "data/splits/external_quality_clean.csv"
OUT_BAL_DIR = ROOT / "data/processed/external_quality_balanced"
OUT_REPORT = ROOT / "outputs/external_quality_clean_report.json"

MIN_DIM = 32
MIN_ASPECT = 0.33
MAX_ASPECT = 3.0
MIN_LAPLACIAN_VAR = 20.0
MIN_MEAN_V = 25.0
MAX_MEAN_V = 245.0
NEAR_DUP_HAMMING = 4
FRESH_TO_ROTTEN_CAP = 1.5
RANDOM_STATE = 42

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def assign_split(group_key: str) -> str:
    bucket = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def compute_dhash_u64(img: np.ndarray) -> np.uint64:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(b)
    return np.uint64(bits)


def hamming_distances(target: np.uint64, arr: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(arr, target)
    bytes_view = xor.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT[bytes_view].sum(axis=1)


def map_disease_group(original_class: str, quality_label: str) -> str:
    c = original_class.strip().lower().replace("-", "_").replace(" ", "_")
    if quality_label == "Fresh":
        if "unripe" in c:
            return "fresh_unripe"
        if "half" in c or "semi" in c:
            return "fresh_semi_ripe"
        if "ripe" in c:
            return "fresh_ripe"
        return "fresh_healthy"
    for key, grp in (
        ("anthracnose", "anthracnose"),
        ("blossom", "blossom_end_rot"),
        ("late_blight", "late_blight"),
        ("mold", "mold"),
        ("crack", "fruit_cracking"),
        ("catface", "catfaced"),
        ("wilt", "spotted_wilt_virus"),
        ("scald", "sun_scald"),
        ("worm", "fruitworm"),
        ("stem", "stem_end_rot"),
    ):
        if key in c:
            return grp
    return "rotten_defective"


def load_profnourasemary_rows() -> list[dict]:
    xls_path = PROFNOURA_DIR / "Dataset anotations.xls"
    seg_dir = PROFNOURA_DIR / "Manualy Segmented"
    if not xls_path.exists() or not seg_dir.exists():
        return []

    # Map lowercase stem -> actual file path inside Manualy Segmented
    file_map = {p.stem.lower(): p for p in seg_dir.iterdir() if p.is_file()}
    wb = xlrd.open_workbook(str(xls_path))
    sh = wb.sheet_by_name("Annotations")

    rows: list[dict] = []
    for r in range(4, sh.nrows):
        name = str(sh.cell_value(r, 3)).strip()
        side_case = str(sh.cell_value(r, 5)).strip().lower()
        if not name or side_case not in ("clear", "defected"):
            continue
        img_path = file_map.get(name.lower())
        if img_path is None:
            continue
        ripeness = str(sh.cell_value(r, 4)).strip().lower() or "ripe"
        symptom = str(sh.cell_value(r, 6)).strip() or str(sh.cell_value(r, 9)).strip()
        quality = "Fresh" if side_case == "clear" else "Rotten"
        raw_cls = f"{ripeness}_clear" if quality == "Fresh" else (symptom or "defected")
        # Group by fruit ID (e.g. T0001 from T0001_S1) so all 4 sides stay in one split.
        fruit_id = name.split("_")[0].upper()
        group_key = f"profnourasemary:{fruit_id}"
        rows.append(
            {
                "source_dataset": "kaggle_profnourasemary_tomato_dataset",
                "original_image_key": group_key,
                "original_class": raw_cls,
                "quality_label": quality,
                "split": assign_split(group_key),
                "crop_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                "pre_segmented": True,
            }
        )
    return rows


def main() -> None:
    df = pd.read_csv(IN_CSV)
    df["pre_segmented"] = False
    noura_rows = load_profnourasemary_rows()
    if noura_rows:
        df = pd.concat([df, pd.DataFrame(noura_rows)], ignore_index=True)

    stats: dict[str, object] = {
        "raw_total": int(len(df)),
        "profnourasemary_loaded": len(noura_rows),
        "dropped_unreadable": 0,
        "dropped_tiny_or_strip": 0,
        "dropped_blurry": 0,
        "dropped_exposure": 0,
        "dropped_near_dup_same_label": 0,
        "dropped_near_dup_conflict": 0,
        "dropped_yolo_empty_mask": 0,
    }

    kept_rows: list[dict] = []
    for r in df.itertuples(index=False):
        p = ROOT / r.crop_path
        img = cv2.imread(str(p))
        if img is None or img.size == 0:
            stats["dropped_unreadable"] = int(stats["dropped_unreadable"]) + 1
            continue
        h, w = img.shape[:2]
        aspect = w / float(max(h, 1))
        if min(h, w) < MIN_DIM or aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            stats["dropped_tiny_or_strip"] = int(stats["dropped_tiny_or_strip"]) + 1
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < MIN_LAPLACIAN_VAR:
            stats["dropped_blurry"] = int(stats["dropped_blurry"]) + 1
            continue

        # For pre-segmented black-background images, measure exposure on foreground pixels only.
        hsv_v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
        if getattr(r, "pre_segmented", False):
            fg_vals = hsv_v[np.any(img > 10, axis=2)]
            mean_v = float(fg_vals.mean()) if fg_vals.size else 0.0
        else:
            mean_v = float(hsv_v.mean())
        if mean_v < MIN_MEAN_V or mean_v > MAX_MEAN_V:
            stats["dropped_exposure"] = int(stats["dropped_exposure"]) + 1
            continue

        dhash_u64 = compute_dhash_u64(img)
        kept_rows.append(
            {
                "source_dataset": r.source_dataset,
                "original_image_key": r.original_image_key,
                "original_class": r.original_class,
                "quality_label": r.quality_label,
                "disease_group": map_disease_group(r.original_class, r.quality_label),
                "split": r.split,
                "crop_path": r.crop_path,
                "pre_segmented": bool(getattr(r, "pre_segmented", False)),
                "width": w,
                "height": h,
                "laplacian_var": round(lap_var, 2),
                "mean_v": round(mean_v, 1),
                "dhash": f"{int(dhash_u64):016x}",
                "dhash_u64": dhash_u64,
            }
        )

    clean = pd.DataFrame(kept_rows)
    # Sort sharpest & largest first so deduplication keeps the highest-quality representative.
    clean["area"] = clean["width"] * clean["height"]
    clean = clean.sort_values(["area", "laplacian_var"], ascending=[False, False]).reset_index(drop=True)

    # Near-duplicate deduplication (Hamming <= 4) across ALL splits & sources.
    kept_hashes: list[np.uint64] = []
    kept_labels: list[str] = []
    kept_indices: list[int] = []
    conflict_drop_kept: set[int] = set()

    for idx, r in enumerate(clean.itertuples(index=False)):
        h_val = np.uint64(r.dhash_u64)
        if kept_hashes:
            dists = hamming_distances(h_val, np.asarray(kept_hashes, dtype=np.uint64))
            matches = np.where(dists <= NEAR_DUP_HAMMING)[0]
            if matches.size > 0:
                matched_labels = {kept_labels[m] for m in matches}
                if r.quality_label in matched_labels and len(matched_labels) == 1:
                    stats["dropped_near_dup_same_label"] = int(stats["dropped_near_dup_same_label"]) + 1
                else:
                    stats["dropped_near_dup_conflict"] = int(stats["dropped_near_dup_conflict"]) + 1
                    for m in matches:
                        conflict_drop_kept.add(kept_indices[m])
                continue
        kept_hashes.append(h_val)
        kept_labels.append(r.quality_label)
        kept_indices.append(idx)

    final_idx = [i for i in kept_indices if i not in conflict_drop_kept]
    stats["dropped_near_dup_conflict"] = int(stats["dropped_near_dup_conflict"]) + len(conflict_drop_kept)
    clean = clean.iloc[final_idx].drop(columns=["area", "dhash_u64"]).reset_index(drop=True)
    stats["clean_total"] = int(len(clean))

    # Verify zero group leakage across splits.
    splits_keys = {
        s: set(clean.loc[clean["split"] == s, "original_image_key"])
        for s in ("train", "val", "test")
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (splits_keys[a] & splits_keys[b]), f"Group leakage between {a} and {b}"

    # Select balanced train split (1.5x Fresh : 1x Rotten, stratified across Fresh subgroups).
    rng = np.random.default_rng(RANDOM_STATE)
    tr_rotten = clean[(clean["split"] == "train") & (clean["quality_label"] == "Rotten")]
    tr_fresh = clean[(clean["split"] == "train") & (clean["quality_label"] == "Fresh")]
    target_fresh = min(len(tr_fresh), int(round(len(tr_rotten) * FRESH_TO_ROTTEN_CAP)))

    selected_fresh_idx: list[int] = []
    groups = list(tr_fresh.groupby("disease_group"))
    remaining = target_fresh
    quotas: dict[str, int] = {}
    for gname, gdf in sorted(groups, key=lambda kv: len(kv[1])):
        share = max(1, remaining // max(1, len(groups) - len(quotas)))
        take = min(len(gdf), share)
        quotas[gname] = take
        remaining -= take
    for gname, gdf in groups:
        chosen = rng.choice(gdf.index.to_numpy(), size=quotas[gname], replace=False).tolist()
        selected_fresh_idx.extend(chosen)

    bal_train_idx = set(tr_rotten.index.tolist()) | set(selected_fresh_idx)
    clean["in_balanced_train"] = clean.index.isin(bal_train_idx)

    # Export masked crops matching inference (deep_quality.py) into external_quality_balanced/.
    if OUT_BAL_DIR.exists():
        shutil.rmtree(OUT_BAL_DIR)

    exported_mask_ok: list[bool] = []
    total_to_export = int(((clean["split"] != "train") | (clean["in_balanced_train"])).sum())
    done_cnt = 0
    for r in clean.itertuples(index=False):
        if r.split == "train" and not r.in_balanced_train:
            exported_mask_ok.append(False)
            continue
        done_cnt += 1
        src = ROOT / r.crop_path
        img = cv2.imread(str(src))
        if img is None:
            exported_mask_ok.append(False)
            continue

        if r.pre_segmented:
            # profnourasemary Manualy Segmented uses white background; flood-fill border white to black.
            white = np.all(img >= 240, axis=2).astype(np.uint8) * 255
            h_i, w_i = white.shape
            ff = white.copy()
            ff_mask = np.zeros((h_i + 2, w_i + 2), dtype=np.uint8)
            for sx, sy in ((0, 0), (w_i - 1, 0), (0, h_i - 1), (w_i - 1, h_i - 1)):
                if ff[sy, sx] == 255:
                    cv2.floodFill(ff, ff_mask, (sx, sy), 128)
            fg_mask = np.where(ff == 128, 0, 255).astype(np.uint8)
            masked_crop = _cat_va_che_nen_crop(img, fg_mask, pad_ratio=0.08)
        else:
            # Segment tomato with YOLO11n-seg-tomato and black-mask background to match inference.
            mask = phan_doan_deep(img, conf=0.20)
            if int(np.count_nonzero(mask)) < 25:
                stats["dropped_yolo_empty_mask"] = int(stats["dropped_yolo_empty_mask"]) + 1
                exported_mask_ok.append(False)
                continue
            masked_crop = _cat_va_che_nen_crop(img, mask, pad_ratio=0.08)

        dst_dir = OUT_BAL_DIR / r.split / r.quality_label
        dst_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{r.source_dataset}_{src.stem}.jpg"
        cv2.imwrite(str(dst_dir / out_name), masked_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        exported_mask_ok.append(True)
        if done_cnt % 1000 == 0 or done_cnt == total_to_export:
            print(f"YOLO-masked {done_cnt}/{total_to_export} (empty dropped: {stats['dropped_yolo_empty_mask']})")

    clean["exported_masked"] = exported_mask_ok
    clean.to_csv(OUT_CSV, index=False)

    exp_df = clean[clean["exported_masked"]]
    stats["exported_masked_total"] = int(len(exp_df))
    stats["exported_by_split"] = {
        s: exp_df[exp_df["split"] == s]["quality_label"].value_counts().to_dict()
        for s in ("train", "val", "test")
    }
    stats["exported_train_by_disease_group"] = (
        exp_df[exp_df["split"] == "train"]["disease_group"].value_counts().to_dict()
    )
    stats["exported_test_by_disease_group"] = (
        exp_df[exp_df["split"] == "test"]["disease_group"].value_counts().to_dict()
    )

    OUT_REPORT.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
