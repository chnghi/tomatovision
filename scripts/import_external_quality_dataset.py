"""Extract, crop (for YOLO labels), map classes to Fresh/Rotten, and split by image stem.

Usage:
  1. Download dataset ZIP(s) into `data/external/downloads/` (e.g., from Roboflow Universe,
     Mendeley TFDD, or Kaggle).
  2. Run:
       python scripts/import_external_quality_dataset.py
  3. Outputs:
     - Sorted crops/images in `data/processed/external_quality/{train,val,test}/{Fresh,Rotten}/`
     - Full manifest with original class and source in `data/splits/external_quality_crops.csv`
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS_DIR = ROOT / "data/external/downloads"
STAGING_DIR = ROOT / "data/external/staging"
OUT_IMG_DIR = ROOT / "data/processed/external_quality"
OUT_CSV = ROOT / "data/splits/external_quality_crops.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

FRESH_TOKENS = (
    "fresh",
    "healthy",
    "good",
    "ripe",
    "unripe",
    "half_ripe",
    "semi_ripe",
    "turning",
    "normal",
)
ROTTEN_TOKENS = (
    "rotten",
    "rot",
    "defect",
    "damaged",
    "damage",
    "mold",
    "mould",
    "anthracnose",
    "blossom",
    "crack",
    "blight",
    "worm",
    "spot",
    "scald",
    "bruise",
    "fung",
    "bad",
    "disease",
    "old",
    "catface",
    "virus",
    "wilt",
)


def map_label_to_quality(raw_label: str) -> str | None:
    """Return 'Fresh', 'Rotten', or None (skip ambiguous/unknown). Check Rotten tokens first."""
    name = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if any(tok in name for tok in ROTTEN_TOKENS):
        return "Rotten"
    if any(tok in name for tok in FRESH_TOKENS):
        return "Fresh"
    return None


def assign_split(group_key: str) -> str:
    """Deterministic 70/15/15 split by original image key to avoid crop leakage."""
    bucket = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def _crop_yolo_line(img: np.ndarray, line: str, pad_ratio: float = 0.05) -> tuple[int, np.ndarray] | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    vals = [float(v) for v in parts[1:]]
    h, w = img.shape[:2]

    if len(vals) == 4:
        xc, yc, bw, bh = vals
        x1 = (xc - bw * 0.5) * w
        y1 = (yc - bh * 0.5) * h
        x2 = (xc + bw * 0.5) * w
        y2 = (yc + bh * 0.5) * h
    else:
        # Polygon segmentation format: x1 y1 x2 y2 ...
        xs = vals[0::2]
        ys = vals[1::2]
        if not xs or not ys:
            return None
        x1, x2 = min(xs) * w, max(xs) * w
        y1, y2 = min(ys) * h, max(ys) * h

    px = (x2 - x1) * pad_ratio
    py = (y2 - y1) * pad_ratio
    ix1, iy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    ix2, iy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if ix2 - ix1 < 16 or iy2 - iy1 < 16:
        return None
    return cls_id, img[iy1:iy2, ix1:ix2]


def _load_yolo_names(dataset_dir: Path) -> dict[int, str] | None:
    for yaml_path in dataset_dir.rglob("data.yaml"):
        try:
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list):
            return {i: str(n) for i, n in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    return None


def _process_yolo_dataset(source_name: str, ds_dir: Path, names: dict[int, str], rows: list[dict]) -> int:
    count = 0
    for img_path in sorted(ds_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        # Match label file inside parallel `labels/` folder or alongside image.
        lbl_candidates = [
            img_path.with_suffix(".txt"),
            Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt"),
        ]
        lbl_path = next((p for p in lbl_candidates if p.exists()), None)
        if lbl_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        # Strip Roboflow `.rf.<hash>` suffix so augmented copies of the same base image stay in one split.
        base_stem = img_path.stem.split(".rf.")[0]
        split = assign_split(f"{source_name}:{base_stem}")
        for idx, line in enumerate(lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            res = _crop_yolo_line(img, line)
            if res is None:
                continue
            cls_id, crop = res
            raw_cls = names.get(cls_id, str(cls_id))
            quality = map_label_to_quality(raw_cls)
            if quality is None:
                continue
            out_dir = OUT_IMG_DIR / split / quality
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{source_name}_{img_path.stem}_{idx}.jpg"
            out_path = out_dir / out_name
            cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            rows.append(
                {
                    "source_dataset": source_name,
                    "original_image_key": f"{source_name}:{base_stem}",
                    "original_class": raw_cls,
                    "quality_label": quality,
                    "split": split,
                    "crop_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                }
            )
            count += 1
    return count


def _process_folder_dataset(source_name: str, ds_dir: Path, rows: list[dict]) -> int:
    count = 0
    for img_path in sorted(ds_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        raw_cls = img_path.parent.name
        quality = map_label_to_quality(raw_cls)
        if quality is None:
            continue
        base_stem = img_path.stem.split(".rf.")[0]
        split = assign_split(f"{source_name}:{base_stem}")
        out_dir = OUT_IMG_DIR / split / quality
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{source_name}_{raw_cls}_{img_path.stem}.jpg"
        out_path = out_dir / out_name
        shutil.copy2(img_path, out_path) if img_path.suffix.lower() in (".jpg", ".jpeg") else cv2.imwrite(
            str(out_path), cv2.imread(str(img_path)), [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )
        rows.append(
            {
                "source_dataset": source_name,
                "original_image_key": f"{source_name}:{base_stem}",
                "original_class": raw_cls,
                "quality_label": quality,
                "split": split,
                "crop_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            }
        )
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS_DIR)
    parser.add_argument("--clean", action="store_true", help="Remove previous output before importing.")
    args = parser.parse_args()

    args.downloads.mkdir(parents=True, exist_ok=True)
    zips = sorted(args.downloads.glob("*.zip"))
    if not zips:
        print(f"Không tìm thấy file .zip nào trong {args.downloads}")
        print("Hãy tải các file ZIP dataset từ Roboflow / Mendeley / Kaggle vào thư mục trên rồi chạy lại.")
        return

    if args.clean and OUT_IMG_DIR.exists():
        shutil.rmtree(OUT_IMG_DIR)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for zpath in zips:
        source_name = zpath.stem.replace(" ", "_").lower()
        extract_to = STAGING_DIR / source_name
        if extract_to.exists():
            shutil.rmtree(extract_to)
        extract_to.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {zpath.name} -> {extract_to}")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(extract_to)

        names = _load_yolo_names(extract_to)
        if names is not None:
            n = _process_yolo_dataset(source_name, extract_to, names, rows)
            print(f"  [YOLO] Imported {n} crops from {source_name} (classes: {names})")
        else:
            n = _process_folder_dataset(source_name, extract_to, rows)
            print(f"  [FOLDER] Imported {n} images from {source_name}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved manifest: {OUT_CSV} ({len(df)} samples)")
    if not df.empty:
        print(df.groupby(["split", "quality_label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
