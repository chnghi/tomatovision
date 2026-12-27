"""Prepare combined Laboro + Roboflow diseased/unripe polygon dataset, fine-tune YOLO11n-seg v2,
and evaluate before/after on Laboro Test (N=300) and diseased field crops (N=200).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.metrics import tinh_dice, tinh_iou
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.segmentation import lay_vung_lon_nhat

SRC_LABORO_YOLO = ROOT / "data/yolo_seg_tomato"
SRC_RF_SEG = ROOT / "data/external/staging/rf_tomato_defect_unripe_yolov8"
DST_YOLO = ROOT / "data/yolo_seg_tomato_v2"
MODEL_V1 = ROOT / "models/yolo11n-seg-tomato.pt"
MODEL_V1_BAK = ROOT / "models/yolo11n-seg-tomato_v1_backup.pt"
OUT_JSON = ROOT / "outputs/yolo_seg_v2_eval.json"


def _copy_rf_polygons(src_split: str, dst_split: str) -> int:
    img_dir = SRC_RF_SEG / src_split / "images"
    lbl_dir = SRC_RF_SEG / src_split / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        return 0
    out_img = DST_YOLO / "images" / dst_split
    out_lbl = DST_YOLO / "labels" / dst_split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    added = 0
    for img_p in sorted(img_dir.glob("*")):
        if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        remapped = []
        for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            # Keep only polygon segmentation annotations (>= 3 points -> >= 7 tokens).
            if len(parts) >= 7:
                remapped.append("0 " + " ".join(parts[1:]))
        if not remapped:
            continue
        shutil.copy2(img_p, out_img / f"rf_{img_p.name}")
        (out_lbl / f"rf_{img_p.stem}.txt").write_text("\n".join(remapped) + "\n", encoding="utf-8")
        added += 1
    return added


def prepare_dataset() -> dict[str, int]:
    if DST_YOLO.exists():
        shutil.rmtree(DST_YOLO)
    shutil.copytree(SRC_LABORO_YOLO, DST_YOLO)
    # Remove cached .cache files so Ultralytics rescans combined labels.
    for c in DST_YOLO.rglob("*.cache"):
        c.unlink(missing_ok=True)

    rf_tr = _copy_rf_polygons("train", "train")
    rf_va = _copy_rf_polygons("valid", "val")

    yaml_text = (
        f"path: {DST_YOLO.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: tomato\n"
    )
    (DST_YOLO / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return {
        "train_total": len(list((DST_YOLO / "images/train").glob("*"))),
        "val_total": len(list((DST_YOLO / "images/val").glob("*"))),
        "test_laboro_only": len(list((DST_YOLO / "images/test").glob("*"))),
        "rf_train_added": rf_tr,
        "rf_val_added": rf_va,
    }


def _eval_model(model_path: Path, df_laboro_sample: pd.DataFrame, rotten_paths: list[Path]) -> dict[str, float]:
    model = YOLO(str(model_path))
    device = 0 if torch.cuda.is_available() else "cpu"

    ious, dices = [], []
    empty_l = 0
    for r in df_laboro_sample.itertuples(index=False):
        img = resize_anh(doc_anh(ROOT / r.anh), max_size=320)
        gt = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt = np.where(gt > 127, 255, 0).astype(np.uint8)

        res = model.predict(img, conf=0.35, imgsz=320, device=device, verbose=False)
        if not res or res[0].masks is None:
            empty_l += 1
            ious.append(0.0)
            dices.append(0.0)
            continue
        cao, rong = img.shape[:2]
        best_m, best_a = None, 0
        for m in res[0].masks.data.cpu().numpy():
            mb = cv2.resize((m > 0.5).astype(np.uint8) * 255, (rong, cao), interpolation=cv2.INTER_NEAREST)
            a = int(np.count_nonzero(mb))
            if a > best_a:
                best_a, best_m = a, mb
        if best_m is None or best_a < 0.01 * cao * rong:
            empty_l += 1
            ious.append(0.0)
            dices.append(0.0)
        else:
            pred = lay_vung_lon_nhat(best_m)
            ious.append(float(tinh_iou(pred, gt)))
            dices.append(float(tinh_dice(pred, gt)))

    empty_rot = 0
    for p in rotten_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = model.predict(img, conf=0.20, imgsz=320, device=device, verbose=False)
        if not res or res[0].masks is None or len(res[0].masks.data) == 0:
            empty_rot += 1

    return {
        "laboro_iou_mean": round(float(np.mean(ious)), 4),
        "laboro_dice_mean": round(float(np.mean(dices)), 4),
        "laboro_empty_rate_pct": round(100.0 * empty_l / max(1, len(df_laboro_sample)), 2),
        "diseased_empty_rate_pct": round(100.0 * empty_rot / max(1, len(rotten_paths)), 2),
        "diseased_n": len(rotten_paths),
    }


def main() -> None:
    print("1/4 Preparing combined YOLO-seg v2 dataset...")
    ds_info = prepare_dataset()
    print("Dataset info:", ds_info)

    df_lab = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    df_test = df_lab[df_lab["split"] == "test"]
    df_sample = pd.concat(
        [g.sample(n=min(100, len(g)), random_state=42) for _, g in df_test.groupby("nhan")],
        ignore_index=True,
    )
    df_ext = pd.read_csv(ROOT / "data/splits/external_quality_crops.csv")
    rot_df = df_ext[df_ext["quality_label"] == "Rotten"].sample(n=min(200, len(df_ext[df_ext["quality_label"] == "Rotten"])), random_state=42)
    rot_paths = [ROOT / p for p in rot_df["crop_path"]]

    print("2/4 Evaluating YOLO-seg v1 baseline...")
    v1_metrics = _eval_model(MODEL_V1, df_sample, rot_paths)
    print("v1:", v1_metrics)

    print("3/4 Fine-tuning YOLO11n-seg v2 (12 epochs, imgsz=320)...")
    model = YOLO(str(MODEL_V1))
    model.train(
        data=str(DST_YOLO / "data.yaml"),
        epochs=12,
        imgsz=320,
        batch=16,
        lr0=0.002,
        patience=5,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        project=str(ROOT / "runs/segment"),
        name="yolo11n_seg_tomato_v2",
        exist_ok=True,
        verbose=False,
    )
    best_v2 = ROOT / "runs/segment/yolo11n_seg_tomato_v2/weights/best.pt"
    print("4/4 Evaluating YOLO-seg v2...")
    v2_metrics = _eval_model(best_v2, df_sample, rot_paths)
    print("v2:", v2_metrics)

    deployed = False
    if (
        v2_metrics["diseased_empty_rate_pct"] < v1_metrics["diseased_empty_rate_pct"]
        and v2_metrics["laboro_iou_mean"] >= v1_metrics["laboro_iou_mean"] - 0.02
    ):
        if not MODEL_V1_BAK.exists():
            shutil.copy2(MODEL_V1, MODEL_V1_BAK)
        shutil.copy2(best_v2, MODEL_V1)
        deployed = True
        print("Deployed YOLO-seg v2 -> models/yolo11n-seg-tomato.pt")
    else:
        print("Kept YOLO-seg v1 (v2 did not meet improvement gate).")

    out = {
        "dataset": ds_info,
        "v1_metrics": v1_metrics,
        "v2_metrics": v2_metrics,
        "deployed_v2": deployed,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
