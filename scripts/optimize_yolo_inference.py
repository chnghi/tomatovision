from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.metrics import tinh_dice, tinh_iou
from backend.vision.preprocess import resize_anh
from backend.vision.segmentation import lay_vung_lon_nhat

LABELS = ["UNRIPE", "SEMI_RIPE", "RIPE"]
MODEL_PT = ROOT / "models/yolo11n-seg-tomato.pt"
OUT_DIR = ROOT / "outputs"


def _run_one(model: YOLO, img: np.ndarray, imgsz: int, conf: float) -> np.ndarray:
    cao, rong = img.shape[:2]
    dev = 0 if torch.cuda.is_available() else "cpu"
    res = model.predict(img, conf=conf, imgsz=imgsz, device=dev, verbose=False)
    if not res or res[0].masks is None:
        return np.zeros((cao, rong), dtype=np.uint8)
    masks_data = res[0].masks.data.cpu().numpy()
    dt_min = 0.01 * cao * rong
    mask_tot = None
    dt_max = 0
    for m in masks_data:
        m_bin = cv2.resize(
            (m > 0.5).astype(np.uint8) * 255,
            (rong, cao),
            interpolation=cv2.INTER_NEAREST,
        )
        dt = int(np.count_nonzero(m_bin))
        if dt >= dt_min and dt > dt_max:
            dt_max = dt
            mask_tot = m_bin
    if mask_tot is None or not np.any(mask_tot):
        return np.zeros((cao, rong), dtype=np.uint8)
    mask_sach = lay_vung_lon_nhat(mask_tot)
    return mask_sach if np.any(mask_sach) else np.zeros((cao, rong), dtype=np.uint8)


def _eval_subset(model: YOLO, df: pd.DataFrame, imgsz: int, conf: float) -> dict:
    # Warmup
    a0 = resize_anh(cv2.imread(str(ROOT / df.loc[0, "anh"])), max_size=320)
    _run_one(model, a0, imgsz=imgsz, conf=conf)

    ious, dices, empties, lt030, times = [], [], [], [], []
    by_cls = {c: [] for c in LABELS}
    for _, r in df.iterrows():
        anh = resize_anh(cv2.imread(str(ROOT / r["anh"])), max_size=320)
        gt_raw = cv2.imread(str(ROOT / r["mask"]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt_raw, (anh.shape[1], anh.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_bin = np.where(gt > 0, 255, 0).astype(np.uint8)

        t0 = perf_counter()
        pred = _run_one(model, anh, imgsz=imgsz, conf=conf)
        times.append((perf_counter() - t0) * 1000.0)

        empty = not np.any(pred)
        iou = float(tinh_iou(pred, gt_bin))
        dice = float(tinh_dice(pred, gt_bin))
        ious.append(iou)
        dices.append(dice)
        empties.append(int(empty))
        lt030.append(int(iou < 0.30))
        by_cls[str(r["nhan"]).upper()].append(int(empty))

    # Đánh giá false positive trên 10 ảnh nền không có cà chua
    rng = np.random.default_rng(42)
    fp_cnt = 0
    for k in range(10):
        if k < 5:
            bg = np.full((240, 320, 3), 60 + k * 30, dtype=np.uint8)
        else:
            bg = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
        if np.any(_run_one(model, bg, imgsz=imgsz, conf=conf)):
            fp_cnt += 1

    return {
        "imgsz": imgsz,
        "conf": conf,
        "n": int(len(df)),
        "iou_mean": round(float(np.mean(ious)), 4),
        "dice_mean": round(float(np.mean(dices)), 4),
        "empty_rate": round(float(np.mean(empties)), 4),
        "iou_lt_030_rate": round(float(np.mean(lt030)), 4),
        "non_tomato_fp_rate": round(fp_cnt / 10.0, 4),
        "miss_by_class": {c: round(float(np.mean(by_cls[c])), 4) for c in LABELS},
        "time_median_ms": round(float(np.median(times)), 2),
        "time_p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    obj_df = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    val_df = obj_df[obj_df["split"] == "val"].reset_index(drop=True)

    # Tập con phân tầng cố định 180 mẫu (60 mỗi lớp, seed=42)
    sub_parts = [
        val_df[val_df["nhan"] == c.lower()].sample(n=60, random_state=42)
        for c in LABELS
    ]
    sub_df = pd.concat(sub_parts, ignore_index=True)

    model = YOLO(str(MODEL_PT))

    grid_results = []
    for imgsz in (320, 480, 640):
        for conf in (0.10, 0.15, 0.20, 0.25):
            r = _eval_subset(model, sub_df, imgsz=imgsz, conf=conf)
            grid_results.append(r)
            print(f"SUB imgsz={imgsz} conf={conf} -> IoU={r['iou_mean']} empty={r['empty_rate']} fp={r['non_tomato_fp_rate']} t={r['time_median_ms']}ms")

    # Chọn Top 4 cấu hình cân bằng (IoU cao, empty thấp, fp thấp, ưu tiên tốc độ) để chạy trên toàn bộ Val (1.224)
    ranked = sorted(
        grid_results,
        key=lambda x: (x["iou_mean"] - 0.15 * x["non_tomato_fp_rate"] - 0.001 * x["time_median_ms"]),
        reverse=True,
    )
    top_configs = [(r["imgsz"], r["conf"]) for r in ranked[:3]]
    if (320, 0.25) not in top_configs:
        top_configs.append((320, 0.25))

    full_results = []
    for imgsz, conf in top_configs:
        r = _eval_subset(model, val_df, imgsz=imgsz, conf=conf)
        full_results.append(r)
        print(f"FULL_VAL imgsz={imgsz} conf={conf} -> IoU={r['iou_mean']} empty={r['empty_rate']} t={r['time_median_ms']}ms")

    out = {"subset_180": grid_results, "full_val_1224": full_results}
    (OUT_DIR / "yolo_val_grid_search.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE GRID SEARCH")


if __name__ == "__main__":
    main()
