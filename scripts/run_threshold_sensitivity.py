from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_seg import _nap_mo_hinh_seg, phan_doan_nhieu_qua
from backend.vision.metrics import tinh_dice, tinh_iou
from backend.vision.pipeline import nap_cac_mo_hinh
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.segmentation import lay_vung_lon_nhat
from backend.vision.video_eval import (
    IoUTracker,
    _doc_khung_hinh_video,
    phan_tich_video,
    tinh_iou as box_iou,
)


def _detect_with_solidity(
    img: np.ndarray,
    conf: float = 0.35,
    solidity_min: float = 0.65,
    imgsz: int = 320,
    max_area_ratio: float = 0.60,
) -> list[dict[str, Any]]:
    import torch

    cao, rong = img.shape[:2]
    model = _nap_mo_hinh_seg()
    device = 0 if torch.cuda.is_available() else "cpu"
    res = model.predict(img, conf=conf, imgsz=imgsz, device=device, verbose=False)
    if not res or res[0].masks is None:
        return []
    r = res[0]
    masks_data = r.masks.data.cpu().numpy()
    confs = (
        r.boxes.conf.cpu().numpy().tolist()
        if r.boxes is not None and r.boxes.conf is not None
        else [1.0] * len(masks_data)
    )
    dt_min = 0.005 * cao * rong
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(masks_data):
        m_bin = cv2.resize(
            (m > 0.5).astype(np.uint8) * 255, (rong, cao), interpolation=cv2.INTER_NEAREST
        )
        mask_sach = lay_vung_lon_nhat(m_bin)
        dt = int(np.count_nonzero(mask_sach))
        if dt < dt_min or dt > max_area_ratio * cao * rong:
            continue
        x, y, bw, bh = cv2.boundingRect(mask_sach)
        if bh <= 0 or bw <= 0:
            continue
        aspect = bw / float(bh)
        if aspect > 2.5 or aspect < 0.4:
            continue
        if solidity_min > 0.0:
            contours, _ = cv2.findContours(mask_sach, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c_lon = max(contours, key=cv2.contourArea)
                hull_area = float(cv2.contourArea(cv2.convexHull(c_lon)))
                if hull_area > 0 and (cv2.contourArea(c_lon) / hull_area) < solidity_min:
                    continue
        out.append(
            {
                "mask": mask_sach,
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "conf": round(float(confs[idx]) if idx < len(confs) else 1.0, 4),
                "area": dt,
            }
        )
    out.sort(key=lambda item: item["area"], reverse=True)
    return out


def exp_yolo_conf_020_035_045(df_test: pd.DataFrame, video_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"laboro_test_n": len(df_test), "configs": {}, "video_12f": {}}
    for conf in (0.20, 0.35, 0.45):
        ious, dices = [], []
        empty = 0
        t0 = perf_counter()
        for r in df_test.itertuples(index=False):
            img = resize_anh(doc_anh(ROOT / r.anh), max_size=320)
            gt = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = np.where(gt > 127, 255, 0).astype(np.uint8)
            dets = _detect_with_solidity(
                img, conf=conf, solidity_min=0.65, imgsz=320, max_area_ratio=1.0
            )
            if not dets:
                empty += 1
                ious.append(0.0)
                dices.append(0.0)
            else:
                pred = dets[0]["mask"]
                ious.append(float(tinh_iou(pred, gt)))
                dices.append(float(tinh_dice(pred, gt)))
        elapsed = perf_counter() - t0
        out["configs"][f"conf_{conf:.2f}"] = {
            "iou_mean": round(float(np.mean(ious)), 4),
            "dice_mean": round(float(np.mean(dices)), 4),
            "empty_count": empty,
            "empty_rate_pct": round(100.0 * empty / max(1, len(df_test)), 2),
            "ms_per_crop": round(1000.0 * elapsed / max(1, len(df_test)), 2),
        }

    frames, _ = _doc_khung_hinh_video(video_path, sample_fps=1.0, max_frames=12)
    for conf in (0.20, 0.35, 0.45):
        total = 0
        for _, _, raw in frames:
            anh = resize_anh(raw, max_size=400)
            total += len(phan_doan_nhieu_qua(anh, conf=conf, imgsz=320))
        out["video_12f"][f"conf_{conf:.2f}"] = {"frames": len(frames), "total_detections": total}
    return out


def exp_solidity_sweep(df_test: pd.DataFrame, video_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"conf": 0.35, "laboro_test_n": len(df_test), "configs": {}}
    frames, _ = _doc_khung_hinh_video(video_path, sample_fps=1.0, max_frames=12)
    for sol in (0.00, 0.55, 0.65, 0.75, 0.85):
        ious, dices = [], []
        empty = 0
        for r in df_test.itertuples(index=False):
            img = resize_anh(doc_anh(ROOT / r.anh), max_size=320)
            gt = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = np.where(gt > 127, 255, 0).astype(np.uint8)
            dets = _detect_with_solidity(
                img, conf=0.35, solidity_min=sol, imgsz=320, max_area_ratio=1.0
            )
            if not dets:
                empty += 1
                ious.append(0.0)
                dices.append(0.0)
            else:
                pred = dets[0]["mask"]
                ious.append(float(tinh_iou(pred, gt)))
                dices.append(float(tinh_dice(pred, gt)))
        vid_dets = sum(
            len(_detect_with_solidity(resize_anh(raw, max_size=400), conf=0.35, solidity_min=sol, imgsz=320))
            for _, _, raw in frames
        )
        out["configs"][f"solidity_{sol:.2f}"] = {
            "iou_mean": round(float(np.mean(ious)), 4),
            "dice_mean": round(float(np.mean(dices)), 4),
            "empty_count": empty,
            "empty_rate_pct": round(100.0 * empty / max(1, len(df_test)), 2),
            "video_12f_detections": vid_dets,
        }
    return out


def exp_max_frames_20_24_48_60(video_path: Path, models: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {"video": video_path.name, "configs": {}}
    for mf in (20, 24, 48, 60):
        kq = phan_tich_video(video_path, models=models, sample_fps=2.0, max_frames=mf)
        tq = kq["tong_quan"]
        step_s = round(tq["thoi_luong_s"] / max(1, tq["so_khung_phan_tich"]), 2)
        res["configs"][f"max_{mf}"] = {
            "frames_analyzed": tq["so_khung_phan_tich"],
            "avg_step_s": step_s,
            "tracks_detected": tq["tong_so_qua"],
            "uncertain_ripeness": tq["phan_bo_do_chin"]["UNCERTAIN"],
            "total_ms": tq["tong_ms"],
        }
    return res


def _run_tracker_stats(
    per_frame_dets: list[tuple[list[tuple[int, int, int, int]], list[float]]],
    *,
    iou_threshold: float = 0.25,
    max_center_dist: float = 1.15,
    max_lab_a_diff: float = 22.0,
) -> dict[str, Any]:
    tracker = IoUTracker(
        iou_threshold=iou_threshold,
        max_missed=3,
        max_center_dist=max_center_dist,
        max_lab_a_diff=max_lab_a_diff,
    )
    counts: dict[int, int] = {}
    lab_hist: dict[int, list[float]] = {}
    cross_color_jumps = 0
    for boxes, lab_as in per_frame_dets:
        tids = tracker.update(boxes, lab_as=lab_as)
        for tid, la in zip(tids, lab_as):
            counts[tid] = counts.get(tid, 0) + 1
            prev_list = lab_hist.get(tid)
            if prev_list and abs(la - prev_list[-1]) > 22.0:
                cross_color_jumps += 1
            lab_hist.setdefault(tid, []).append(la)
    vals = list(counts.values())
    return {
        "total_tracks": len(counts),
        "mean_frames_per_track": round(float(np.mean(vals)), 2) if vals else 0.0,
        "single_frame_fragments": sum(1 for v in vals if v == 1),
        "cross_color_jumps_gt22": cross_color_jumps,
    }


def exp_tracker_sensitivity(video_path: Path, max_frames: int = 30) -> dict[str, Any]:
    frames, _ = _doc_khung_hinh_video(video_path, sample_fps=2.0, max_frames=max_frames)
    per_frame_dets: list[tuple[list[tuple[int, int, int, int]], list[float]]] = []
    for _, _, raw in frames:
        anh = resize_anh(raw, max_size=400)
        dets = phan_doan_nhieu_qua(anh, conf=0.35, imgsz=320)
        lab_a_img = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)[:, :, 1]
        boxes = [d["bbox"] for d in dets]
        lab_as = [
            float(lab_a_img[d["mask"] > 0].mean()) if np.any(d["mask"] > 0) else 128.0
            for d in dets
        ]
        per_frame_dets.append((boxes, lab_as))

    return {
        "video": video_path.name,
        "frames": len(frames),
        "iou_threshold_sweep": {
            f"{v:.2f}": _run_tracker_stats(per_frame_dets, iou_threshold=v)
            for v in (0.15, 0.25, 0.35, 0.50)
        },
        "max_center_dist_sweep": {
            f"{v:.2f}": _run_tracker_stats(per_frame_dets, max_center_dist=v)
            for v in (0.50, 0.85, 1.15, 1.50)
        },
        "max_lab_a_diff_sweep": {
            ("off" if v >= 900 else f"{v:.1f}"): _run_tracker_stats(
                per_frame_dets, max_lab_a_diff=v
            )
            for v in (10.0, 22.0, 35.0, 999.0)
        },
    }


def main() -> None:
    models = nap_cac_mo_hinh()
    df_laboro = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    df_test_full = df_laboro[df_laboro["split"] == "test"]
    parts = [
        grp.sample(n=min(100, len(grp)), random_state=42)
        for _, grp in df_test_full.groupby("nhan")
    ]
    df_sample = pd.concat(parts, ignore_index=True)

    vid_tong_hop = ROOT / "data/external/videos/video_tong_hop.mp4"
    if not vid_tong_hop.exists():
        raise FileNotFoundError(f"Missing {vid_tong_hop}")

    print("1/4 Running YOLO conf 0.20 / 0.35 / 0.45...")
    e_conf = exp_yolo_conf_020_035_045(df_sample, vid_tong_hop)
    print("2/4 Running solidity sweep...")
    e_sol = exp_solidity_sweep(df_sample, vid_tong_hop)
    print("3/4 Running max_frames 20 / 24 / 48 / 60...")
    e_frames = exp_max_frames_20_24_48_60(vid_tong_hop, models)
    print("4/4 Running tracker threshold sensitivity (IoU, center dist, Lab a*)...")
    e_trk = exp_tracker_sensitivity(vid_tong_hop, max_frames=30)

    out = {
        "exp_yolo_conf": e_conf,
        "exp_solidity": e_sol,
        "exp_max_frames": e_frames,
        "exp_tracker_sensitivity": e_trk,
    }
    out_path = ROOT / "outputs/threshold_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
