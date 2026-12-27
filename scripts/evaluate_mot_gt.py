"""Evaluate TomatoVision video tracking against CVAT MOT 1.1 ground truth (`gt.txt`).

Expected files (exported from CVAT.ai -> Export task dataset -> MOT 1.1):
  - data/external/mot_gt/Video_ca_chua_hu_gt.txt
  - data/external/mot_gt/video_tong_hop_gt.txt

MOT 1.1 format per line (1-indexed frame):
  <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>

Usage:
  python scripts/evaluate_mot_gt.py --video data/external/videos/Video_ca_chua_hu.mp4 --gt data/external/mot_gt/Video_ca_chua_hu_gt.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import du_doan_chat_luong_deep_batch
from backend.vision.deep_seg import phan_doan_nhieu_qua
from backend.vision.pipeline import nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh
from backend.vision.video_eval import IoUTracker, _doc_khung_hinh_video, tinh_iou


def load_mot_gt(gt_path: Path) -> tuple[dict[int, list[tuple[int, tuple[float, float, float, float]]]], set[int]]:
    """Return {frame_0idx: [(gt_id, (x, y, w, h)), ...]} and set of all unique GT IDs in full video."""
    by_frame: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    all_ids: set[int] = set()
    for line in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        frame_0 = int(float(parts[0])) - 1  # MOT 1.1 is 1-indexed
        tid = int(float(parts[1]))
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        if w <= 0 or h <= 0:
            continue
        by_frame[frame_0].append((tid, (x, y, w, h)))
        all_ids.add(tid)
    return by_frame, all_ids


def evaluate_video_with_mot_gt(
    video_path: Path,
    gt_path: Path,
    sample_fps: float = 2.0,
    max_frames: int = 20,
    iou_match_thr: float = 0.30,
) -> dict[str, object]:
    gt_by_frame, all_gt_ids = load_mot_gt(gt_path)
    frames, dur_s = _doc_khung_hinh_video(video_path, sample_fps=sample_fps, max_frames=max_frames)
    models = nap_cac_mo_hinh()
    tracker = IoUTracker(iou_threshold=0.25, max_missed=3)

    tp = fp = fn = idsw = 0
    last_gt_to_pred: dict[int, int] = {}
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_seen_sampled: set[int] = set()
    pred_seen_sampled: set[int] = set()
    gt_total_boxes = 0
    pred_total_boxes = 0

    for frame_idx, _ts, raw in frames:
        orig_h, orig_w = raw.shape[:2]
        anh = resize_anh(raw, max_size=400)
        rh, rw = anh.shape[:2]
        sx, sy = orig_w / float(rw), orig_h / float(rh)

        dets = phan_doan_nhieu_qua(anh, conf=0.35, imgsz=320)
        if dets:
            lab_a = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)[:, :, 1]
            las = [float(lab_a[d["mask"] > 0].mean()) if np.any(d["mask"] > 0) else 128.0 for d in dets]
            ds_cl = du_doan_chat_luong_deep_batch(
                anh, [d["mask"] for d in dets], model_bundle=models.get("deep_quality"), return_embeddings=True
            )
            embs = [q.get("embedding") for q in ds_cl]
            tids = tracker.update([d["bbox"] for d in dets], lab_as=las, embeddings=embs)
            # Rescale predicted bboxes back to original video resolution to match CVAT gt.txt
            preds = [
                (
                    tid,
                    (
                        int(round(d["bbox"][0] * sx)),
                        int(round(d["bbox"][1] * sy)),
                        int(round(d["bbox"][2] * sx)),
                        int(round(d["bbox"][3] * sy)),
                    ),
                )
                for d, tid in zip(dets, tids)
            ]
        else:
            tracker.update([])
            preds = []

        gts = gt_by_frame.get(frame_idx, [])
        gt_total_boxes += len(gts)
        pred_total_boxes += len(preds)
        for gid, _ in gts:
            gt_seen_sampled.add(gid)
        for pid, _ in preds:
            pred_seen_sampled.add(pid)

        matched_g, matched_p = set(), set()
        if gts and preds:
            cost = np.full((len(gts), len(preds)), 1e6, dtype=np.float64)
            for gi, (_, gbox) in enumerate(gts):
                gbox_i = (int(round(gbox[0])), int(round(gbox[1])), int(round(gbox[2])), int(round(gbox[3])))
                for pi, (_, pbox) in enumerate(preds):
                    iou = tinh_iou(gbox_i, pbox)
                    if iou >= iou_match_thr:
                        cost[gi, pi] = 1.0 - iou
            r_ind, c_ind = linear_sum_assignment(cost)
            for gi, pi in zip(r_ind, c_ind):
                if cost[gi, pi] >= 1e5:
                    continue
                matched_g.add(int(gi))
                matched_p.add(int(pi))
                gid = gts[int(gi)][0]
                pid = preds[int(pi)][0]
                tp += 1
                pair_counts[(gid, pid)] += 1
                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    idsw += 1
                last_gt_to_pred[gid] = pid

        fn += len(gts) - len(matched_g)
        fp += len(preds) - len(matched_p)

    # Approximate IDF1 via optimal 1-to-1 ID assignment on co-occurrence matrix
    idtp = 0
    if pair_counts:
        g_list = sorted(gt_seen_sampled)
        p_list = sorted(pred_seen_sampled)
        mat = np.zeros((len(g_list), len(p_list)), dtype=np.float64)
        for gi, gid in enumerate(g_list):
            for pi, pid in enumerate(p_list):
                mat[gi, pi] = pair_counts.get((gid, pid), 0)
        ri, ci = linear_sum_assignment(-mat)
        idtp = int(sum(mat[r, c] for r, c in zip(ri, ci)))

    mota = 1.0 - (fn + fp + idsw) / max(1, gt_total_boxes)
    idf1 = (2.0 * idtp) / max(1, gt_total_boxes + pred_total_boxes)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)

    return {
        "video": video_path.name,
        "duration_s": dur_s,
        "sampled_frames": len(frames),
        "gt_unique_fruits_full_video": len(all_gt_ids),
        "gt_unique_fruits_in_sampled_frames": len(gt_seen_sampled),
        "missed_by_sparse_sampling": len(all_gt_ids - gt_seen_sampled),
        "pred_unique_tracks": len(pred_seen_sampled),
        "count_mae_vs_full_video": abs(len(pred_seen_sampled) - len(all_gt_ids)),
        "TP": tp,
        "FP_duplicate_or_false": fp,
        "FN_missed": fn,
        "ID_switches": idsw,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "MOTA": round(mota, 4),
        "IDF1": round(idf1, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=20)
    args = parser.parse_args()

    res = evaluate_video_with_mot_gt(
        args.video, args.gt, sample_fps=args.sample_fps, max_frames=args.max_frames
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
