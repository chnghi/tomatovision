"""Oracle-box tracker stress-test on Zenodo NeSTCount MOT ground truth (tomato_01, tomato_02).

Feeds MOT Ground Truth bounding boxes directly into TomatoVision's IoUTracker
(TP = gt_boxes, FP = 0, FN = 0) at 30 FPS (step=1, 800 frames) and 6 FPS (step=5, 160 frames)
to isolate pure multi-object tracker association limits (ID switches, fragmentation, MOTA, IDF1)
in wide-angle field scenes without detector error.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.video_eval import IoUTracker

MOT_GT_DIR = ROOT / "data/external/mot_gt"
OUT_PATHS = [
    ROOT / "outputs/nestcount_tracker_eval.json",
    ROOT / "reports/evidence/nestcount_tracker_eval.json",
]


def load_mot_gt(gt_path: Path) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
    by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        frame_id = int(float(parts[0]))
        obj_id = int(float(parts[1]))
        x = int(round(float(parts[2])))
        y = int(round(float(parts[3])))
        w = max(1, int(round(float(parts[4]))))
        h = max(1, int(round(float(parts[5]))))
        by_frame[frame_id].append((obj_id, (x, y, w, h)))
    return dict(by_frame)


def evaluate_oracle_sequence(seq: str, gt_path: Path, step: int) -> dict[str, object]:
    by_frame = load_mot_gt(gt_path)
    all_frames = sorted(by_frame.keys())
    sampled_frames = all_frames[::step]

    tracker = IoUTracker()
    last_pred_for_gt: dict[int, int] = {}
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_unique: set[int] = set()
    pred_unique: set[int] = set()

    total_gt_boxes = 0
    id_switches = 0

    for fid in sampled_frames:
        items = by_frame[fid]
        gt_ids = [oid for oid, _ in items]
        bboxes = [box for _, box in items]
        pred_ids = tracker.update(bboxes)

        total_gt_boxes += len(gt_ids)
        for gid, pid in zip(gt_ids, pred_ids):
            gt_unique.add(gid)
            pred_unique.add(pid)
            pair_counts[(gid, pid)] += 1
            prev = last_pred_for_gt.get(gid)
            if prev is not None and prev != pid:
                id_switches += 1
            last_pred_for_gt[gid] = pid

    # Global 1-to-1 Hungarian ID matching for IDF1 (oracle TP = total_gt_boxes, FP = 0, FN = 0)
    gt_list = sorted(gt_unique)
    pred_list = sorted(pred_unique)
    gt_idx = {gid: i for i, gid in enumerate(gt_list)}
    pred_idx = {pid: j for j, pid in enumerate(pred_list)}
    cost = np.zeros((len(gt_list), len(pred_list)), dtype=np.int64)
    for (gid, pid), cnt in pair_counts.items():
        cost[gt_idx[gid], pred_idx[pid]] = -cnt
    row_ind, col_ind = linear_sum_assignment(cost)
    idtp = int(sum(-cost[r, c] for r, c in zip(row_ind, col_ind)))

    mota = 1.0 - (id_switches / float(max(total_gt_boxes, 1)))
    idf1 = (2.0 * idtp) / float(max(2 * total_gt_boxes, 1))

    return {
        "seq": seq,
        "frames_eval": len(sampled_frames),
        "step": step,
        "gt_unique_fruits": len(gt_unique),
        "pred_unique_tracks": len(pred_unique),
        "count_mae": abs(len(pred_unique) - len(gt_unique)),
        "gt_boxes": total_gt_boxes,
        "ID_switches": id_switches,
        "MOTA": round(mota, 4),
        "IDF1": round(idf1, 4),
        "eval_mode": "oracle_gt_boxes_tracker_only",
        "TP": total_gt_boxes,
        "FP": 0,
        "FN": 0,
    }


def main() -> None:
    results: dict[str, dict[str, object]] = {}
    for seq in ("tomato_01", "tomato_02"):
        gt_path = MOT_GT_DIR / f"nestcount_{seq}_gt.txt"
        assert gt_path.exists(), f"Missing MOT GT file: {gt_path}"
        results[seq] = {
            "step_1_30fps": evaluate_oracle_sequence(seq, gt_path, step=1),
            "step_5_6fps": evaluate_oracle_sequence(seq, gt_path, step=5),
        }

    payload = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    for out_path in OUT_PATHS:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(f"Saved {out_path}")
    print(payload)


if __name__ == "__main__":
    main()
