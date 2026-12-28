from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_seg import phan_doan_nhieu_qua
from backend.vision.pipeline import nap_cac_mo_hinh
from backend.vision.preprocess import resize_anh
from backend.vision.video_eval import (
    IoUTracker,
    _doc_khung_hinh_video,
    phan_tich_video,
    tinh_iou as box_iou,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _video_meta(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        dur = round(n_frames / fps, 2) if fps > 0 and n_frames > 0 else 0.0
    finally:
        cap.release()
    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "resolution": f"{w}x{h}",
        "fps": round(fps, 2),
        "duration_s": dur,
        "sha256": _sha256(path),
    }


def _tracking_compare(path: Path, max_frames: int = 30) -> dict[str, Any]:
    frames, _ = _doc_khung_hinh_video(path, sample_fps=2.0, max_frames=max_frames)
    per_frame = []
    for _, _, raw in frames:
        anh = resize_anh(raw, max_size=400)
        dets = phan_doan_nhieu_qua(anh, conf=0.35, imgsz=320)
        lab_a = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)[:, :, 1]
        boxes = [d["bbox"] for d in dets]
        las = [float(lab_a[d["mask"] > 0].mean()) if np.any(d["mask"] > 0) else 128.0 for d in dets]
        per_frame.append((boxes, las))

    # Greedy IoU only
    g_active: dict[int, tuple[tuple[int, int, int, int], float, int]] = {}
    g_next = 1
    g_cnt: dict[int, int] = {}
    for boxes, las in per_frame:
        pairs = []
        for i, b in enumerate(boxes):
            for tid, (tb, ta, _m) in g_active.items():
                if abs(las[i] - ta) > 22.0:
                    continue
                iou = box_iou(b, tb)
                if iou >= 0.25:
                    pairs.append((iou, i, tid))
        pairs.sort(reverse=True)
        ass, used = {}, set()
        for _, i, tid in pairs:
            if i in ass or tid in used:
                continue
            ass[i] = tid
            used.add(tid)
            g_active[tid] = (boxes[i], las[i], 0)
        for tid in list(g_active.keys()):
            if tid not in used:
                tb, ta, m = g_active[tid]
                if m + 1 > 3:
                    del g_active[tid]
                else:
                    g_active[tid] = (tb, ta, m + 1)
        for i, b in enumerate(boxes):
            tid = ass.get(i)
            if tid is None:
                tid = g_next
                g_next += 1
                g_active[tid] = (b, las[i], 0)
            g_cnt[tid] = g_cnt.get(tid, 0) + 1

    # Hungarian IoU + centroid + Lab a*
    hung = IoUTracker(iou_threshold=0.25, max_missed=3, max_lab_a_diff=22.0, max_center_dist=1.15)
    h_cnt: dict[int, int] = {}
    for boxes, las in per_frame:
        for tid in hung.update(boxes, lab_as=las):
            h_cnt[tid] = h_cnt.get(tid, 0) + 1

    return {
        "frames": len(frames),
        "greedy_tracks": len(g_cnt),
        "greedy_fragments_1f": sum(1 for v in g_cnt.values() if v == 1),
        "hungarian_tracks": len(h_cnt),
        "hungarian_fragments_1f": sum(1 for v in h_cnt.values() if v == 1),
        "hungarian_mean_len": round(float(np.mean(list(h_cnt.values()))), 2) if h_cnt else 0.0,
    }


def main() -> None:
    vid_dir = ROOT / "data/external/videos"
    videos = sorted(
        p for p in vid_dir.glob("*") if p.suffix.lower() in (".mp4", ".webm", ".mov", ".avi", ".mkv")
    )
    if not videos:
        raise FileNotFoundError(f"Không tìm thấy video nào trong {vid_dir}")

    models = nap_cac_mo_hinh()
    results = []
    for vid in videos:
        meta = _video_meta(vid)
        kq20 = phan_tich_video(vid, models=models, sample_fps=2.0, max_frames=20)
        kq40 = phan_tich_video(vid, models=models, sample_fps=2.0, max_frames=40)
        trk = _tracking_compare(vid, max_frames=30)

        tq20 = kq20["tong_quan"]
        tq40 = kq40["tong_quan"]
        ev_cnt20 = sum(len(q["bang_chung"]) for q in kq20["danh_sach_qua"])
        ev_cnt40 = sum(len(q["bang_chung"]) for q in kq40["danh_sach_qua"])
        unc_cl20 = sum(1 for q in kq20["danh_sach_qua"] if q["chat_luong"] == "UNCERTAIN")
        unc_cl40 = sum(1 for q in kq40["danh_sach_qua"] if q["chat_luong"] == "UNCERTAIN")

        results.append(
            {
                "meta": meta,
                "eval_max20": {**tq20, "so_qua_cl_uncertain": unc_cl20, "tong_bang_chung": ev_cnt20},
                "eval_max40": {**tq40, "so_qua_cl_uncertain": unc_cl40, "tong_bang_chung": ev_cnt40},
                "tracking_compare": trk,
            }
        )

    out_path = ROOT / "outputs/external_video_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
