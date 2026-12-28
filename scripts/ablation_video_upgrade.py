from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.vision.deep_quality import du_doan_chat_luong_deep
from backend.vision.deep_seg import phan_doan_nhieu_qua
from backend.vision.metrics import tinh_dice, tinh_iou
from backend.vision.pipeline import _du_doan_do_chin_nhieu_mask, nap_cac_mo_hinh
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.video_eval import (
    IoUTracker,
    _doc_khung_hinh_video,
    chot_chat_luong,
    phan_tich_video,
    tinh_iou as box_iou,
)

LABEL_MAP = {"unripe": "UNRIPE", "semi_ripe": "SEMI_RIPE", "ripe": "RIPE"}


def exp1_yolo_conf_and_solidity(df_test: pd.DataFrame, video_path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {"laboro_test_n": len(df_test), "configs": {}}
    for conf in (0.20, 0.45):
        ious, dices = [], []
        empty = 0
        t0 = perf_counter()
        for r in df_test.itertuples(index=False):
            img = resize_anh(doc_anh(ROOT / r.anh), max_size=320)
            gt = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = np.where(gt > 127, 255, 0).astype(np.uint8)
            dets = phan_doan_nhieu_qua(img, conf=conf, imgsz=320)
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
            "empty_rate_pct": round(100.0 * empty / max(1, len(df_test)), 2),
            "ms_per_crop": round(1000.0 * elapsed / max(1, len(df_test)), 2),
        }

    if video_path and video_path.exists():
        frames, _ = _doc_khung_hinh_video(video_path, sample_fps=1.0, max_frames=12)
        vid_stats = {}
        for conf in (0.20, 0.45):
            total_dets = 0
            low_conf_removed = 0
            for _, _, raw in frames:
                anh = resize_anh(raw, max_size=640)
                dets = phan_doan_nhieu_qua(anh, conf=conf, imgsz=640)
                total_dets += len(dets)
                low_conf_removed += sum(1 for d in dets if d["conf"] < 0.45)
            vid_stats[f"conf_{conf:.2f}"] = {
                "frames": len(frames),
                "total_detections": total_dets,
                "detections_below_045": low_conf_removed,
            }
        out["video_garden_noise"] = vid_stats
    return out


def exp2_crop_size_160_vs_320(df_test: pd.DataFrame, models: dict[str, Any]) -> dict[str, Any]:
    y_true = [LABEL_MAP[str(r.nhan).lower()] for r in df_test.itertuples(index=False)]
    preds_by_size: dict[int, list[str]] = {}
    out: dict[str, Any] = {"laboro_test_n": len(df_test), "sizes": {}}

    for sz in (160, 320):
        y_pred: list[str] = []
        t0 = perf_counter()
        for r in df_test.itertuples(index=False):
            img = resize_anh(doc_anh(ROOT / r.anh), max_size=320)
            gt = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = np.where(gt > 127, 255, 0).astype(np.uint8)
            kq = _du_doan_do_chin_nhieu_mask(
                img, [gt], models["ripeness"], target_max_size=sz
            )[0]
            y_pred.append(str(kq["nhan_goc"]))
        elapsed = perf_counter() - t0
        preds_by_size[sz] = y_pred
        out["sizes"][f"crop_{sz}"] = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(
                float(f1_score(y_true, y_pred, labels=["UNRIPE", "SEMI_RIPE", "RIPE"], average="macro")),
                4,
            ),
            "ms_per_crop": round(1000.0 * elapsed / max(1, len(df_test)), 2),
        }

    agree = sum(a == b for a, b in zip(preds_by_size[160], preds_by_size[320]))
    out["agreement_160_vs_320_pct"] = round(100.0 * agree / max(1, len(y_true)), 2)
    return out


def exp3_sampling_frames(video_path: Path | None, models: dict[str, Any]) -> dict[str, Any]:
    if not video_path or not video_path.exists():
        return {"skipped": "No sample video found"}
    res: dict[str, Any] = {"video": video_path.name, "configs": {}}
    for mf in (24, 48, 60):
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


def exp4_tracking_greedy_vs_hungarian(video_path: Path | None) -> dict[str, Any]:
    if not video_path or not video_path.exists():
        return {"skipped": "No sample video found"}

    frames, _ = _doc_khung_hinh_video(video_path, sample_fps=2.0, max_frames=48)
    per_frame_dets = []
    for _, _, raw in frames:
        anh = resize_anh(raw, max_size=640)
        dets = phan_doan_nhieu_qua(anh, conf=0.45, imgsz=640)
        lab_a_img = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)[:, :, 1]
        boxes = [d["bbox"] for d in dets]
        lab_as = [
            float(lab_a_img[d["mask"] > 0].mean()) if np.any(d["mask"] > 0) else 128.0
            for d in dets
        ]
        per_frame_dets.append((boxes, lab_as))

    # Old Greedy IoU-only (without centroid distance fallback)
    greedy_active: dict[int, tuple[tuple[int, int, int, int], float, int]] = {}
    greedy_next = 1
    greedy_counts: dict[int, int] = {}
    for boxes, lab_as in per_frame_dets:
        pairs = []
        for i, b in enumerate(boxes):
            for tid, (tb, ta, _m) in greedy_active.items():
                if abs(lab_as[i] - ta) > 22.0:
                    continue
                iou = box_iou(b, tb)
                if iou >= 0.25:
                    pairs.append((iou, i, tid))
        pairs.sort(reverse=True)
        assigned, used = {}, set()
        for _, i, tid in pairs:
            if i in assigned or tid in used:
                continue
            assigned[i] = tid
            used.add(tid)
            greedy_active[tid] = (boxes[i], lab_as[i], 0)
        for tid in list(greedy_active.keys()):
            if tid not in used:
                tb, ta, m = greedy_active[tid]
                if m + 1 > 3:
                    del greedy_active[tid]
                else:
                    greedy_active[tid] = (tb, ta, m + 1)
        for i, b in enumerate(boxes):
            tid = assigned.get(i)
            if tid is None:
                tid = greedy_next
                greedy_next += 1
                greedy_active[tid] = (b, lab_as[i], 0)
            greedy_counts[tid] = greedy_counts.get(tid, 0) + 1

    # New Hungarian IoU + Centroid + Lab a*
    hungarian = IoUTracker(iou_threshold=0.25, max_missed=3, max_lab_a_diff=22.0, max_center_dist=1.15)
    hung_counts: dict[int, int] = {}
    for boxes, lab_as in per_frame_dets:
        tids = hungarian.update(boxes, lab_as=lab_as)
        for tid in tids:
            hung_counts[tid] = hung_counts.get(tid, 0) + 1

    return {
        "frames": len(frames),
        "greedy_iou_only": {
            "total_tracks": len(greedy_counts),
            "mean_frames_per_track": round(float(np.mean(list(greedy_counts.values()))), 2) if greedy_counts else 0.0,
            "single_frame_fragments": sum(1 for v in greedy_counts.values() if v == 1),
        },
        "hungarian_iou_center_lab": {
            "total_tracks": len(hung_counts),
            "mean_frames_per_track": round(float(np.mean(list(hung_counts.values()))), 2) if hung_counts else 0.0,
            "single_frame_fragments": sum(1 for v in hung_counts.values() if v == 1),
        },
    }


def exp5_quality_rule_ablation(models: dict[str, Any]) -> dict[str, Any]:
    # Test real edge-case sequences + synthetic 1-face rotten sequences
    cases = [
        ("Single frame 84% Rotten", [0.84], "Rotten"),
        ("Single frame 50% borderline", [0.50], "UNCERTAIN"),
        ("Single frame 12% Fresh", [0.12], "Fresh"),
        ("Rotating: 1/6 frame 78% borderline", [0.08, 0.12, 0.78, 0.10, 0.09, 0.11], "UNCERTAIN"),
        ("Rotating: 1/6 frame 91% clear rot", [0.08, 0.12, 0.91, 0.10, 0.09, 0.11], "Rotten"),
        ("Rotating: 2/6 frames 70%, 74% rot", [0.10, 0.70, 0.74, 0.12, 0.09, 0.11], "Rotten"),
        ("All clean Fresh (6 frames)", [0.05, 0.08, 0.11, 0.06, 0.14, 0.09], "Fresh"),
        ("Moderate rot mean>=0.50", [0.54, 0.56, 0.48, 0.52], "Rotten"),
    ]
    rows = []
    for name, seq, expected in cases:
        # Old rule
        old_hu = sum(1 for p in seq if p >= 0.65)
        old_cl = "Rotten" if (old_hu >= 2 or max(seq) >= 0.85) else "Fresh"
        old_conf = round(
            (sum(p for p in seq if p >= 0.65) / old_hu if old_hu else max(seq))
            if old_cl == "Rotten"
            else (sum(1.0 - p for p in seq) / len(seq)),
            4,
        )
        new_cl, new_conf, _ = chot_chat_luong(seq)
        rows.append(
            {
                "case": name,
                "expected": expected,
                "old_rule": f"{old_cl} ({old_conf:.2f})",
                "new_rule": f"{new_cl} ({new_conf:.2f})",
                "old_correct": old_cl == expected,
                "new_correct": new_cl == expected,
            }
        )
    return {
        "old_correct_count": sum(1 for r in rows if r["old_correct"]),
        "new_correct_count": sum(1 for r in rows if r["new_correct"]),
        "total_cases": len(rows),
        "cases": rows,
    }


def main() -> None:
    models = nap_cac_mo_hinh()
    df_laboro = pd.read_csv(ROOT / "data/splits/laboro_objects.csv")
    df_test_full = df_laboro[df_laboro["split"] == "test"]
    # Stratified sample of 300 Laboro Test crops (100 per class, seed 42)
    parts = [
        grp.sample(n=min(100, len(grp)), random_state=42)
        for _, grp in df_test_full.groupby("nhan")
    ]
    df_sample = pd.concat(parts, ignore_index=True)

    vids = sorted((ROOT / "data/external/videos").glob("*.mp4"))
    sample_vid = vids[0] if vids else None

    print("Running Exp 1: YOLO conf 0.20 vs 0.45...")
    e1 = exp1_yolo_conf_and_solidity(df_sample, sample_vid)
    print("Running Exp 2: Ripeness crop 160 vs 320...")
    e2 = exp2_crop_size_160_vs_320(df_sample, models)
    print("Running Exp 3: Video sampling 24 vs 48 vs 60 frames...")
    e3 = exp3_sampling_frames(sample_vid, models)
    print("Running Exp 4: Tracking Greedy IoU vs Hungarian IoU+Center+Lab...")
    e4 = exp4_tracking_greedy_vs_hungarian(sample_vid)
    print("Running Exp 5: Quality aggregation rule ablation...")
    e5 = exp5_quality_rule_ablation(models)

    summary = {
        "exp1_yolo_conf": e1,
        "exp2_crop_size": e2,
        "exp3_sampling_frames": e3,
        "exp4_tracking": e4,
        "exp5_quality_rule": e5,
    }
    out_json = ROOT / "outputs/ablation_video_upgrade.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean markdown report
    md_lines = [
        "# Thực nghiệm đối chứng tham số cho bản nâng cấp Video (25/12/2026)",
        "",
        "## 1. Ngưỡng tin cậy YOLO (`conf = 0,20` vs `0,45`, kèm lọc `solidity >= 0,65`)",
        f"Đánh giá trên tập mẫu phân tầng Laboro Test (`N = {e1['laboro_test_n']}`, 100 mẫu/lớp, seed 42):",
        "",
        "| Cấu hình | IoU trung bình | Dice trung bình | Tỷ lệ mask rỗng (%) | Thời gian (ms/crop) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in e1["configs"].items():
        md_lines.append(
            f"| `{k}` | {v['iou_mean']:.4f} | {v['dice_mean']:.4f} | {v['empty_rate_pct']:.2f}% | {v['ms_per_crop']:.2f} |"
        )
    if "video_garden_noise" in e1:
        vn = e1["video_garden_noise"]
        md_lines += [
            "",
            f"Trên 12 khung hình video vườn thực tế (`YTSave...480p.mp4`): `conf = 0,20` sinh **{vn['conf_0.20']['total_detections']}** vùng phát hiện (trong đó **{vn['conf_0.20']['detections_below_045']}** vùng có `conf < 0,45`, chủ yếu là cành/lá nhiễu), còn `conf = 0,45` giữ lại **{vn['conf_0.45']['total_detections']}** vùng quả rõ nét.",
        ]

    md_lines += [
        "",
        "## 2. Kích thước crop độ chín (`160 px` vs `320 px`)",
        f"Đánh giá trên cùng {e2['laboro_test_n']} mẫu Laboro Test (tỷ lệ đồng thuận giữa 160px và 320px: **{e2['agreement_160_vs_320_pct']:.2f}%**):",
        "",
        "| Kích thước crop | Accuracy | Macro-F1 | Thời gian (ms/crop) |",
        "|---|---:|---:|---:|",
    ]
    for k, v in e2["sizes"].items():
        md_lines.append(f"| `{k}` | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['ms_per_crop']:.2f} |")

    md_lines += [
        "",
        "## 3. Số lượng frame và tần suất lấy mẫu (`24` vs `48` vs `60` khung)",
    ]
    if "configs" in e3:
        md_lines += [
            f"Đo trên video thực tế `{e3['video']}` (48,48s, `sample_fps = 2,0`):",
            "",
            "| Giới hạn `max_frames` | Số khung phân tích | Bước thời gian TB (s) | Số track phát hiện | Thời gian xử lý (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, v in e3["configs"].items():
            md_lines.append(
                f"| `{k}` | {v['frames_analyzed']} | {v['avg_step_s']:.2f} | {v['tracks_detected']} | {v['total_ms']:.1f} |"
            )

    md_lines += [
        "",
        "## 4. Đối chứng Tracking: Greedy IoU vs Hungarian (IoU + khoảng cách tâm + Lab `a*`)",
    ]
    if "greedy_iou_only" in e4:
        g, h = e4["greedy_iou_only"], e4["hungarian_iou_center_lab"]
        md_lines += [
            f"Đo trên {e4['frames']} khung hình video thực tế (`IoU = 0,25`, `Lab a* <= 22,0`, `dist_norm <= 1,15`):",
            "",
            "| Bộ theo dõi | Tổng số track sinh ra | Độ dài TB (khung/track) | Track mảnh 1 khung (nguy cơ đếm trùng) |",
            "|---|---:|---:|---:|",
            f"| Greedy IoU cũ | {g['total_tracks']} | {g['mean_frames_per_track']:.2f} | {g['single_frame_fragments']} |",
            f"| Hungarian (IoU + tâm + Lab `a*`) | {h['total_tracks']} | {h['mean_frames_per_track']:.2f} | {h['single_frame_fragments']} |",
        ]

    md_lines += [
        "",
        "## 5. Đối chứng quy tắc chốt chất lượng (Cũ vs Mới)",
        f"Kết quả trên {e5['total_cases']} kịch bản biên & quả xoay 1 mặt (Cũ đúng **{e5['old_correct_count']}/{e5['total_cases']}**, Mới đúng **{e5['new_correct_count']}/{e5['total_cases']}**):",
        "",
        "| Kịch bản | Kỳ vọng | Quy tắc cũ | Quy tắc mới |",
        "|---|---|---|---|",
    ]
    for r in e5["cases"]:
        md_lines.append(f"| {r['case']} | `{r['expected']}` | {r['old_rule']} | {r['new_rule']} |")

    out_md = ROOT / "reports/VIDEO_UPGRADE_EXPERIMENTS.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {out_md}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
