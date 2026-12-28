from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.vision.deep_quality import (
    _cat_va_che_nen_crop,
    du_doan_chat_luong_deep_batch,
    tao_gradcam_rotten,
)
from backend.vision.deep_seg import phan_doan_nhieu_qua
from backend.vision.pipeline import (
    _du_doan_do_chin_nhieu_mask,
    nap_cac_mo_hinh,
)
from backend.vision.preprocess import resize_anh

BBox = tuple[int, int, int, int]

RIPENESS_KEYS = ("RIPE", "SEMI_RIPE", "UNRIPE", "UNCERTAIN")


def _ma_hoa_jpeg_base64(img: np.ndarray, quality: int = 82) -> str:
    ok, bo_dem = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Không thể mã hóa ảnh JPEG")
    ma = base64.b64encode(bo_dem.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{ma}"


def tinh_iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _khoang_cach_tam_chuan_hoa(box_a: BBox, box_b: BBox) -> tuple[float, float]:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    acx, acy = ax + aw * 0.5, ay + ah * 0.5
    bcx, bcy = bx + bw * 0.5, by + bh * 0.5
    diag = 0.5 * (float(np.hypot(aw, ah)) + float(np.hypot(bw, bh)))
    dist_norm = float(np.hypot(acx - bcx, acy - bcy)) / max(diag, 1.0)
    area_a, area_b = max(1.0, float(aw * ah)), max(1.0, float(bw * bh))
    scale_ratio = max(area_a, area_b) / min(area_a, area_b)
    return dist_norm, scale_ratio


@dataclass
class _ActiveTrack:
    track_id: int
    bbox: BBox
    lab_a: float | None = None
    embedding: np.ndarray | None = None
    missed: int = 0


class IoUTracker:
    """Hungarian tracker combining IoU, normalized centroid distance, Lab a* color,
    and an appearance Re-ID lost gallery (cosine similarity on EfficientNet embeddings).
    """

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missed: int = 3,
        max_lab_a_diff: float = 22.0,
        max_center_dist: float = 1.15,
        reid_cosine_threshold: float = 0.82,
        reid_lab_a_diff: float = 18.0,
        max_lost_gallery: int = 50,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.max_lab_a_diff = max_lab_a_diff
        self.max_center_dist = max_center_dist
        self.reid_cosine_threshold = reid_cosine_threshold
        self.reid_lab_a_diff = reid_lab_a_diff
        self.max_lost_gallery = max_lost_gallery
        self._next_id = 1
        self._active: dict[int, _ActiveTrack] = {}
        self._lost_gallery: dict[int, _ActiveTrack] = {}

    @staticmethod
    def _update_ema_emb(old: np.ndarray | None, new: np.ndarray | None) -> np.ndarray | None:
        if new is None:
            return old
        if old is None:
            n = float(np.linalg.norm(new))
            return (new / n) if n > 1e-8 else new
        merged = 0.7 * old + 0.3 * new
        n = float(np.linalg.norm(merged))
        return (merged / n) if n > 1e-8 else merged

    def update(
        self,
        bboxes: list[BBox],
        lab_as: list[float] | None = None,
        embeddings: list[np.ndarray | None] | None = None,
    ) -> list[int]:
        if not bboxes:
            self._age_unmatched(set())
            return []

        track_ids = list(self._active.keys())
        assigned: dict[int, int] = {}
        used_tracks: set[int] = set()

        if track_ids:
            inf_cost = 1e6
            cost = np.full((len(bboxes), len(track_ids)), inf_cost, dtype=np.float64)
            for det_idx, box in enumerate(bboxes):
                det_a = (
                    lab_as[det_idx]
                    if lab_as is not None and det_idx < len(lab_as)
                    else None
                )
                for col_idx, tid in enumerate(track_ids):
                    track = self._active[tid]
                    if (
                        det_a is not None
                        and track.lab_a is not None
                        and abs(det_a - track.lab_a) > self.max_lab_a_diff
                    ):
                        continue
                    iou = tinh_iou(box, track.bbox)
                    dist_norm, scale_ratio = _khoang_cach_tam_chuan_hoa(box, track.bbox)
                    can_match = (iou >= self.iou_threshold) or (
                        dist_norm <= self.max_center_dist and scale_ratio <= 2.8
                    )
                    if not can_match:
                        continue
                    cost[det_idx, col_idx] = (1.0 - iou) * 0.65 + min(dist_norm, 2.0) * 0.35

            row_ind, col_ind = linear_sum_assignment(cost)
            for r_idx, c_idx in zip(row_ind, col_ind):
                if cost[r_idx, c_idx] >= inf_cost * 0.5:
                    continue
                tid = track_ids[c_idx]
                det_i = int(r_idx)
                assigned[det_i] = tid
                used_tracks.add(tid)
                self._active[tid].bbox = bboxes[det_i]
                if lab_as is not None and det_i < len(lab_as):
                    self._active[tid].lab_a = lab_as[det_i]
                if embeddings is not None and det_i < len(embeddings):
                    self._active[tid].embedding = self._update_ema_emb(
                        self._active[tid].embedding, embeddings[det_i]
                    )
                self._active[tid].missed = 0

        self._age_unmatched(used_tracks)

        result: list[int] = []
        for det_idx, box in enumerate(bboxes):
            tid = assigned.get(det_idx)
            det_a = (
                lab_as[det_idx]
                if lab_as is not None and det_idx < len(lab_as)
                else None
            )
            det_emb = (
                embeddings[det_idx]
                if embeddings is not None and det_idx < len(embeddings)
                else None
            )
            if tid is None and det_emb is not None and self._lost_gallery:
                det_emb_norm = self._update_ema_emb(None, det_emb)
                best_tid, best_sim = None, self.reid_cosine_threshold
                for ltid, ltrk in self._lost_gallery.items():
                    if ltrk.embedding is None or det_emb_norm is None:
                        continue
                    if (
                        det_a is not None
                        and ltrk.lab_a is not None
                        and abs(det_a - ltrk.lab_a) > self.reid_lab_a_diff
                    ):
                        continue
                    sim = float(np.dot(det_emb_norm, ltrk.embedding))
                    if sim >= best_sim:
                        best_sim = sim
                        best_tid = ltid
                if best_tid is not None:
                    revived = self._lost_gallery.pop(best_tid)
                    revived.bbox = box
                    revived.lab_a = det_a if det_a is not None else revived.lab_a
                    revived.embedding = self._update_ema_emb(revived.embedding, det_emb)
                    revived.missed = 0
                    self._active[best_tid] = revived
                    tid = best_tid

            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._active[tid] = _ActiveTrack(
                    track_id=tid,
                    bbox=box,
                    lab_a=det_a,
                    embedding=self._update_ema_emb(None, det_emb),
                    missed=0,
                )
            result.append(tid)
        return result

    def _age_unmatched(self, matched: set[int]) -> None:
        expired = []
        for tid, track in self._active.items():
            if tid not in matched:
                track.missed += 1
                if track.missed > self.max_missed:
                    expired.append(tid)
        for tid in expired:
            trk = self._active.pop(tid)
            if trk.embedding is not None:
                self._lost_gallery[tid] = trk
                if len(self._lost_gallery) > self.max_lost_gallery:
                    oldest = next(iter(self._lost_gallery))
                    del self._lost_gallery[oldest]


def bo_phieu_do_chin(quan_sat: list[tuple[str, float]]) -> tuple[str, float]:
    hop_le = [(n, c) for n, c in quan_sat if n in ("RIPE", "SEMI_RIPE", "UNRIPE")]
    if not hop_le:
        return "UNCERTAIN", 0.0

    nhom: dict[str, list[float]] = {}
    for nhan, conf in hop_le:
        nhom.setdefault(nhan, []).append(conf)

    tot_nhat = max(
        nhom.items(),
        key=lambda item: (len(item[1]), sum(item[1]) / len(item[1])),
    )
    nhan_chot = tot_nhat[0]
    confs = tot_nhat[1]
    return nhan_chot, round(float(sum(confs) / len(confs)), 4)


def chot_chat_luong(
    ds_p_rotten: list[float],
    nguong_nhieu_khung: float = 0.65,
    so_khung_toi_thieu: int = 2,
    nguong_mot_khung: float = 0.85,
) -> tuple[str, float, int]:
    if not ds_p_rotten:
        return "UNCERTAIN", 0.0, 0

    khung_hu = [p for p in ds_p_rotten if p >= nguong_nhieu_khung]
    so_khung_hu = len(khung_hu)
    p_max = max(ds_p_rotten)
    mean_p = sum(ds_p_rotten) / len(ds_p_rotten)

    if len(ds_p_rotten) == 1:
        p0 = ds_p_rotten[0]
        if p0 >= nguong_nhieu_khung:
            return "Rotten", round(float(p0), 4), 1
        if p0 <= (1.0 - nguong_nhieu_khung):
            return "Fresh", round(float(1.0 - p0), 4), 0
        return "UNCERTAIN", round(float(max(p0, 1.0 - p0)), 4), 0

    if so_khung_hu >= so_khung_toi_thieu or p_max >= nguong_mot_khung or mean_p >= 0.50:
        conf = sum(khung_hu) / len(khung_hu) if khung_hu else mean_p
        return "Rotten", round(float(conf), 4), so_khung_hu

    if so_khung_hu >= 1:
        return "UNCERTAIN", round(float(p_max), 4), so_khung_hu

    conf_fresh = sum(1.0 - p for p in ds_p_rotten) / len(ds_p_rotten)
    return "Fresh", round(float(conf_fresh), 4), so_khung_hu


def chon_khung_bang_chung(
    ung_vien: list[dict[str, Any]],
    max_items: int = 3,
    min_gap_s: float = 0.5,
) -> list[dict[str, Any]]:
    if not ung_vien:
        return []
    sap_xep = sorted(ung_vien, key=lambda x: x["p_rotten"], reverse=True)
    da_chon: list[dict[str, Any]] = []
    for item in sap_xep:
        if len(da_chon) >= max_items:
            break
        if all(abs(item["timestamp_s"] - c["timestamp_s"]) >= min_gap_s for c in da_chon):
            da_chon.append(item)
    if not da_chon:
        da_chon.append(sap_xep[0])
    da_chon.sort(key=lambda x: x["timestamp_s"])
    return da_chon


def ve_anh_bang_chung(
    frame_bgr: np.ndarray,
    bbox: BBox,
    qua_id: int,
    timestamp_s: float,
    p_rotten: float,
    do_chin: str,
) -> np.ndarray:
    anh = frame_bgr.copy()
    x, y, bw, bh = bbox
    cv2.rectangle(anh, (x, y), (x + bw, y + bh), (48, 48, 235), 2)

    nhan = f"#{qua_id} ROTTEN {p_rotten * 100:.0f}% | {do_chin} | {timestamp_s:.1f}s"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), _ = cv2.getTextSize(nhan, font, scale, thickness)
    ty = max(th + 8, y - 4)
    tx = min(max(0, x), max(0, anh.shape[1] - tw - 8))
    cv2.rectangle(anh, (tx, ty - th - 6), (tx + tw + 8, ty + 2), (24, 24, 32), -1)
    cv2.putText(anh, nhan, (tx + 4, ty - 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return anh


@dataclass
class _TrackRecord:
    track_id: int
    do_chin_obs: list[tuple[str, float]] = field(default_factory=list)
    p_rotten_obs: list[float] = field(default_factory=list)
    max_det_conf: float = 0.0
    best_area: int = 0
    best_crop: np.ndarray | None = None
    rotten_candidates: list[dict[str, Any]] = field(default_factory=list)

    def add_observation(
        self,
        *,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        bbox: BBox,
        area: int,
        det_conf: float,
        frame_index: int,
        timestamp_s: float,
        do_chin: str,
        do_tin_cay_chin: float,
        p_rotten: float,
    ) -> None:
        self.do_chin_obs.append((do_chin, do_tin_cay_chin))
        self.p_rotten_obs.append(p_rotten)
        if det_conf > self.max_det_conf:
            self.max_det_conf = det_conf

        if area > self.best_area:
            self.best_area = area
            self.best_crop = _cat_va_che_nen_crop(frame_bgr, mask, pad_ratio=0.08)

        # Keep only top-6 highest p_rotten frames in memory per track.
        cand = {
            "frame_index": frame_index,
            "timestamp_s": round(timestamp_s, 2),
            "p_rotten": round(p_rotten, 4),
            "bbox": bbox,
            "do_chin": do_chin,
            "frame_bgr": frame_bgr,
            "mask": mask,
        }
        self.rotten_candidates.append(cand)
        if len(self.rotten_candidates) > 6:
            self.rotten_candidates.sort(key=lambda c: c["p_rotten"], reverse=True)
            del self.rotten_candidates[6:]


def _doc_khung_hinh_video(
    video_path: str | Path,
    sample_fps: float = 2.0,
    max_frames: int = 20,
) -> tuple[list[tuple[int, float, np.ndarray]], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Không thể mở file video")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if 1.0 <= raw_fps <= 120.0 else 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        khung_hinh: list[tuple[int, float, np.ndarray]] = []
        if total_frames > 0:
            dur_est = total_frames / fps
            target_n = min(max_frames, max(1, int(round(dur_est * sample_fps))))
            target_indices = sorted(
                {int(round(i)) for i in np.linspace(0, max(0, total_frames - 1), num=target_n)}
            )
            target_set = set(target_indices)
            max_idx = target_indices[-1]
            frame_idx = 0
            while frame_idx <= max_idx:
                if frame_idx in target_set:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    khung_hinh.append((frame_idx, frame_idx / fps, frame))
                else:
                    if not cap.grab():
                        break
                frame_idx += 1
            if not khung_hinh:
                raise ValueError("Video không có khung hình hợp lệ")
            return khung_hinh, round(float(dur_est), 2)

        # Fallback for streams/webm without CAP_PROP_FRAME_COUNT metadata.
        # Read through the full stream while bounding RAM, then uniformly pick max_frames.
        min_step_s = 1.0 / max(sample_fps, 0.25)
        last_t = -min_step_s
        last_ts_seen = 0.0
        frame_idx = 0
        max_buffer = max(max_frames * 4, max_frames + 4)

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            ts = pos_ms / 1000.0 if pos_ms > 0 else frame_idx / fps
            if ts < last_ts_seen:
                ts = frame_idx / fps
            last_ts_seen = ts

            if ts - last_t >= min_step_s or not khung_hinh:
                khung_hinh.append((frame_idx, ts, frame))
                last_t = ts
                if len(khung_hinh) > max_buffer:
                    khung_hinh = khung_hinh[::2]
                    min_step_s *= 2.0
            frame_idx += 1

        if frame_idx == 0:
            raise ValueError("Video không có khung hình hợp lệ")

        if len(khung_hinh) > max_frames:
            pick = [
                int(round(i))
                for i in np.linspace(0, len(khung_hinh) - 1, num=max_frames)
            ]
            khung_hinh = [khung_hinh[i] for i in sorted(set(pick))]

        thoi_luong_s = max(last_ts_seen, frame_idx / fps)
        return khung_hinh, round(float(thoi_luong_s), 2)
    finally:
        cap.release()


def phan_tich_video(
    video_path: str | Path,
    models: dict[str, Any] | None = None,
    sample_fps: float = 2.0,
    max_frames: int = 20,
    max_size: int = 400,
    detect_fn: Callable[[np.ndarray], list[dict[str, Any]]] | None = None,
    gradcam_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any] | None], np.ndarray] | None = None,
) -> dict[str, Any]:
    t0 = perf_counter()
    cac_mh = models if models is not None else nap_cac_mo_hinh()
    khung_hinh, thoi_luong_s = _doc_khung_hinh_video(
        video_path, sample_fps=sample_fps, max_frames=max_frames
    )

    ham_seg = (
        detect_fn
        if detect_fn is not None
        else (lambda img: phan_doan_nhieu_qua(img, conf=0.35, imgsz=320))
    )
    ham_cam = gradcam_fn if gradcam_fn is not None else tao_gradcam_rotten

    tracker = IoUTracker(iou_threshold=0.25, max_missed=3)
    records: dict[int, _TrackRecord] = {}

    for frame_idx, ts, raw_frame in khung_hinh:
        anh = resize_anh(raw_frame, max_size=max_size)
        detections = ham_seg(anh)
        if not detections:
            tracker.update([])
            continue

        lab_a_img = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)[:, :, 1]
        lab_as = [
            float(lab_a_img[d["mask"] > 0].mean()) if np.any(d["mask"] > 0) else 128.0
            for d in detections
        ]
        masks = [d["mask"] for d in detections]
        ds_chin = _du_doan_do_chin_nhieu_mask(anh, masks, cac_mh["ripeness"])
        ds_cl = du_doan_chat_luong_deep_batch(
            anh, masks, model_bundle=cac_mh.get("deep_quality"), return_embeddings=True
        )
        embeddings = [q.get("embedding") for q in ds_cl]
        track_ids = tracker.update(
            [d["bbox"] for d in detections], lab_as=lab_as, embeddings=embeddings
        )

        for det, tid, kq_chin, kq_cl in zip(detections, track_ids, ds_chin, ds_cl):
            mask = det["mask"]
            rec = records.setdefault(tid, _TrackRecord(track_id=tid))
            rec.add_observation(
                frame_bgr=anh,
                mask=mask,
                bbox=det["bbox"],
                area=int(det.get("area", int(np.count_nonzero(mask)))),
                det_conf=float(det.get("conf", 1.0)),
                frame_index=frame_idx,
                timestamp_s=ts,
                do_chin=str(kq_chin["nhan"]),
                do_tin_cay_chin=float(kq_chin["do_tin_cay"]),
                p_rotten=float(kq_cl.get("p_rotten", 0.0)),
            )

    all_records = list(records.values())
    if len(khung_hinh) >= 4:
        # Keep short 1-frame appearances from quick scene cuts if YOLO confidence is high.
        filtered = [
            r for r in all_records
            if len(r.p_rotten_obs) >= 2 or r.max_det_conf >= 0.75
        ]
        if filtered:
            all_records = filtered

    danh_sach_qua: list[dict[str, Any]] = []
    phan_bo_do_chin = {k: 0 for k in RIPENESS_KEYS}
    so_qua_tuoi = 0
    so_qua_hu = 0

    for idx, rec in enumerate(all_records, start=1):
        do_chin, do_tin_cay_chin = bo_phieu_do_chin(rec.do_chin_obs)
        chat_luong, do_tin_cay_cl, so_khung_hu = chot_chat_luong(rec.p_rotten_obs)

        phan_bo_do_chin[do_chin if do_chin in phan_bo_do_chin else "UNCERTAIN"] += 1
        if chat_luong == "Rotten":
            so_qua_hu += 1
        elif chat_luong == "Fresh":
            so_qua_tuoi += 1

        bang_chung: list[dict[str, Any]] = []
        if chat_luong == "Rotten":
            chosen = chon_khung_bang_chung(rec.rotten_candidates, max_items=2, min_gap_s=0.5)
            for item in chosen:
                anh_khung = ve_anh_bang_chung(
                    item["frame_bgr"],
                    item["bbox"],
                    idx,
                    item["timestamp_s"],
                    item["p_rotten"],
                    do_chin,
                )
                anh_cam = ham_cam(
                    item["frame_bgr"], item["mask"], cac_mh.get("deep_quality")
                )
                bang_chung.append(
                    {
                        "frame_index": item["frame_index"],
                        "timestamp_s": item["timestamp_s"],
                        "p_rotten": item["p_rotten"],
                        "anh_khung_hinh": _ma_hoa_jpeg_base64(anh_khung),
                        "anh_heatmap": _ma_hoa_jpeg_base64(anh_cam),
                    }
                )

        anh_dai_dien = (
            _ma_hoa_jpeg_base64(rec.best_crop)
            if rec.best_crop is not None and rec.best_crop.size > 0
            else None
        )

        danh_sach_qua.append(
            {
                "id": idx,
                "do_chin": do_chin,
                "do_tin_cay_chin": do_tin_cay_chin,
                "chat_luong": chat_luong,
                "do_tin_cay_cl": do_tin_cay_cl,
                "so_khung_thay": len(rec.p_rotten_obs),
                "so_khung_hu": so_khung_hu,
                "p_rotten_max": round(float(max(rec.p_rotten_obs)), 4) if rec.p_rotten_obs else 0.0,
                "anh_dai_dien": anh_dai_dien,
                "bang_chung": bang_chung,
            }
        )

    danh_sach_qua.sort(key=lambda q: (0 if q["chat_luong"] == "Rotten" else 1, q["id"]))
    tong_ms = round((perf_counter() - t0) * 1000.0, 1)

    so_track_1_khung = sum(1 for r in all_records if len(r.p_rotten_obs) == 1)
    return {
        "tong_quan": {
            "tong_so_qua": len(danh_sach_qua),
            "so_qua_tuoi": so_qua_tuoi,
            "so_qua_hu": so_qua_hu,
            "so_track_1_khung": so_track_1_khung,
            "phan_bo_do_chin": phan_bo_do_chin,
            "thoi_luong_s": thoi_luong_s,
            "so_khung_phan_tich": len(khung_hinh),
            "tong_ms": tong_ms,
        },
        "danh_sach_qua": danh_sach_qua,
    }
