from pathlib import Path

import cv2
import numpy as np
import torch

from backend.vision import video_eval
from backend.vision.deep_quality import tao_backbone_chat_luong, tao_gradcam_rotten
from backend.vision.video_eval import (
    IoUTracker,
    bo_phieu_do_chin,
    chon_khung_bang_chung,
    chot_chat_luong,
    phan_tich_video,
)


def _tao_video_gia(path: Path, so_khung: int = 12, fps: float = 6.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (240, 160))
    assert writer.isOpened()
    for _ in range(so_khung):
        frame = np.full((160, 240, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (65, 80), 32, (20, 30, 210), -1)   # Left tomato (red)
        cv2.circle(frame, (175, 80), 32, (30, 190, 40), -1)  # Right tomato (green)
        writer.write(frame)
    writer.release()


def test_iou_tracker_nhieu_qua():
    tracker = IoUTracker(iou_threshold=0.25, max_missed=2)
    ids1 = tracker.update([(10, 10, 40, 40), (100, 10, 40, 40)])
    assert ids1 == [1, 2]

    # Slight movement keeps same IDs
    ids2 = tracker.update([(12, 11, 40, 40), (98, 12, 40, 40)])
    assert ids2 == [1, 2]

    # Tomato 2 briefly occluded for 1 frame, then returns
    ids3 = tracker.update([(12, 11, 40, 40)])
    assert ids3 == [1]
    ids4 = tracker.update([(12, 11, 40, 40), (100, 10, 40, 40), (180, 50, 30, 30)])
    assert ids4 == [1, 2, 3]

    # Scene cut: red tomato at same bbox as green tomato must start a new track
    ids_green = tracker.update([(12, 11, 40, 40)], lab_as=[105.0])
    ids_red = tracker.update([(12, 11, 40, 40)], lab_as=[165.0])
    assert ids_red[0] != ids_green[0]

    # Fast motion (IoU == 0, but centroid distance <= 1.15*diag and same color) keeps same ID
    fast_tracker = IoUTracker(iou_threshold=0.25, max_missed=2)
    f1 = fast_tracker.update([(10, 10, 40, 40)], lab_as=[155.0])
    f2 = fast_tracker.update([(52, 10, 40, 40)], lab_as=[156.0])
    assert f1 == f2

    # Re-ID lost gallery: tomato leaves frame for > max_missed frames, then returns elsewhere
    reid_tracker = IoUTracker(iou_threshold=0.25, max_missed=2, reid_cosine_threshold=0.82)
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    r1 = reid_tracker.update([(10, 10, 40, 40)], lab_as=[160.0], embeddings=[emb_a])
    assert r1 == [1]
    for _ in range(4):  # > max_missed -> moves to lost_gallery
        reid_tracker.update([])
    # Returns at a completely different position with same embedding (unnormalized) & color -> recovers ID 1
    r_back = reid_tracker.update([(180, 120, 40, 40)], lab_as=[158.0], embeddings=[emb_a * 5.0])
    assert r_back == [1]
    # Different tomato embedding gets new ID 2
    r_new = reid_tracker.update(
        [(180, 120, 40, 40), (10, 10, 40, 40)],
        lab_as=[158.0, 110.0],
        embeddings=[emb_a, emb_b],
    )
    assert r_new == [1, 2]


def test_bo_phieu_do_chin():
    nhan, conf = bo_phieu_do_chin(
        [("SEMI_RIPE", 0.7), ("RIPE", 0.8), ("RIPE", 0.9), ("UNCERTAIN", 0.0)]
    )
    assert nhan == "RIPE"
    assert conf == 0.85

    assert bo_phieu_do_chin([("UNCERTAIN", 0.0)]) == ("UNCERTAIN", 0.0)


def test_chot_chat_luong_hu_mot_mat():
    # Only 2 of 8 frames show rot (rotating tomato) -> still Rotten
    cl, conf, so_hu = chot_chat_luong([0.1, 0.15, 0.2, 0.72, 0.80, 0.1, 0.12, 0.08])
    assert cl == "Rotten"
    assert so_hu == 2
    assert conf >= 0.75

    # Single very clear rotten frame -> Rotten
    cl2, _, _ = chot_chat_luong([0.05, 0.1, 0.90, 0.1, 0.05])
    assert cl2 == "Rotten"

    # Clean tomato -> Fresh
    cl3, conf3, so_hu3 = chot_chat_luong([0.05, 0.12, 0.20, 0.08, 0.15])
    assert cl3 == "Fresh"
    assert so_hu3 == 0
    assert conf3 > 0.8

    # Edge case: single frame 84% Rotten must be Rotten, NEVER Fresh 16%
    cl4, conf4, so_hu4 = chot_chat_luong([0.84])
    assert cl4 == "Rotten" and conf4 == 0.84 and so_hu4 == 1

    # Edge case: 1 borderline 78% frame among clean frames -> UNCERTAIN (not Fresh)
    cl5, _, _ = chot_chat_luong([0.10, 0.78, 0.12, 0.08])
    assert cl5 == "UNCERTAIN"

    # Edge case: mean_p >= 0.50 -> Rotten
    cl6, _, _ = chot_chat_luong([0.55, 0.52])
    assert cl6 == "Rotten"


def test_chon_khung_bang_chung_gian_cach():
    ds = [
        {"timestamp_s": 0.2, "p_rotten": 0.91},
        {"timestamp_s": 0.4, "p_rotten": 0.95},
        {"timestamp_s": 1.1, "p_rotten": 0.88},
        {"timestamp_s": 2.0, "p_rotten": 0.82},
    ]
    chosen = chon_khung_bang_chung(ds, max_items=3, min_gap_s=0.5)
    assert [c["timestamp_s"] for c in chosen] == [0.4, 1.1, 2.0]


def test_phan_tich_video_nhieu_qua_va_bang_chung(tmp_path: Path, monkeypatch):
    video_path = tmp_path / "sample.avi"
    _tao_video_gia(video_path, so_khung=12, fps=6.0)

    def fake_detect(img: np.ndarray):
        h, w = img.shape[:2]
        m1 = np.zeros((h, w), dtype=np.uint8)
        m2 = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(m1, (int(w * 0.27), h // 2), max(10, h // 5), 255, -1)
        cv2.circle(m2, (int(w * 0.73), h // 2), max(10, h // 5), 255, -1)
        return [
            {"mask": m1, "bbox": cv2.boundingRect(m1), "conf": 0.95, "area": int(np.count_nonzero(m1))},
            {"mask": m2, "bbox": cv2.boundingRect(m2), "conf": 0.93, "area": int(np.count_nonzero(m2))},
        ]

    def fake_ripeness_batch(_img, masks, _goi):
        out = []
        for mask in masks:
            xs = np.where(mask > 0)[1]
            is_left = float(xs.mean()) < mask.shape[1] / 2
            out.append(
                {
                    "nhan": "RIPE" if is_left else "UNRIPE",
                    "do_tin_cay": 0.91 if is_left else 0.88,
                }
            )
        return out

    def fake_quality_batch(_img, masks, model_bundle=None, return_embeddings=False):
        _ = (model_bundle, return_embeddings)
        out = []
        for mask in masks:
            xs = np.where(mask > 0)[1]
            is_left = float(xs.mean()) < mask.shape[1] / 2
            if is_left:
                out.append({"nhan": "Rotten", "do_tin_cay": 0.92, "p_rotten": 0.92})
            else:
                out.append({"nhan": "Fresh", "do_tin_cay": 0.94, "p_rotten": 0.06})
        return out

    def fake_gradcam(img, mask, _bundle=None):
        return video_eval._cat_va_che_nen_crop(img, mask)

    monkeypatch.setattr(video_eval, "_du_doan_do_chin_nhieu_mask", fake_ripeness_batch)
    monkeypatch.setattr(video_eval, "du_doan_chat_luong_deep_batch", fake_quality_batch)

    kq = phan_tich_video(
        video_path,
        models={"ripeness": {}, "deep_quality": {}},
        sample_fps=3.0,
        max_frames=12,
        detect_fn=fake_detect,
        gradcam_fn=fake_gradcam,
    )

    tq = kq["tong_quan"]
    assert tq["tong_so_qua"] == 2
    assert tq["so_qua_hu"] == 1
    assert tq["so_qua_tuoi"] == 1
    assert tq["phan_bo_do_chin"]["RIPE"] == 1
    assert tq["phan_bo_do_chin"]["UNRIPE"] == 1
    assert tq["phan_bo_do_chin"]["SEMI_RIPE"] == 0

    qua_hu = [q for q in kq["danh_sach_qua"] if q["chat_luong"] == "Rotten"][0]
    qua_tuoi = [q for q in kq["danh_sach_qua"] if q["chat_luong"] == "Fresh"][0]

    assert qua_hu["do_chin"] == "RIPE"
    assert len(qua_hu["bang_chung"]) >= 1
    assert qua_hu["bang_chung"][0]["anh_khung_hinh"].startswith("data:image/jpeg;base64,")
    assert qua_hu["bang_chung"][0]["anh_heatmap"].startswith("data:image/jpeg;base64,")

    assert qua_tuoi["do_chin"] == "UNRIPE"
    assert qua_tuoi["bang_chung"] == []


def test_tao_gradcam_rotten_smoke():
    img = np.full((120, 120, 3), 40, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(img, (60, 60), 30, (25, 35, 190), -1)
    cv2.circle(img, (60, 60), 6, (0, 0, 0), -1)  # Pure black rot spot inside mask
    cv2.circle(mask, (60, 60), 30, 255, -1)

    net = tao_backbone_chat_luong(num_classes=2, pretrained=False).eval()
    bundle = {"net": net, "device": torch.device("cpu"), "classes": ["Fresh", "Rotten"]}

    out = tao_gradcam_rotten(img, mask, model_bundle=bundle)
    assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
    assert out.size > 0


def test_gradcam_and_batch_inference_thread_safe():
    from concurrent.futures import ThreadPoolExecutor
    from backend.vision.deep_quality import du_doan_chat_luong_deep_batch

    img = np.full((120, 120, 3), 40, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(img, (60, 60), 30, (25, 35, 190), -1)
    cv2.circle(mask, (60, 60), 30, 255, -1)

    net = tao_backbone_chat_luong(num_classes=2, pretrained=False).eval()
    bundle = {"net": net, "device": torch.device("cpu"), "classes": ["Fresh", "Rotten"]}

    def run_cam(_i: int):
        res = tao_gradcam_rotten(img, mask, model_bundle=bundle)
        assert res.shape[2] == 3

    def run_inf(_i: int):
        res = du_doan_chat_luong_deep_batch(img, [mask], model_bundle=bundle)
        assert len(res) == 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(run_cam if i % 2 == 0 else run_inf, i) for i in range(8)]
        for f in futs:
            f.result()


def test_do_chin_qua_nho_trong_khung_hinh_lon():
    from backend.vision.pipeline import _du_doan_do_chin_tu_mask, nap_cac_mo_hinh
    from backend.vision.ripeness import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.exists():
        return

    cac_mh = nap_cac_mo_hinh()
    # Small tomatoes (~1.3% of 640x360 frame) must not be rejected as UNCERTAIN.
    for bgr, expected in (
        ((35, 165, 55), "UNRIPE"),
        ((25, 35, 205), "RIPE"),
    ):
        frame = np.full((360, 640, 3), 25, dtype=np.uint8)
        mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.circle(frame, (120, 180), 30, bgr, -1)
        cv2.circle(mask, (120, 180), 30, 255, -1)
        kq = _du_doan_do_chin_tu_mask(frame, mask, cac_mh["ripeness"])
        assert kq["nhan"] == expected, f"Expected {expected}, got {kq}"
