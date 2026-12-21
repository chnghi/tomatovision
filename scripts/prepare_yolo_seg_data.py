from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/yolo_seg_tomato"
CHART_DIR = ROOT / "reports/charts"


def _poly_area(poly: list[float]) -> float:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _chuan_hoa_polygon(poly: list[float], w: int, h: int) -> list[float] | None:
    if len(poly) < 6 or w <= 0 or h <= 0:
        return None
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
    return pts.reshape(-1).tolist()


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for sp in ("train", "val", "test"):
        (OUT_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    img_splits_df = pd.read_csv(ROOT / "data/splits/laboro_images.csv")
    split_by_rel: dict[str, tuple[str, str]] = {}
    for _, r in img_splits_df.iterrows():
        rel_norm = str(r["anh"]).replace("\\", "/")
        split_by_rel[rel_norm] = (str(r["id_anh"]), str(r["split"]))

    # Kiểm tra không trùng ảnh giữa các tập
    seen_ids = defaultdict(set)
    for rel, (img_id, sp) in split_by_rel.items():
        seen_ids[sp].add(Path(rel).name)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if seen_ids[a] & seen_ids[b]:
            raise ValueError(f"Rò rỉ tên ảnh giữa {a} và {b}")

    stats = {
        "train": {"images": 0, "instances": 0, "multi_poly_anns": 0, "skipped_anns": 0},
        "val": {"images": 0, "instances": 0, "multi_poly_anns": 0, "skipped_anns": 0},
        "test": {"images": 0, "instances": 0, "multi_poly_anns": 0, "skipped_anns": 0},
    }

    vis_samples: list[tuple[Path, Path, str]] = []
    coord_min, coord_max = 1.0, 0.0

    for json_name, folder in (("train.json", "train"), ("test.json", "test")):
        coco = json.loads(
            (ROOT / "data/raw/laboro_tomato/annotations" / json_name).read_text(
                encoding="utf-8"
            )
        )
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_img[int(ann["image_id"])].append(ann)

        for im_info in coco["images"]:
            fname = str(im_info["file_name"])
            rel_path = f"data/raw/laboro_tomato/{folder}/{fname}"
            if rel_path not in split_by_rel:
                raise KeyError(f"Không thấy {rel_path} trong laboro_images.csv")

            img_id, sp = split_by_rel[rel_path]
            src_img = ROOT / rel_path
            if not src_img.exists():
                raise FileNotFoundError(src_img)

            w, h = int(im_info["width"]), int(im_info["height"])
            dst_img = OUT_DIR / "images" / sp / f"{img_id}{src_img.suffix.lower()}"
            dst_lbl = OUT_DIR / "labels" / sp / f"{img_id}.txt"
            shutil.copy2(src_img, dst_img)

            lines = []
            for ann in anns_by_img[int(im_info["id"])]:
                seg = ann.get("segmentation")
                if not isinstance(seg, list) or len(seg) == 0:
                    stats[sp]["skipped_anns"] += 1
                    continue
                if len(seg) > 1:
                    stats[sp]["multi_poly_anns"] += 1
                # Chọn mảnh polygon lớn nhất đại diện cho 1 instance để không nhân đôi đối tượng
                best_poly = max(seg, key=_poly_area)
                norm = _chuan_hoa_polygon(best_poly, w, h)
                if norm is None:
                    stats[sp]["skipped_anns"] += 1
                    continue
                coord_min = min(coord_min, min(norm))
                coord_max = max(coord_max, max(norm))
                coords_str = " ".join(f"{v:.6f}" for v in norm)
                lines.append(f"0 {coords_str}")
                stats[sp]["instances"] += 1

            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            stats[sp]["images"] += 1

            if len(vis_samples) < 4 and sp == "train" and len(lines) >= 3:
                vis_samples.append((dst_img, dst_lbl, f"{img_id} ({len(lines)} trái)"))

    yaml_text = (
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: tomato\n"
    )
    (OUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "coord_min": round(coord_min, 6),
        "coord_max": round(coord_max, 6),
        "splits": stats,
        "total_images": sum(v["images"] for v in stats.values()),
        "total_instances": sum(v["instances"] for v in stats.values()),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Vẽ phân bố dữ liệu YOLO Segmentation
    sps = ["train", "val", "test"]
    imgs_cnt = [stats[s]["images"] for s in sps]
    inst_cnt = [stats[s]["instances"] for s in sps]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=150)
    axes[0].bar(sps, imgs_cnt, color=["#16a34a", "#f59e0b", "#2563eb"])
    axes[0].set_title("Số lượng ảnh gốc theo tập")
    axes[0].set_ylabel("Số ảnh")
    for i, v in enumerate(imgs_cnt):
        axes[0].text(i, v + 8, str(v), ha="center", fontsize=9, fontweight="bold")

    axes[1].bar(sps, inst_cnt, color=["#16a34a", "#f59e0b", "#2563eb"])
    axes[1].set_title("Số lượng instance (0: tomato) theo tập")
    axes[1].set_ylabel("Số instance")
    for i, v in enumerate(inst_cnt):
        axes[1].text(i, v + 100, str(v), ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Phân bố dữ liệu YOLO Segmentation (Laboro Tomato)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "yolo_data_distribution.png", dpi=150)
    plt.close(fig)

    # Vẽ kiểm tra trực quan mẫu polygon
    if vis_samples:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=150)
        for ax, (im_p, lb_p, cap) in zip(axes.flat, vis_samples):
            im = cv2.cvtColor(cv2.imread(str(im_p)), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            overlay = im.copy()
            for ln in lb_p.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                pts = np.asarray([float(x) for x in parts[1:]], dtype=np.float64).reshape(-1, 2)
                pts[:, 0] *= w
                pts[:, 1] *= h
                pts_i = np.round(pts).astype(np.int32)
                cv2.polylines(overlay, [pts_i], True, (255, 60, 60), 3)
            ax.imshow(overlay)
            ax.set_title(cap, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("Kiểm tra trực quan Polygon YOLO Segmentation (0: tomato)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(CHART_DIR / "yolo_data_samples.png", dpi=150)
        plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
