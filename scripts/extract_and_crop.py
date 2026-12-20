import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

RAW_DIR = Path("raw_videos")
OUT_DIR = Path("data/deep_quality_cls")
MODEL_PATH = Path("models/yolo11n-seg.pt")

SAMPLE_EVERY_N_FRAMES = 8
MIN_LAPLACIAN_VAR = 10.0
CONF_THRES = 0.15
PAD_RATIO = 0.08
IMG_SIZE = 224
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def is_blurry(img: np.ndarray, threshold: float = MIN_LAPLACIAN_VAR) -> bool:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def crop_largest_object(frame: np.ndarray, model: YOLO, conf: float = CONF_THRES):
    results = model.predict(frame, imgsz=640, conf=conf, verbose=False)
    r = results[0]
    if r.masks is None or r.boxes is None or len(r.boxes) == 0:
        return None

    h, w = frame.shape[:2]
    boxes = r.boxes.xyxy.cpu().numpy()
    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
    idx = int(np.argmax(areas))

    mask = r.masks.data[idx].cpu().numpy()
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    mask_bin = (mask > 0.5).astype(np.uint8)

    x1, y1, x2, y2 = boxes[idx].astype(int)
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * PAD_RATIO), int(bh * PAD_RATIO)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)

    masked = frame.copy()
    masked[mask_bin == 0] = (0, 0, 0)
    crop = masked[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def process_class(cls_name: str, model: YOLO):
    cls_dir = RAW_DIR / cls_name
    videos = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS])
    if len(videos) < 2:
        raise ValueError(f"Cần ít nhất 2 video trong {cls_dir}")

    val_video = videos[-1]
    print(f"[{cls_name}] Tổng {len(videos)} video | Val: {val_video.name}")

    for vid in videos:
        split = "val" if vid == val_video else "train"
        save_dir = OUT_DIR / split / cls_name
        save_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(vid))
        frame_idx = saved = no_mask = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % SAMPLE_EVERY_N_FRAMES == 0:
                crop = crop_largest_object(frame, model)
                if crop is None:
                    no_mask += 1
                else:
                    out_path = save_dir / f"{vid.stem}_f{frame_idx:05d}.jpg"
                    cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    saved += 1
            frame_idx += 1
        cap.release()
        print(
            f"  - {vid.name} -> {split}: lưu {saved} | "
            f"tổng frame: {frame_idx} | không thấy mask: {no_mask}"
        )

def main():
    model = YOLO(str(MODEL_PATH))
    for cls_name in ("fresh", "rotten"):
        process_class(cls_name, model)
    print("Hoàn tất trích xuất & crop!")


if __name__ == "__main__":
    main()