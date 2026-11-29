import argparse
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import cv2
import csv

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pending_rows(goc, queue=None, include_decided=False):
    ds = [a for a in read_rows(goc / "data/splits/manifest.csv")
          if a["bai_toan"] == "quality_grading"
          and a["trang_thai"] == "cho_kiem_tra"]
    if queue is not None:
        # A queue selects/order images only; its label/count is never copied.
        manifest = {a["duong_dan"]: a for a in ds}
        selected, seen = [], set()
        for a in read_rows(queue):
            path = a["duong_dan"]
            if path not in manifest or a["nhan"] != manifest[path]["nhan"]:
                raise ValueError("Queue/manifest mismatch: " + path)
            if path not in seen and (include_decided or a.get("de_xuat", "0") == "0"):
                selected.append(manifest[path])
                seen.add(path)
        ds = selected
    out = goc / "data/splits/quality_review.csv"
    da_duyet = {a["duong_dan"] for a in read_rows(out)} if out.exists() else set()
    return [a for a in ds if a["duong_dan"] not in da_duyet], da_duyet


def main():
    parser = argparse.ArgumentParser(description="Human review; append only after a key press")
    parser.add_argument("--queue", type=Path, help="Proposal/queue CSV; defaults to uncertain entries")
    parser.add_argument("--include-decided", action="store_true", help="Also check automatic 1/2 proposals")
    parser.add_argument("--list-only", action="store_true", help="Check queue without opening windows or writing")
    parser.add_argument("--limit", type=int, help="Maximum number of images this session")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    goc = Path(__file__).resolve().parents[1]
    out = goc / "data/splits/quality_review.csv"
    ds, da_duyet = pending_rows(goc, args.queue, args.include_decided)
    if args.limit is not None:
        ds = ds[:args.limit]
    print(f"Con {len(ds)} anh trong hang doi; da duyet {len(da_duyet)} anh")
    if args.list_only:
        for a in ds:
            print(a["nhan"], a["duong_dan"])
        return
    print("1: Mot trai | 2: Nhieu trai | 0: Khong ro | S: Bo qua | Q: Dung va luu")
    print("Chi phim bam cua nguoi duyet moi duoc ghi vao quality_review.csv")
    moi = not out.exists() or out.stat().st_size == 0
    try:
        with out.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if moi:
                writer.writerow(["duong_dan", "nhan", "so_trai"])
            for i, a in enumerate(ds, 1):
                path = a["duong_dan"]
                with Image.open(goc / "data/raw" / path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.thumbnail((850, 650))
                    anh = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                print(f"[{i}/{len(ds)}] {a['nhan']} {path}")
                cv2.imshow("Quality Review", anh)
                while True:
                    phim = cv2.waitKey(0) & 0xFF
                    if phim in [ord("1"), ord("2"), ord("0"), ord("s"), ord("q"), 27]:
                        break
                if phim in [ord("q"), 27]:
                    break
                if phim == ord("s"):
                    continue
                writer.writerow([path, a["nhan"], chr(phim)])
                f.flush()
                da_duyet.add(path)
                print(f"Da duyet: {len(da_duyet)}")
    finally:
        cv2.destroyAllWindows()
    print("Da luu tien do")


if __name__ == "__main__":
    main()
