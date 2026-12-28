"""Download ONLY tomato_01 & tomato_02 from Zenodo NeSTCount (record 21636487) via HTTP Range,
assemble MP4 videos + MOT gt.txt, and evaluate TomatoVision v3 tracking (MOTA, IDF1, IDSW, FP, FN).
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import cv2
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_mot_gt import evaluate_video_with_mot_gt

ZENODO_URL = "https://zenodo.org/api/records/21636487/files/data.zip/content"
OUT_DIR = ROOT / "data/external/nestcount_mot"
MOT_GT_DIR = ROOT / "data/external/mot_gt"
OUT_JSON = ROOT / "outputs/nestcount_mot_eval.json"


class BufferedRemoteZip(io.IOBase):
    """Seekable HTTP Range reader with a 4 MB read-ahead buffer for fast sequential extraction."""

    def __init__(self, url: str, chunk_size: int = 4 * 1024 * 1024) -> None:
        self.url = url
        self.chunk_size = chunk_size
        self.sess = requests.Session()
        r = self.sess.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self._buf = b""
        self._buf_start = 0
        self._buf_end = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""

        # Serve from cache if fully inside current buffer
        if self._buf_start <= self.pos and self.pos + n <= self._buf_end:
            off = self.pos - self._buf_start
            self.pos += n
            return self._buf[off : off + n]

        # Fetch max(n, chunk_size) bytes starting at self.pos
        fetch_n = min(max(n, self.chunk_size), self.size - self.pos)
        r = self.sess.get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{self.pos + fetch_n - 1}"},
            timeout=120,
        )
        r.raise_for_status()
        data = r.content
        self._buf = data
        self._buf_start = self.pos
        self._buf_end = self.pos + len(data)
        self.pos += n
        return data[:n]


def download_sequences(seqs: tuple[str, ...] = ("tomato_01", "tomato_02")) -> dict[str, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MOT_GT_DIR.mkdir(parents=True, exist_ok=True)
    seq_dirs: dict[str, Path] = {}

    t0 = perf_counter()
    with zipfile.ZipFile(BufferedRemoteZip(ZENODO_URL)) as zf:
        for seq in seqs:
            seq_dir = OUT_DIR / seq
            seq_dirs[seq] = seq_dir
            pref = f"data/benchmark_data/{seq}/"
            entries = sorted(
                (i for i in zf.infolist() if i.filename.startswith(pref) and not i.is_dir()),
                key=lambda i: i.header_offset,
            )
            existing = len(list((seq_dir / "img1").glob("*.jpg"))) if (seq_dir / "img1").exists() else 0
            if existing >= 800 and (seq_dir / "gt/gt.txt").exists():
                print(f"[{seq}] Already downloaded ({existing} frames), skipping.")
                continue

            print(f"[{seq}] Extracting {len(entries)} files...")
            for idx, info in enumerate(entries, start=1):
                rel = info.filename[len(pref) :]
                dst = seq_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(info))
                if idx % 200 == 0 or idx == len(entries):
                    print(f"  [{seq}] {idx}/{len(entries)} ({perf_counter() - t0:.1f}s)")

            # Copy gt.txt to standard mot_gt folder
            gt_src = seq_dir / "gt/gt.txt"
            if gt_src.exists():
                (MOT_GT_DIR / f"nestcount_{seq}_gt.txt").write_bytes(gt_src.read_bytes())

    return seq_dirs


def build_mp4(seq_dir: Path, out_mp4: Path, fps: float = 30.0) -> Path:
    if out_mp4.exists() and out_mp4.stat().st_size > 1_000_000:
        return out_mp4
    imgs = sorted((seq_dir / "img1").glob("*.jpg"))
    assert imgs, f"No frames in {seq_dir / 'img1'}"
    first = cv2.imread(str(imgs[0]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), f"Cannot open VideoWriter for {out_mp4}"
    for p in imgs:
        im = cv2.imread(str(p))
        if im is not None:
            writer.write(im)
    writer.release()
    print(f"Built {out_mp4.name} ({len(imgs)} frames, {out_mp4.stat().st_size / (1024*1024):.1f} MB)")
    return out_mp4


def main() -> None:
    seq_dirs = download_sequences(("tomato_01", "tomato_02"))
    all_results: dict[str, object] = {}

    for seq, sdir in seq_dirs.items():
        mp4_path = build_mp4(sdir, OUT_DIR / f"{seq}.mp4", fps=30.0)
        gt_path = MOT_GT_DIR / f"nestcount_{seq}_gt.txt"
        all_results[seq] = {}
        for mf, sfps in ((20, 2.0), (60, 3.0), (160, 6.0), (800, 30.0)):
            print(f"Evaluating {seq} (max_frames={mf}, sample_fps={sfps})...")
            res = evaluate_video_with_mot_gt(
                mp4_path, gt_path, sample_fps=sfps, max_frames=mf, iou_match_thr=0.30
            )
            all_results[seq][f"max_{mf}"] = res
            print(
                f"  -> MOTA={res['MOTA']}, IDF1={res['IDF1']}, P={res['Precision']}, R={res['Recall']}, "
                f"IDSW={res['ID_switches']}, pred_tracks={res['pred_unique_tracks']}/{res['gt_unique_fruits_in_sampled_frames']}"
            )

    OUT_JSON.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    print(json.dumps(all_results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
