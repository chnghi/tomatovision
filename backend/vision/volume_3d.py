from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from backend.vision.deep_seg import phan_doan_deep
from backend.vision.features import phan_doan_hybrid_or_grabcut

matplotlib.use("Agg")


def _ve_hinh_3d_base64(
    grid: np.ndarray,
    buoc: float,
    the_tich_cm3: float | None,
    khoi_luong_g: float | None,
) -> str:
    pts = np.argwhere(grid)
    if len(pts) > 3500:
        idx = np.linspace(0, len(pts) - 1, 3500, dtype=int)
        pts = pts[idx]

    fig = plt.figure(figsize=(4.5, 4.2), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    if len(pts) > 0:
        x = pts[:, 2] * buoc
        y = pts[:, 0] * buoc
        z = -pts[:, 1] * buoc
        ax.scatter(x, y, z, c=z, cmap="autumn", s=8, alpha=0.65)
        ax.set_box_aspect([1, 1, 1])

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    tieu_de = "Mô phỏng 3D (Visual Hull)"
    if the_tich_cm3 is not None and khoi_luong_g is not None:
        tieu_de += f"\n{the_tich_cm3:.1f} cm³ · {khoi_luong_g:.1f} g"
    ax.set_title(tieu_de, fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    ma = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{ma}"


def _trich_luoi_3d(grid: np.ndarray) -> dict[str, list]:
    if not np.any(grid):
        return {"verts": [], "faces": []}

    pad = np.pad(grid.astype(np.float32), 2, mode="constant", constant_values=0.0)
    lam_muot = gaussian_filter(pad, sigma=1.0)
    verts, faces, _, _ = marching_cubes(lam_muot, level=0.5, step_size=1)
    if len(faces) > 6000:
        verts, faces, _, _ = marching_cubes(lam_muot, level=0.5, step_size=2)

    # Chuyển trục (z, y, x) -> (x, y_up, z) và chuẩn hóa vào [-1, 1]
    dinh = np.stack([verts[:, 2], -verts[:, 1], verts[:, 0]], axis=1)
    dinh = dinh - dinh.mean(axis=0)
    max_abs = float(np.max(np.abs(dinh)))
    if max_abs > 0.0:
        dinh = dinh / max_abs

    return {
        "verts": np.round(dinh, 4).tolist(),
        "faces": faces.astype(int).tolist(),
    }


def uoc_luong_3d_tu_nhieu_goc(
    ds_anh: list[np.ndarray],
    px_cm: float | None = None,
    ty_le_resize: float = 1.0,
    rho: float = 0.95,
    do_phan_giai_voxel: int = 48,
    mode: str = "deep",
    ds_mask: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    if len(ds_anh) < 2 or len(ds_anh) > 4:
        raise ValueError("Cần từ 2 đến 4 ảnh ở các góc khác nhau")

    masks: list[np.ndarray] = []
    thong_tin_tam: list[tuple[float, float]] = []
    max_span = 0

    for i, anh in enumerate(ds_anh):
        if ds_mask is not None:
            m = ds_mask[i]
        else:
            m = phan_doan_deep(anh) if mode == "deep" else phan_doan_hybrid_or_grabcut(anh)

        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            raise ValueError(f"Không phát hiện được trái cà chua ở góc {i + 1}")

        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        max_span = max(max_span, x2 - x1 + 1, y2 - y1 + 1)
        masks.append(m > 0)
        thong_tin_tam.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

    n = int(do_phan_giai_voxel)
    ban_kinh = max_span / 2.0
    buoc = max_span / float(n)
    truc = np.linspace(-ban_kinh + buoc / 2.0, ban_kinh - buoc / 2.0, n, dtype=np.float32)
    gz, gy, gx = np.meshgrid(truc, truc, truc, indexing="ij")

    grid = np.ones((n, n, n), dtype=bool)
    so_goc = len(masks)

    for k in range(so_goc):
        theta = 2.0 * np.pi * k / float(so_goc)
        u = gx * np.cos(theta) + gz * np.sin(theta)
        v = gy

        cx, cy = thong_tin_tam[k]
        m = masks[k]
        cao_m, rong_m = m.shape

        col = np.rint(cx + u).astype(np.int32)
        row = np.rint(cy + v).astype(np.int32)
        hop_le = (col >= 0) & (col < rong_m) & (row >= 0) & (row < cao_m)

        trong_mask = np.zeros_like(grid)
        trong_mask[hop_le] = m[row[hop_le], col[hop_le]]
        grid &= trong_mask

    so_voxel = int(np.sum(grid))
    the_tich_px3 = float(so_voxel) * (buoc ** 3)

    the_tich_cm3 = None
    khoi_luong_g = None
    if px_cm is not None and px_cm > 0.0 and ty_le_resize > 0.0:
        s = px_cm * ty_le_resize
        the_tich_cm3 = round(the_tich_px3 / (s ** 3), 2)
        khoi_luong_g = round(the_tich_cm3 * rho, 2)

    anh_3d_b64 = _ve_hinh_3d_base64(grid, buoc, the_tich_cm3, khoi_luong_g)
    mesh_3d = _trich_luoi_3d(grid)

    return {
        "so_goc": so_goc,
        "so_voxel": so_voxel,
        "the_tich_px3": round(the_tich_px3, 2),
        "the_tich_cm3": the_tich_cm3,
        "khoi_luong_g": khoi_luong_g,
        "rho": rho,
        "anh_3d_b64": anh_3d_b64,
        "mesh_3d": mesh_3d,
    }
