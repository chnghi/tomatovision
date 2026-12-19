import math

import numpy as np

from backend.vision.volume_3d import uoc_luong_3d_tu_nhieu_goc


def test_uoc_luong_3d_hinh_cau_ly_thuyet():
    r = 40.0
    mask = np.zeros((120, 120), dtype=np.uint8)
    y, x = np.ogrid[:120, :120]
    mask[(x - 60) ** 2 + (y - 60) ** 2 <= r ** 2] = 255

    ds_anh = [np.zeros((120, 120, 3), dtype=np.uint8) for _ in range(4)]
    ds_mask = [mask for _ in range(4)]

    kq = uoc_luong_3d_tu_nhieu_goc(
        ds_anh,
        px_cm=20.0,
        ty_le_resize=1.0,
        rho=0.95,
        do_phan_giai_voxel=48,
        ds_mask=ds_mask,
    )

    r_cm = r / 20.0
    v_cau_cm3 = (4.0 / 3.0) * math.pi * (r_cm ** 3)
    # 4 góc cách đều 360/4 = 90 độ cho Visual Hull lý thuyết là khối Steinmetz (16/3)*R^3
    v_steinmetz_cm3 = (16.0 / 3.0) * (r_cm ** 3)
    sai_so_vh_pct = abs(kq["the_tich_cm3"] - v_steinmetz_cm3) / v_steinmetz_cm3 * 100.0
    sai_so_cau_pct = abs(kq["the_tich_cm3"] - v_cau_cm3) / v_cau_cm3 * 100.0
    assert sai_so_vh_pct < 5.0
    assert sai_so_cau_pct < 28.0
    assert kq["khoi_luong_g"] > 0
    assert kq["anh_3d_b64"].startswith("data:image/png;base64,")
    mesh = kq["mesh_3d"]
    assert len(mesh["verts"]) > 0 and len(mesh["faces"]) > 0
    assert len(mesh["colors"]) == len(mesh["verts"])
    verts_np = np.array(mesh["verts"])
    assert np.all(verts_np >= -1.0001) and np.all(verts_np <= 1.0001)
    colors_np = np.array(mesh["colors"])
    assert np.all(colors_np >= 0) and np.all(colors_np <= 255)
