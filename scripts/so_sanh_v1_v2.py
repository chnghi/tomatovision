from __future__ import annotations

from pathlib import Path

import pandas as pd

from backend.vision.pipeline import nap_cac_mo_hinh, phan_tich_tu_duong_dan


def main() -> None:
    goc = Path(__file__).resolve().parents[1]
    cac_mh = nap_cac_mo_hinh()

    q_df = pd.read_csv(goc / "data/splits/quality_split.csv")
    q_test = q_df[q_df["split"] == "test"]
    fresh_p = goc / "data/raw" / q_test[q_test["nhan"] == "fresh"].iloc[0]["duong_dan"]
    rotten_p = goc / "data/raw" / q_test[q_test["nhan"] == "rotten"].iloc[0]["duong_dan"]

    ds_mau = [
        ("RIPE", goc / "outputs/demo_samples/ripe_1_test_2_27.png"),
        ("UNRIPE", goc / "outputs/demo_samples/unripe_1_test_0_3.png"),
        ("SEMI_RIPE", goc / "outputs/demo_samples/semi_ripe_1_test_0_0.png"),
        ("FRESH", fresh_p),
        ("ROTTEN", rotten_p),
    ]

    dong = []
    for ten, p in ds_mau:
        for mode in ("classic", "deep"):
            kq = phan_tich_tu_duong_dan(p, models=cac_mh, mode=mode)
            dong.append(
                {
                    "Mau": ten,
                    "Mode": mode,
                    "Do_chin": f"{kq['do_chin']['nhan']} ({kq['do_chin']['do_tin_cay']:.2f})",
                    "Chat_luong": f"{kq['chat_luong']['nhan']} ({kq['chat_luong']['do_tin_cay']:.2f})",
                    "KT_pct": kq["khuyet_tat"]["ty_le_pct"],
                    "Tong_ms": kq["tong_ms"],
                }
            )

    bang = pd.DataFrame(dong)
    print("\n=== So sánh V1 (classic) vs V2 (deep) ===")
    print(bang.to_string(index=False))


if __name__ == "__main__":
    main()
