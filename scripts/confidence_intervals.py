"""Khoảng tin cậy Wilson 95% cho các tỷ lệ chính, tính từ ma trận nhầm lẫn đã công bố."""

from __future__ import annotations

from math import sqrt
from pathlib import Path

Z = 1.96

# (tên, số đúng, tổng) lấy từ reports/quality_results.md (Test Quality) và ripeness Test.
MUC = [
    ("Quality Test: Accuracy", 132 + 29, 168),
    ("Quality Test: Recall Rotten", 29, 34),
    ("Quality Test: Recall Fresh", 132, 134),
    ("Ripeness Test: Accuracy", 1891, 1996),
    ("Ripeness Test: Recall SEMI_RIPE", 272, 339),
]


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    mau = 1 + Z * Z / n
    tam = (p + Z * Z / (2 * n)) / mau
    nua = Z * sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / mau
    return tam - nua, tam + nua


if __name__ == "__main__":
    dong = ["# Khoảng tin cậy Wilson 95%", "", "| Chỉ số | Đúng/Tổng | Giá trị | Khoảng 95% |", "|---|---:|---:|---|"]
    for ten, k, n in MUC:
        lo, hi = wilson(k, n)
        dong.append(f"| {ten} | {k}/{n} | {k / n:.2%} | {lo:.2%} – {hi:.2%} |")
    dong.append("\nCỡ mẫu nhỏ (34 trái Rotten) nên khoảng tin cậy rộng; ảnh cùng nhóm không độc lập hoàn toàn.")
    Path(__file__).resolve().parents[1].joinpath("reports/confidence_intervals.md").write_text("\n".join(dong) + "\n", encoding="utf-8")
    print("\n".join(dong))
