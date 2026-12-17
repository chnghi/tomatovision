"""Module TV-08: Trích xuất đặc trưng kết cấu (GLCM, LBP, độ nhám) và phân loại SVM chất lượng.

Mục tiêu:
- Phân loại chất lượng bề mặt trái cà chua thành hai lớp FRESH / ROTTEN
  (hoặc UNCERTAIN khi mask rỗng / độ tin cậy thấp).
- Mọi đặc trưng đều được tính CHỈ trên vùng pixel thuộc mask quả (tránh rò rỉ
  thông tin nền vào ma trận đồng xuất hiện GLCM, LBP và thống kê màu).

Các nhóm đặc trưng tường minh:
1. Màu sắc bề mặt (COLOR_QUALITY_COLUMNS): thống kê HSV và CIELAB trong mask quả
   (đã loại điểm chói sáng).
2. Kết cấu bề mặt (TEXTURE_QUALITY_COLUMNS):
   - GLCM (Haralick): Contrast, Dissimilarity, Homogeneity, Energy, Correlation,
     Entropy tính theo 4 hướng (0°, 45°, 90°, 135°) ở khoảng cách d=1 và d=2.
   - LBP (Local Binary Pattern 8 lân cận): tỷ lệ mẫu đồng nhất (uniform pattern),
     entropy và histogram 8 ngăn.
   - Độ nhám cục bộ (Laplacian và Sobel trên lõi mask quả).
3. Tóm tắt vùng nghi ngờ khuyết tật (DEFECT_QUALITY_COLUMNS) từ module TV-07.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import joblib
import numpy as np

from backend.vision.defects import phat_hien_vung_choi, vung_nghi_loi
from backend.vision.features import phan_doan_hybrid_or_grabcut
from backend.vision.preprocess import resize_anh
from backend.vision.segmentation import phan_doan_ca_chua

DEFAULT_QUALITY_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models/quality.joblib"
)

CANH_BAO_CHAT_LUONG = (
    "Kết quả Fresh/Rotten phản ánh trạng thái bề mặt quan sát được từ ảnh 2D "
    "theo nhãn huấn luyện Quality Grading, không đánh giá chất lượng bên trong "
    "hay mặt bị khuất."
)

COLOR_QUALITY_COLUMNS: list[str] = [
    "lab_l_mean",
    "lab_l_std",
    "lab_l_p10",
    "lab_l_p50",
    "lab_l_p90",
    "lab_a_mean",
    "lab_a_std",
    "lab_b_mean",
    "lab_b_std",
    "lab_b_p10",
    "hsv_s_mean",
    "hsv_s_std",
    "hsv_v_mean",
    "hsv_v_std",
    "hsv_v_p10",
    "dark_pixel_ratio",
    "low_sat_ratio",
    "brown_ratio",
]

TEXTURE_QUALITY_COLUMNS: list[str] = [
    "glcm_d1_contrast",
    "glcm_d1_dissimilarity",
    "glcm_d1_homogeneity",
    "glcm_d1_energy",
    "glcm_d1_correlation",
    "glcm_d1_entropy",
    "glcm_d2_contrast",
    "glcm_d2_homogeneity",
    "glcm_d2_energy",
    "glcm_d2_correlation",
    "lbp_mean",
    "lbp_std",
    "lbp_entropy",
    "lbp_uniform_ratio",
    *[f"lbp_hist_{i}" for i in range(8)],
    "laplacian_abs_mean",
    "laplacian_std",
    "sobel_mag_mean",
    "sobel_mag_std",
]

DEFECT_QUALITY_COLUMNS: list[str] = [
    "defect_area_ratio",
    "defect_region_count",
    "defect_delta_e_mean",
    "glare_area_ratio",
]

QUALITY_FEATURE_COLUMNS: list[str] = (
    COLOR_QUALITY_COLUMNS + TEXTURE_QUALITY_COLUMNS + DEFECT_QUALITY_COLUMNS
)

# Bảng tra trước: 1 nếu mã LBP 8-bit là "uniform" (<= 2 lần đổi bit vòng tròn)
def _tao_bang_lbp_uniform() -> np.ndarray:
    bang = np.zeros(256, dtype=np.bool_)
    for ma in range(256):
        bit_chuyen = 0
        for i in range(8):
            b1 = (ma >> i) & 1
            b2 = (ma >> ((i + 1) % 8)) & 1
            if b1 != b2:
                bit_chuyen += 1
        bang[ma] = bit_chuyen <= 2
    return bang


_LBP_UNIFORM_LUT = _tao_bang_lbp_uniform()


def _kiem_tra_anh_va_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Kiểm tra đầu vào ảnh BGR uint8 và mask 2D có ít nhất 1 pixel foreground."""
    if img is None or img.size == 0:
        raise ValueError("Ảnh đầu vào rỗng")
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải là mảng 3 kênh BGR kiểu uint8")
    if mask is None or mask.size == 0:
        raise ValueError("Mask đầu vào rỗng")
    if mask.ndim != 2:
        raise ValueError("Mask phải là mảng 2D")
    if mask.shape != img.shape[:2]:
        raise ValueError(
            f"Kích thước ảnh {img.shape[:2]} không khớp mask {mask.shape}"
        )
    mask_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    if not np.any(mask_u8):
        raise ValueError("Mask không chứa điểm ảnh quả nào")
    return mask_u8


def tinh_ma_tran_glcm(
    anh_xam: np.ndarray,
    mask: np.ndarray,
    so_muc: int = 32,
    khoang_cach: int = 1,
    buoc_huong: tuple[tuple[int, int], ...] = ((0, 1), (-1, 1), (-1, 0), (-1, -1)),
) -> list[np.ndarray]:
    """Tính danh sách ma trận đồng xuất hiện mức xám (GLCM) chuẩn hóa theo từng hướng.

    Điểm quan trọng:
    - Chỉ đếm các cặp điểm ảnh (p, q) mà CẢ HAI đều nằm trong `mask > 0`.
      Nhờ vậy, màu nền bên ngoài mask không bao giờ làm nhiễu đặc trưng kết cấu.
    - Mỗi ma trận được đối xứng hóa P_sym = P + P^T và chuẩn hóa về tổng = 1.
    """
    if anh_xam.ndim != 2 or anh_xam.dtype != np.uint8:
        raise ValueError("Ảnh xám phải là mảng 2D uint8")
    if so_muc < 2 or so_muc > 256:
        raise ValueError("so_muc phải nằm trong [2, 256]")
    if khoang_cach < 1:
        raise ValueError("khoang_cach phải >= 1")

    # Lượng tử hóa mức xám [0..255] -> [0..so_muc-1]
    muc = (anh_xam.astype(np.int32) * so_muc) // 256
    fg = mask > 0
    cao, rong = anh_xam.shape
    ds_glcm: list[np.ndarray] = []

    for dy_goc, dx_goc in buoc_huong:
        dy = dy_goc * khoang_cach
        dx = dx_goc * khoang_cach

        # Xác định vùng lát cắt hợp lệ cho cặp (y, x) và (y + dy, x + dx)
        y1_bat_dau = max(0, -dy)
        y1_ket_thuc = min(cao, cao - dy)
        x1_bat_dau = max(0, -dx)
        x1_ket_thuc = min(rong, rong - dx)

        if y1_bat_dau >= y1_ket_thuc or x1_bat_dau >= x1_ket_thuc:
            continue

        y2_bat_dau = y1_bat_dau + dy
        y2_ket_thuc = y1_ket_thuc + dy
        x2_bat_dau = x1_bat_dau + dx
        x2_ket_thuc = x1_ket_thuc + dx

        hop_le = (
            fg[y1_bat_dau:y1_ket_thuc, x1_bat_dau:x1_ket_thuc]
            & fg[y2_bat_dau:y2_ket_thuc, x2_bat_dau:x2_ket_thuc]
        )
        if not np.any(hop_le):
            continue

        gia_tri_1 = muc[y1_bat_dau:y1_ket_thuc, x1_bat_dau:x1_ket_thuc][hop_le]
        gia_tri_2 = muc[y2_bat_dau:y2_ket_thuc, x2_bat_dau:x2_ket_thuc][hop_le]

        # Đếm cặp (i, j) bằng chỉ số 1D = i * so_muc + j
        dem = np.bincount(
            gia_tri_1 * so_muc + gia_tri_2, minlength=so_muc * so_muc
        ).reshape((so_muc, so_muc)).astype(np.float64)

        # Đối xứng hóa để không phụ thuộc chiều thuận/ngược trên cùng phương
        dem = dem + dem.T
        tong = float(dem.sum())
        if tong > 0.0:
            ds_glcm.append(dem / tong)

    return ds_glcm


def tinh_chi_so_glcm(P: np.ndarray) -> dict[str, float]:
    """Tính 6 chỉ số kết cấu Haralick trực tiếp từ ma trận GLCM chuẩn hóa P(i, j).

    Công thức:
    - Contrast      = sum_{i,j} (i - j)^2 * P(i, j)
    - Dissimilarity = sum_{i,j} |i - j| * P(i, j)
    - Homogeneity   = sum_{i,j} P(i, j) / (1 + (i - j)^2)
    - Energy        = sqrt(sum_{i,j} P(i, j)^2)
    - Correlation   = sum_{i,j} ((i - mu_i)(j - mu_j) * P(i, j)) / (sigma_i * sigma_j)
    - Entropy       = -sum_{i,j} P(i, j) * log2(P(i, j))
    """
    n = P.shape[0]
    i_idx, j_idx = np.indices((n, n), dtype=np.float64)
    hieu = i_idx - j_idx
    hieu_binh = hieu * hieu

    contrast = float(np.sum(hieu_binh * P))
    dissimilarity = float(np.sum(np.abs(hieu) * P))
    homogeneity = float(np.sum(P / (1.0 + hieu_binh)))
    energy = float(np.sqrt(np.sum(P * P)))

    p_i = np.sum(P, axis=1)
    p_j = np.sum(P, axis=0)
    hang = np.arange(n, dtype=np.float64)
    mu_i = float(np.sum(hang * p_i))
    mu_j = float(np.sum(hang * p_j))
    var_i = float(np.sum(((hang - mu_i) ** 2) * p_i))
    var_j = float(np.sum(((hang - mu_j) ** 2) * p_j))
    mau_so = float(np.sqrt(var_i * var_j))
    if mau_so > 1e-12:
        correlation = float(np.sum((i_idx - mu_i) * (j_idx - mu_j) * P) / mau_so)
        correlation = float(np.clip(correlation, -1.0, 1.0))
    else:
        # Bề mặt đồng nhất hoàn toàn: phương sai = 0, quy ước tương quan = 1.0
        correlation = 1.0

    p_duong = P[P > 0.0]
    entropy = float(-np.sum(p_duong * np.log2(p_duong)))

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "energy": energy,
        "correlation": correlation,
        "entropy": entropy,
    }


def tinh_dac_trung_glcm(
    anh_xam: np.ndarray, mask: np.ndarray, so_muc: int = 32
) -> dict[str, float]:
    """Tính trung bình 4 hướng các chỉ số GLCM tại khoảng cách d=1 và d=2."""
    ket_qua: dict[str, float] = {}

    for d, khoa in (
        (1, ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "entropy")),
        (2, ("contrast", "homogeneity", "energy", "correlation")),
    ):
        ds_p = tinh_ma_tran_glcm(anh_xam, mask, so_muc=so_muc, khoang_cach=d)
        if not ds_p:
            for k in khoa:
                ket_qua[f"glcm_d{d}_{k}"] = 0.0
            continue

        chi_so_tung_huong = [tinh_chi_so_glcm(p) for p in ds_p]
        for k in khoa:
            ket_qua[f"glcm_d{d}_{k}"] = float(
                np.mean([cs[k] for cs in chi_so_tung_huong])
            )

    return ket_qua


def tinh_dac_trung_lbp(anh_xam: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Tính đặc trưng Local Binary Pattern (LBP) 8 lân cận bên trong mask quả.

    Với mỗi điểm ảnh tâm p_c, so sánh với 8 điểm ảnh lân cận p_0..p_7 theo chiều
    kim đồng hồ: bit_k = 1 nếu p_k >= p_c ngược lại 0 -> mã LBP thuộc [0, 255].
    Chỉ giữ những điểm ảnh mà toàn bộ cửa sổ 3x3 đều nằm trong mask.
    """
    cao, rong = anh_xam.shape
    if cao < 3 or rong < 3:
        out = {
            "lbp_mean": 0.0,
            "lbp_std": 0.0,
            "lbp_entropy": 0.0,
            "lbp_uniform_ratio": 0.0,
        }
        for i in range(8):
            out[f"lbp_hist_{i}"] = 0.0
        return out

    tam = anh_xam[1:-1, 1:-1]
    lan_can = (
        anh_xam[0:-2, 0:-2],  # trên-trái
        anh_xam[0:-2, 1:-1],  # trên
        anh_xam[0:-2, 2:],    # trên-phải
        anh_xam[1:-1, 2:],    # phải
        anh_xam[2:, 2:],      # dưới-phải
        anh_xam[2:, 1:-1],    # dưới
        anh_xam[2:, 0:-2],    # dưới-trái
        anh_xam[1:-1, 0:-2],  # trái
    )

    ma_lbp = np.zeros_like(tam, dtype=np.uint8)
    for vi_tri_bit, anh_lc in enumerate(lan_can):
        ma_lbp |= ((anh_lc >= tam).astype(np.uint8) << vi_tri_bit)

    # Co mask 1 pixel (3x3) để đảm bảo cả 8 lân cận đều nằm trong quả
    fg_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    vung_noi_tai = cv2.erode(fg_u8, np.ones((3, 3), dtype=np.uint8), iterations=1)
    hop_le = vung_noi_tai[1:-1, 1:-1] > 0
    if not np.any(hop_le):
        hop_le = fg_u8[1:-1, 1:-1] > 0

    gia_tri = ma_lbp[hop_le]
    if gia_tri.size == 0:
        out = {
            "lbp_mean": 0.0,
            "lbp_std": 0.0,
            "lbp_entropy": 0.0,
            "lbp_uniform_ratio": 0.0,
        }
        for i in range(8):
            out[f"lbp_hist_{i}"] = 0.0
        return out

    hist_8, _ = np.histogram(gia_tri, bins=8, range=(0, 256))
    hist_chuan = hist_8.astype(np.float64) / float(gia_tri.size)
    p_duong = hist_chuan[hist_chuan > 0.0]
    lbp_entropy = float(-np.sum(p_duong * np.log2(p_duong)))

    out = {
        "lbp_mean": float(np.mean(gia_tri)),
        "lbp_std": float(np.std(gia_tri)),
        "lbp_entropy": lbp_entropy,
        "lbp_uniform_ratio": float(np.mean(_LBP_UNIFORM_LUT[gia_tri])),
    }
    for i, val in enumerate(hist_chuan):
        out[f"lbp_hist_{i}"] = float(val)
    return out


def tinh_dac_trung_do_nham(anh_xam: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Đo độ nhám/nhăn bề mặt bằng Laplacian và biên độ gradient Sobel bên trong quả.

    Co mask 2 pixel trước khi lấy mẫu để tránh biên tương phản mạnh giữa quả và nền.
    """
    fg_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    vung_loi = cv2.erode(fg_u8, kernel, iterations=1) > 0
    if np.count_nonzero(vung_loi) < 16:
        vung_loi = fg_u8 > 0

    lap = cv2.Laplacian(anh_xam, cv2.CV_32F, ksize=3)[vung_loi]
    gx = cv2.Sobel(anh_xam, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(anh_xam, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.magnitude(gx, gy)[vung_loi]

    return {
        "laplacian_abs_mean": float(np.mean(np.abs(lap))),
        "laplacian_std": float(np.std(lap)),
        "sobel_mag_mean": float(np.mean(sobel)),
        "sobel_mag_std": float(np.std(sobel)),
    }


def trich_dac_trung_mau_be_mat(
    img: np.ndarray, mask: np.ndarray, mask_choi: np.ndarray | None = None
) -> dict[str, float]:
    """Trích thống kê màu HSV/CIELAB bên trong mask quả (loại vùng chói sáng)."""
    mask_u8 = _kiem_tra_anh_va_mask(img, mask)
    choi = (
        phat_hien_vung_choi(img, mask=mask_u8)
        if mask_choi is None
        else cv2.bitwise_and(np.where(mask_choi > 0, 255, 0).astype(np.uint8), mask_u8)
    )
    hop_le = (mask_u8 > 0) & (choi == 0)
    if not np.any(hop_le):
        hop_le = mask_u8 > 0

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lab_fg = lab[hop_le].astype(np.float32)
    hsv_fg = hsv[hop_le].astype(np.float32)

    l_fg, a_fg, b_fg = lab_fg[:, 0], lab_fg[:, 1], lab_fg[:, 2]
    h_fg, s_fg, v_fg = hsv_fg[:, 0], hsv_fg[:, 1], hsv_fg[:, 2]

    l_p10, l_p50, l_p90 = np.percentile(l_fg, [10, 50, 90])
    b_p10 = float(np.percentile(b_fg, 10))
    v_p10 = float(np.percentile(v_fg, 10))

    n = float(l_fg.size)
    return {
        "lab_l_mean": float(np.mean(l_fg)),
        "lab_l_std": float(np.std(l_fg)),
        "lab_l_p10": float(l_p10),
        "lab_l_p50": float(l_p50),
        "lab_l_p90": float(l_p90),
        "lab_a_mean": float(np.mean(a_fg)),
        "lab_a_std": float(np.std(a_fg)),
        "lab_b_mean": float(np.mean(b_fg)),
        "lab_b_std": float(np.std(b_fg)),
        "lab_b_p10": b_p10,
        "hsv_s_mean": float(np.mean(s_fg)),
        "hsv_s_std": float(np.std(s_fg)),
        "hsv_v_mean": float(np.mean(v_fg)),
        "hsv_v_std": float(np.std(v_fg)),
        "hsv_v_p10": v_p10,
        "dark_pixel_ratio": float(np.sum(l_fg < 75.0) / n),
        "low_sat_ratio": float(np.sum(s_fg < 80.0) / n),
        "brown_ratio": float(
            np.sum((h_fg >= 8.0) & (h_fg <= 32.0) & (v_fg < 140.0)) / n
        ),
    }


def dac_trung_be_mat(
    img: np.ndarray,
    mask: np.ndarray,
    mask_choi: np.ndarray | None = None,
    ket_qua_loi: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Trích toàn bộ vector đặc trưng bề mặt (Màu + Kết cấu GLCM/LBP/Độ nhám + Vùng lỗi).

    Trả về dict theo đúng thứ tự QUALITY_FEATURE_COLUMNS và đảm bảo không có NaN/Inf.
    """
    mask_u8 = _kiem_tra_anh_va_mask(img, mask)
    kq_loi = (
        ket_qua_loi
        if ket_qua_loi is not None
        else vung_nghi_loi(img, mask_u8, mask_choi=mask_choi)
    )
    choi = kq_loi["mask_choi"]

    xam = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dt: dict[str, float] = {}
    dt.update(trich_dac_trung_mau_be_mat(img, mask_u8, mask_choi=choi))
    dt.update(tinh_dac_trung_glcm(xam, mask_u8))
    dt.update(tinh_dac_trung_lbp(xam, mask_u8))
    dt.update(tinh_dac_trung_do_nham(xam, mask_u8))

    dt_qua = max(1, int(np.count_nonzero(mask_u8)))
    dt.update(
        {
            "defect_area_ratio": float((kq_loi["ty_le_loi"] or 0.0) / 100.0),
            "defect_region_count": float(kq_loi["so_vung_nghi_ngo"]),
            "defect_delta_e_mean": float(kq_loi["delta_e_trung_binh"]),
            "glare_area_ratio": float(np.count_nonzero(choi) / dt_qua),
        }
    )

    ket_qua_chuan: dict[str, float] = {}
    for ten in QUALITY_FEATURE_COLUMNS:
        gia_tri = float(dt[ten])
        if not np.isfinite(gia_tri):
            raise ValueError(f"Đặc trưng không hữu hạn tại {ten}: {gia_tri}")
        ket_qua_chuan[ten] = gia_tri
    return ket_qua_chuan


def tach_mask_chat_luong(img: np.ndarray, phuong_phap: str = "lab") -> np.ndarray:
    """Tách mask trái cà chua theo phương pháp cấu hình nhất quán giữa train và suy luận."""
    if phuong_phap == "lab":
        return phan_doan_ca_chua(img, pp="lab", n=5)
    if phuong_phap == "hsv":
        return phan_doan_ca_chua(img, pp="hsv", n=5)
    if phuong_phap == "hybrid_grabcut":
        return phan_doan_hybrid_or_grabcut(img)
    raise ValueError(f"Phương pháp phân đoạn không hợp lệ: {phuong_phap}")


class QualityPredictor:
    """Bộ dự đoán chất lượng bề mặt Fresh / Rotten từ mô hình SVM đã lưu bằng Joblib."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_QUALITY_MODEL_PATH,
        confidence_threshold: float = 0.55,
    ) -> None:
        goi: dict[str, Any] = joblib.load(model_path)
        self.pipeline = goi["model"]
        self.model_name: str = str(goi["model_name"])
        self.feature_columns: list[str] = list(goi["feature_columns"])
        self.classes: list[str] = [str(c) for c in goi["classes"]]
        self.feature_group: str = str(goi.get("feature_group", "all"))
        self.segmentation_method: str = str(goi.get("segmentation_method", "lab"))
        self.max_size: int = int(goi.get("max_size", 320))
        self.confidence_threshold = confidence_threshold

    def predict_with_mask(
        self,
        img: np.ndarray,
        mask: np.ndarray,
        mask_choi: np.ndarray | None = None,
        return_visuals: bool = False,
    ) -> dict[str, Any]:
        """Dự đoán chất lượng bề mặt khi đã có sẵn mask quả."""
        t0 = perf_counter()

        if img is None or img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Ảnh đầu vào phải là mảng 3 kênh BGR kiểu uint8")
        if mask is None or mask.ndim != 2 or mask.shape != img.shape[:2]:
            raise ValueError("Mask không khớp kích thước ảnh")

        kq_loi = vung_nghi_loi(img, mask, mask_choi=mask_choi)
        if not kq_loi["hop_le"]:
            tg = (perf_counter() - t0) * 1000.0
            kq: dict[str, Any] = {
                "label": "UNCERTAIN",
                "raw_label": "UNCERTAIN",
                "confidence": 0.0,
                "is_uncertain": True,
                "uncertainty_reason": "Mask quả rỗng, không thể đánh giá chất lượng bề mặt",
                "probabilities": {c: 0.0 for c in self.classes},
                "defect_ratio_pct": None,
                "defect_region_count": 0,
                "features": {},
                "processing_time_ms": tg,
                "warning": CANH_BAO_CHAT_LUONG,
            }
            if return_visuals:
                kq["defect_mask"] = kq_loi["mask_loi"]
                kq["defect_overlay"] = kq_loi["overlay"]
                kq["glare_mask"] = kq_loi["mask_choi"]
            return kq

        dac_trung = dac_trung_be_mat(img, mask, mask_choi=mask_choi, ket_qua_loi=kq_loi)
        vector = np.array(
            [[dac_trung[c] for c in self.feature_columns]], dtype=np.float64
        )
        nhan_goc = str(self.pipeline.predict(vector)[0]).upper()
        ds_lop_model = [str(c).upper() for c in self.pipeline.classes_]

        if hasattr(self.pipeline, "predict_proba"):
            mang_xs = self.pipeline.predict_proba(vector)[0]
            xac_suat = {
                lop.upper(): float(mang_xs[ds_lop_model.index(lop.upper())])
                for lop in self.classes
            }
        else:
            xac_suat = {
                lop.upper(): (1.0 if lop.upper() == nhan_goc else 0.0)
                for lop in self.classes
            }

        do_tin_cay = float(max(xac_suat.values()))
        ly_do = (
            f"Độ tin cậy mô hình thấp ({do_tin_cay:.2f} < {self.confidence_threshold:.2f})"
            if do_tin_cay < self.confidence_threshold
            else None
        )
        nhan_cuoi = "UNCERTAIN" if ly_do is not None else nhan_goc
        tg = (perf_counter() - t0) * 1000.0

        kq = {
            "label": nhan_cuoi,
            "raw_label": nhan_goc,
            "confidence": do_tin_cay,
            "is_uncertain": ly_do is not None,
            "uncertainty_reason": ly_do,
            "probabilities": xac_suat,
            "defect_ratio_pct": kq_loi["ty_le_loi"],
            "defect_region_count": kq_loi["so_vung_nghi_ngo"],
            "features": dac_trung,
            "processing_time_ms": tg,
            "warning": CANH_BAO_CHAT_LUONG,
        }
        if return_visuals:
            kq["defect_mask"] = kq_loi["mask_loi"]
            kq["defect_overlay"] = kq_loi["overlay"]
            kq["glare_mask"] = kq_loi["mask_choi"]
        return kq

    def predict_image(
        self, img: np.ndarray, return_visuals: bool = False
    ) -> dict[str, Any]:
        """Resize, tự tách mask quả rồi dự đoán chất lượng bề mặt."""
        anh = resize_anh(img, max_size=self.max_size)
        mask = tach_mask_chat_luong(anh, phuong_phap=self.segmentation_method)
        return self.predict_with_mask(anh, mask, return_visuals=return_visuals)


def du_doan_chat_luong(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    model_path: str | Path = DEFAULT_QUALITY_MODEL_PATH,
    return_visuals: bool = False,
) -> dict[str, Any]:
    """Hàm gọi nhanh đúng hợp đồng plan.md để dự đoán chất lượng bề mặt."""
    predictor = QualityPredictor(model_path=model_path)
    if mask is None:
        return predictor.predict_image(img, return_visuals=return_visuals)
    return predictor.predict_with_mask(img, mask, return_visuals=return_visuals)
