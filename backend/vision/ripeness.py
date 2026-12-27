from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import joblib
import numpy as np

from backend.vision.defects import khu_choi_inpaint
from backend.vision.features import (
    extract_features_from_image_and_mask,
    phan_doan_hybrid_or,
    phan_doan_hybrid_or_grabcut,
)
from backend.vision.preprocess import doc_anh, resize_anh
from backend.vision.segmentation import lam_sach_mask, phan_doan_hsv

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models/ripeness_best_model.joblib"
)
_CACHE_RIPENESS: dict[str, dict[str, Any]] = {}


def toi_uu_suy_luan_don_le(mo_hinh: Any) -> Any:
    if hasattr(mo_hinh, "n_jobs"):
        mo_hinh.set_params(n_jobs=1)
    if hasattr(mo_hinh, "named_steps"):
        for step in mo_hinh.named_steps.values():
            toi_uu_suy_luan_don_le(step)
    if hasattr(mo_hinh, "estimators_"):
        for est in mo_hinh.estimators_:
            toi_uu_suy_luan_don_le(est)
    return mo_hinh


class RipenessPredictor:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        confidence_threshold: float = 0.38,
    ) -> None:
        key = str(Path(model_path).resolve())
        if key not in _CACHE_RIPENESS:
            goi_nap = joblib.load(model_path)
            toi_uu_suy_luan_don_le(goi_nap["model"])
            _CACHE_RIPENESS[key] = goi_nap
        goi = _CACHE_RIPENESS[key]
        self.pipeline = goi["model"]
        self.model_name: str = goi["model_name"]
        self.feature_columns: list[str] = list(goi["feature_columns"])
        self.classes: list[str] = list(goi["classes"])
        self.class_scales: dict[str, float] = dict(goi.get("class_scales") or {})
        self.use_grabcut: bool = bool(goi.get("use_grabcut", True))
        self.confidence_threshold = confidence_threshold

    @staticmethod
    def preprocess_crop(img: np.ndarray, max_size: int = 320) -> np.ndarray:
        if img is None or img.size == 0:
            raise ValueError("Input image is empty")
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("Input image must be a 3-channel uint8 BGR array")
        return resize_anh(img, max_size=max_size)

    @staticmethod
    def _assess_image_quality(
        crop: np.ndarray,
        mask: np.ndarray,
        features: dict[str, float],
    ) -> str | None:
        fg_px = int(np.count_nonzero(mask))
        tong_px = int(crop.shape[0] * crop.shape[1])
        if fg_px < 25 or (tong_px > 0 and fg_px / tong_px < 0.02):
            return "No clear tomato foreground detected"

        tong_mau = (
            features.get("red_ratio", 0.0)
            + features.get("green_ratio", 0.0)
            + features.get("yellow_orange_ratio", 0.0)
        )
        if tong_mau < 0.05 and features.get("hsv_s_mean", 0.0) < 25.0:
            return "Insufficient tomato color saturation (possible non-tomato or grayscale image)"

        return None

    def predict_crop(self, img: np.ndarray, return_visuals: bool = False) -> dict[str, Any]:
        t0 = perf_counter()
        anh = self.preprocess_crop(img)
        mask = (
            phan_doan_hybrid_or_grabcut(anh)
            if self.use_grabcut
            else phan_doan_hybrid_or(anh)
        )

        if not np.any(mask):
            tg = (perf_counter() - t0) * 1000.0
            kq: dict[str, Any] = {
                "label": "UNCERTAIN",
                "raw_label": "UNCERTAIN",
                "confidence": 0.0,
                "is_uncertain": True,
                "uncertainty_reason": "Empty segmentation mask",
                "probabilities": {c: 0.0 for c in self.classes},
                "features": {},
                "mask_foreground_px": 0,
                "processing_time_ms": tg,
            }
            if return_visuals:
                kq["crop"] = anh
                kq["mask"] = mask
                kq["segmented"] = np.zeros_like(anh)
            return kq

        anh_sach = khu_choi_inpaint(anh, mask)
        dac_trung = extract_features_from_image_and_mask(anh_sach, mask)
        vector_dt = np.array(
            [[dac_trung[c] for c in self.feature_columns]],
            dtype=np.float64,
        )
        mang_xs = self.pipeline.predict_proba(vector_dt)[0]
        ds_lop = list(self.pipeline.classes_)
        scores = np.array(
            [
                mang_xs[i] * float(self.class_scales.get(str(ds_lop[i]), 1.0))
                for i in range(len(ds_lop))
            ],
            dtype=np.float64,
        )
        nhan_goc = str(ds_lop[int(np.argmax(scores))])
        xac_suat = {
            str(lop): float(mang_xs[ds_lop.index(lop)]) for lop in self.classes
        }
        do_tin_cay = float(xac_suat.get(nhan_goc, max(xac_suat.values())))

        ly_do = self._assess_image_quality(anh, mask, dac_trung)
        if ly_do is None and do_tin_cay < self.confidence_threshold:
            ly_do = f"Low classifier confidence ({do_tin_cay:.2f} < {self.confidence_threshold:.2f})"

        nhan_cuoi = "UNCERTAIN" if ly_do is not None else nhan_goc
        tg = (perf_counter() - t0) * 1000.0

        kq = {
            "label": nhan_cuoi,
            "raw_label": nhan_goc,
            "confidence": do_tin_cay,
            "is_uncertain": ly_do is not None,
            "uncertainty_reason": ly_do,
            "probabilities": xac_suat,
            "features": dac_trung,
            "mask_foreground_px": int(np.count_nonzero(mask)),
            "processing_time_ms": tg,
        }
        if return_visuals:
            kq["crop"] = anh
            kq["mask"] = mask
            kq["segmented"] = cv2.bitwise_and(anh, anh, mask=mask)
        return kq

    @staticmethod
    def find_candidate_bboxes(
        img: np.ndarray,
        min_area_ratio: float = 0.005,
    ) -> list[tuple[int, int, int, int]]:
        cao, rong = img.shape[:2]
        dt_min = max(100, int(cao * rong * min_area_ratio))
        mask_tho = lam_sach_mask(phan_doan_hsv(img), n=3)
        sl, _, stats, _ = cv2.connectedComponentsWithStats(mask_tho, connectivity=8)

        ds_hop: list[tuple[int, int, int, int]] = []
        for i in range(1, sl):
            if int(stats[i, cv2.CC_STAT_AREA]) < dt_min:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            ds_hop.append((x, y, x + w, y + h))

        if not ds_hop:
            ds_hop.append((0, 0, rong, cao))
        return ds_hop

    def predict_image(
        self,
        img: np.ndarray,
        bboxes: list[tuple[int, int, int, int]] | None = None,
        single_crop: bool = False,
        return_visuals: bool = False,
    ) -> list[dict[str, Any]]:
        if single_crop:
            cao, rong = img.shape[:2]
            kq = self.predict_crop(img, return_visuals=return_visuals)
            kq["bbox"] = (0, 0, rong, cao)
            return [kq]

        ds_hop = bboxes if bboxes is not None else self.find_candidate_bboxes(img)
        ket_qua: list[dict[str, Any]] = []
        cao, rong = img.shape[:2]
        for x1, y1, x2, y2 in ds_hop:
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(rong, x2), min(cao, y2)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            kq = self.predict_crop(img[cy1:cy2, cx1:cx2], return_visuals=return_visuals)
            kq["bbox"] = (cx1, cy1, cx2, cy2)
            ket_qua.append(kq)
        return ket_qua

    def predict_path(
        self,
        image_path: str | Path,
        bboxes: list[tuple[int, int, int, int]] | None = None,
        single_crop: bool = False,
        return_visuals: bool = False,
    ) -> list[dict[str, Any]]:
        anh = doc_anh(image_path)
        return self.predict_image(
            anh,
            bboxes=bboxes,
            single_crop=single_crop,
            return_visuals=return_visuals,
        )
