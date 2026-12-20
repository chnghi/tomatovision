import numpy as np
import pytest

from backend.vision.features import (
    FEATURE_COLUMNS,
    extract_features_from_image_and_mask,
    phan_doan_hybrid_or,
)


def _make_tomato_patch(bgr_fg: tuple[int, int, int], bgr_bg: tuple[int, int, int]):
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    img[:, :] = bgr_bg
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 20:60] = 255
    img[mask > 0] = bgr_fg
    return img, mask


def test_background_pixels_excluded_from_color_features():
    # Red tomato in BGR=(0, 0, 220), bright blue background in BGR=(255, 0, 0)
    img1, mask1 = _make_tomato_patch((0, 0, 220), (255, 0, 0))
    # Same red tomato, green background in BGR=(0, 255, 0)
    img2, mask2 = _make_tomato_patch((0, 0, 220), (0, 255, 0))

    f1 = extract_features_from_image_and_mask(img1, mask1)
    f2 = extract_features_from_image_and_mask(img2, mask2)

    assert set(f1.keys()) == set(FEATURE_COLUMNS)
    for col in FEATURE_COLUMNS:
        if col.startswith("grad_mag_"):
            continue
        assert np.isclose(f1[col], f2[col], atol=1e-6), f"Mismatch on {col}"
    assert f1["red_ratio"] > 0.99
    assert f1["green_ratio"] == 0.0


def test_circular_hue_wraparound_red():
    # Two red shades straddling Hue=0/179 in OpenCV HSV
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.full((40, 40), 255, dtype=np.uint8)
    hsv = np.zeros((40, 40, 3), dtype=np.uint8)
    hsv[:20, :, 0] = 2
    hsv[20:, :, 0] = 178
    hsv[:, :, 1] = 220
    hsv[:, :, 2] = 200
    import cv2

    from backend.vision.features import phan_doan_hybrid_or_grabcut

    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    feats = extract_features_from_image_and_mask(img, mask)
    # Circular mean should be near 0 deg (or 360 deg), NOT 180 deg (cyan)
    mean_deg = feats["hsv_h_circular_mean_deg"]
    assert mean_deg < 15.0 or mean_deg > 345.0
    assert feats["hsv_h_circular_std"] < 0.2


def test_validation_rejects_empty_mask_and_shape_mismatch():
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    empty_mask = np.zeros((40, 40), dtype=np.uint8)
    wrong_mask = np.full((30, 40), 255, dtype=np.uint8)

    with pytest.raises(ValueError, match="zero foreground"):
        extract_features_from_image_and_mask(img, empty_mask)

    with pytest.raises(ValueError, match="does not match"):
        extract_features_from_image_and_mask(img, wrong_mask)


def test_hybrid_or_runs_on_synthetic_crop():
    img, _ = _make_tomato_patch((0, 0, 220), (30, 30, 30))
    mask = phan_doan_hybrid_or(img)
    assert mask.shape == img.shape[:2]
    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask) > 0


def test_hybrid_or_grabcut_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from backend.vision.features import phan_doan_hybrid_or_grabcut

    img = np.full((120, 120, 3), (220, 220, 220), dtype=np.uint8)
    cv2.circle(img, (60, 60), 35, (20, 40, 200), -1)
    with ThreadPoolExecutor(max_workers=4) as ex:
        masks = list(ex.map(lambda _: phan_doan_hybrid_or_grabcut(img), range(4)))
    for m in masks[1:]:
        assert np.array_equal(masks[0], m)
