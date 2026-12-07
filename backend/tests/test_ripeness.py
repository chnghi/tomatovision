import numpy as np
import pytest
from backend.vision.ripeness import DEFAULT_MODEL_PATH, RipenessPredictor


def test_saved_model_inference_on_synthetic_crops():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Chua co model")
    predictor = RipenessPredictor(DEFAULT_MODEL_PATH)

    # Bright red tomato-like crop (BGR)
    red_img = np.zeros((100, 100, 3), dtype=np.uint8)
    red_img[:, :] = (30, 30, 30)
    red_img[20:80, 20:80] = (10, 10, 220)
    res_red = predictor.predict_crop(red_img)
    assert res_red["label"] in ("UNRIPE", "SEMI_RIPE", "RIPE", "UNCERTAIN")
    assert set(res_red["probabilities"].keys()) == {"UNRIPE", "SEMI_RIPE", "RIPE"}
    assert np.isclose(sum(res_red["probabilities"].values()), 1.0, atol=1e-4)

    # Green tomato-like crop (BGR)
    green_img = np.zeros((100, 100, 3), dtype=np.uint8)
    green_img[:, :] = (20, 20, 20)
    green_img[20:80, 20:80] = (20, 190, 20)
    res_green = predictor.predict_crop(green_img)
    assert res_green["label"] == "UNRIPE"
