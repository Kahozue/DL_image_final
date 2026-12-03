"""以合成影像驗證 M1 的精度、尺寸與排序加速。"""

import cv2
import numpy as np
import pytest
from scipy.ndimage import median_filter

from src.methods.m1_classical import _median_float32, correct, estimate_background, process


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def test_smooth_shadow_on_thin_text():
    clean = np.full((256, 342, 3), (232, 238, 242), dtype=np.uint8)
    for y in range(25, 240, 24):
        cv2.putText(clean, "Thin strokes 012345", (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (24, 24, 24), 1, cv2.LINE_8)
    yy, xx = np.mgrid[:256, :342].astype(np.float32)
    shadow = 1 - np.float32(0.65) * np.exp(-((xx - 115)**2 / 4500 + (yy - 128)**2 / 6000))
    image = (clean.astype(np.float32) * shadow[..., None]).astype(np.uint8)
    result = process(image)
    assert _psnr(result.output, clean) - _psnr(image, clean) > 10
    assert result.output.shape == image.shape
    assert result.output.dtype == image.dtype
    assert result.background.dtype == np.float32
    assert result.reference.shape == (3,)
    assert result.reference.dtype == np.float32


@pytest.mark.parametrize("size", [41, 61, 81])
def test_integer_sort_is_exact(size):
    values = np.random.default_rng(0).integers(0, 256, (13, 19), dtype=np.uint8).astype(np.float32)
    expected = median_filter(values, size=size, mode="nearest")
    np.testing.assert_array_equal(_median_float32(values, size), expected)


def test_fractional_values_preserved():
    values = np.random.default_rng(1).uniform(0, 255, (13, 19)).astype(np.float32)
    expected = median_filter(values, size=7, mode="nearest")
    result = _median_float32(values, 7)
    np.testing.assert_array_equal(result, expected)
    assert np.any(result != np.floor(result))


def test_large_image_resizes_background_and_preserves_float(monkeypatch):
    import src.methods.m1_classical as module
    seen = []
    def fake_filter(values, size):
        seen.append(values.shape)
        return values
    monkeypatch.setattr(module, "_median_float32", fake_filter)
    image = np.full((800, 1200, 3), 200, dtype=np.uint8)
    image[0, 0] = 123
    background, reference = estimate_background(image)
    assert seen == [(455, 683)] * 3
    assert background.shape == image.shape
    assert background.dtype == np.float32
    assert reference.dtype == np.float32


def test_channelwise_formula_and_reference():
    image = np.full((11, 15, 3), (100, 150, 200), dtype=np.uint8)
    result = process(image, k_c=3, k_m=5)
    np.testing.assert_array_equal(result.background, image.astype(np.float32))
    np.testing.assert_array_equal(result.reference, [100, 150, 200])
    expected = (image.astype(np.float32) / (image.astype(np.float32) + 1)
                * np.asarray([100, 150, 200], dtype=np.float32)).astype(np.uint8)
    np.testing.assert_array_equal(result.output, expected)
    np.testing.assert_array_equal(correct(image, 3, 5), result.output)


def test_black_image_finite():
    result = process(np.zeros((8, 9, 3), dtype=np.uint8))
    assert np.isfinite(result.background).all()
    assert np.count_nonzero(result.output) == 0


@pytest.mark.parametrize("image,k_c,k_m", [
    (np.zeros((5, 5), dtype=np.uint8), 7, 61),
    (np.zeros((5, 5, 3), dtype=np.float32), 7, 61),
    (np.zeros((5, 5, 3), dtype=np.uint8), 2, 61),
])
def test_invalid_input_rejected(image, k_c, k_m):
    with pytest.raises(ValueError):
        correct(image, k_c, k_m)

def test_tuning_rejects_other_split_before_reading(tmp_path):
    from src.methods.tune_m1 import validation_rows
    with pytest.raises(ValueError, match="val.csv"):
        validation_rows(tmp_path / "test.csv", tmp_path)


def test_tuning_rejects_incomplete_validation(tmp_path):
    from src.methods.tune_m1 import validation_rows
    manifest = tmp_path / "val.csv"
    manifest.write_text("name,img,gt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="437"):
        validation_rows(manifest, tmp_path)


def test_tuning_rejects_test_paths(tmp_path):
    from src.methods.tune_m1 import validation_rows
    manifest = tmp_path / "val.csv"
    records = [f"{i:04d}.JPG,test/img/{i:04d}.JPG,test/gt/{i:04d}.JPG" for i in range(437)]
    manifest.write_text("name,img,gt\n" + "\n".join(records), encoding="utf-8")
    with pytest.raises(ValueError, match="train/img"):
        validation_rows(manifest, tmp_path)
