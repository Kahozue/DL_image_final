import numpy as np
import pytest
from src.infer import prepare, apply_paths

@pytest.mark.parametrize("shape", [(512, 683, 3), (3024, 4032, 3)])
def test_paths_dimensions_range_and_precision(shape):
    rgb = np.full(shape, 80, np.uint8)
    x, low, padded = prepare(rgb)
    assert padded.shape[0] % 32 == padded.shape[1] % 32 == 0
    out = apply_paths(x, low, np.full_like(low, 0.5))
    for name in ["M2", "M3"]:
        assert out[name].shape == shape
        assert out[name].dtype == np.uint8
        assert np.max(np.abs(out[name].astype(int) - 160)) <= 1

def test_original_detail_preserved_only_by_m3():
    rgb = np.full((512,683,3), 200, np.uint8)
    rgb[:, 101] = 10
    x, low, _ = prepare(rgb)
    out = apply_paths(x, low, np.ones_like(low))
    np.testing.assert_array_equal(out["M3"], rgb)
    assert not np.array_equal(out["M2"], rgb)
