"""以解析值驗證 PSNR，涵蓋 uint8、完全相同與彙總輸出。"""
import json
import math
import numpy as np
import pytest

from src.eval.metrics import psnr
from src.evaluate import summarize_rows, write_results


def test_identical_returns_positive_infinity():
    image = np.full((4, 5, 3), 127, dtype=np.uint8)
    assert psnr(image, image) == math.inf


@pytest.mark.parametrize("difference", [1, 10, 255])
def test_constant_difference_matches_theory(difference):
    dark = np.zeros((3, 4, 3), dtype=np.uint8)
    light = np.full_like(dark, difference)
    expected = 20 * math.log10(255 / difference)
    assert psnr(dark, light) == pytest.approx(expected, abs=1e-12)
    assert psnr(light, dark) == pytest.approx(expected, abs=1e-12)


def test_mse_is_global_over_all_rgb_values():
    truth = np.zeros((1, 1, 3), dtype=np.uint8)
    output = np.array([[[0, 0, 3]]], dtype=np.uint8)
    assert psnr(output, truth) == pytest.approx(10 * math.log10(255 ** 2 / 3))


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        psnr(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        psnr(np.array([np.nan]), np.array([0]))
    with pytest.raises(ValueError):
        psnr(np.array([0]), np.array([0]), data_range=0)


def test_infinite_values_preserved_in_strict_json(tmp_path):
    rows = [{"name": "a.JPG", "M0": math.inf, "M1": 10.0, "M2": 20.0, "M3": 21.0},
            {"name": "b.JPG", "M0": 40.0, "M1": 20.0, "M2": 22.0, "M3": 20.0}]
    result = write_results(rows, tmp_path, {"git_commit": "fixture"})
    assert result["methods"]["M0"]["mean"] == "Infinity"
    assert result["methods"]["M0"]["infinite_count"] == 1
    assert result["methods"]["M1"] == {"mean": 15.0, "median": 15.0, "n": 2, "infinite_count": 0}
    assert result["m3_gt_m2_count"] == 1
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == result
    assert (tmp_path / "per_image.csv").read_text().splitlines()[0] == "name,M0,M1,M2,M3"


def test_summary_rejects_nan():
    with pytest.raises(ValueError):
        summarize_rows([{"name": "a", **{key: math.nan for key in ("M0", "M1", "M2", "M3")}}])


@pytest.mark.parametrize("shape", [(512, 683, 3), (512, 512, 3)])
def test_development_evaluation_reads_images_and_writes_traceable_results(tmp_path, monkeypatch, shape):
    import subprocess
    from PIL import Image
    from src import evaluate
    manifests = tmp_path / "data/manifests"
    manifests.mkdir(parents=True)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "m1.yaml").write_text("k_c: 7\nk_m: 61\n", encoding="utf-8")
    (manifests / "val.csv").write_text("name,img,gt\nfixture.png,train/img/fixture.png,train/gt/fixture.png\n", encoding="utf-8")
    rdd_root = tmp_path / "data/rdd"
    for kind, value in (("img", 10), ("gt", 0)):
        folder = rdd_root / "train" / kind
        folder.mkdir(parents=True)
        Image.fromarray(np.full(shape, value, dtype=np.uint8)).save(folder / "fixture.png")
    outputs = tmp_path / "outputs"
    for method, value in (("M1", 5), ("M2", 3), ("M3", 2)):
        (outputs / method).mkdir(parents=True)
        Image.fromarray(np.full(shape, value, dtype=np.uint8)).save(outputs / method / "fixture.png.png")
    monkeypatch.setattr(evaluate, "git_commit", lambda: "b" * 40)
    args = evaluate.parser().parse_args(["--split", "val", "--outputs-root", str(outputs)])
    summary = evaluate.evaluate(args, repo_root=tmp_path)
    assert summary["n"] == 1
    assert summary["methods"]["M0"]["mean"] == pytest.approx(20 * math.log10(255 / 10))
    assert summary["methods"]["M3"]["mean"] == pytest.approx(20 * math.log10(255 / 2))
    assert summary["m3_gt_m2_count"] == 1
    assert summary["git_commit"] == "b" * 40
    assert summary["config_sha256"]["configs/m1.yaml"]
    assert summary["manifest_sha256"]
    assert (tmp_path / "eval_out/val/per_image.csv").is_file()

