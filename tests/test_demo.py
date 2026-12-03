"""以合成影像與固定陰影圖驗證 CPU demo。"""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

from src import demo, infer
from src.common import sha256_file


@pytest.fixture
def demo_files(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/m1.yaml").write_text("k_c: 5\nk_m: 41\n", encoding="utf-8")
    path = tmp_path / "input.png"
    Image.fromarray(np.full((48, 64, 3), 60, dtype=np.uint8)).save(path)
    monkeypatch.setattr(demo, "git_commit", lambda: "a" * 40)
    return tmp_path, path


def test_default_unet_needs_weights_before_reading_image(demo_files, monkeypatch):
    root, path = demo_files
    monkeypatch.setattr(demo, "load_rgb", lambda path: pytest.fail("尚未提供權重前不可進行推論。"))
    args = demo.parser().parse_args(["--input", str(path), "--out", str(root / "out")])
    with pytest.raises(ValueError, match="weights"):
        demo.run_demo(args, repo_root=root)


def test_unet_predicts_once_without_classical_method_and_saves_trace(demo_files, monkeypatch):
    root, path = demo_files
    weights = root / "fixture.pt"
    weights.write_bytes(b"mock model")
    class FixedShadow(torch.nn.Module):
        calls = 0
        def forward(self, x):
            self.calls += 1
            assert x.device.type == "cpu"
            return torch.full_like(x, 0.5)
    model = FixedShadow()
    loaded = []
    def load(path):
        loaded.append(path)
        return model
    monkeypatch.setattr(demo, "load_unet", load)
    monkeypatch.setattr(infer, "process", lambda *args, **kwargs: pytest.fail("U-Net demo 不應計算 M1。"))
    monkeypatch.setattr(demo, "perf_counter", lambda: 21.0)
    out = root / "out"
    args = demo.parser().parse_args(["--input", str(path), "--out", str(out), "--weights", str(weights), "--side-by-side"])
    result = demo.run_demo(args, repo_root=root, started_at=10.0)
    assert model.calls == 1
    assert loaded == [weights]
    assert result["cpu_seconds"] == 11.0
    assert result["width"] == 64 and result["height"] == 48
    image = np.array(Image.open(out / result["output"]))
    assert image.shape == (48, 64, 3)
    assert np.all(image == 120)
    assert Image.open(out / result["side_by_side"]).size == (128, 48)
    assert result["input_sha256"] == sha256_file(path)
    assert result["weights_sha256"] == sha256_file(weights)
    assert result["output_sha256"] == sha256_file(out / result["output"])
    saved = json.loads((out / "records" / f"{result['run_id']}.json").read_text(encoding="utf-8"))
    assert saved == result
    with (out / "timing.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 1 and records[0]["run_id"] == result["run_id"]


def test_m1_demo_preserves_size_and_appends_timing(demo_files):
    root, path = demo_files
    args = demo.parser().parse_args(["--input", str(path), "--out", str(root / "out"), "--source", "m1"])
    first = demo.run_demo(args, repo_root=root)
    second = demo.run_demo(args, repo_root=root)
    assert first["source"] == "m1" and first["weights_sha256"] is None
    assert first["cpu_seconds"] >= 0
    assert first["config_sha256"]["configs/m1.yaml"]
    assert first["run_id"] != second["run_id"]
    assert Image.open(root / "out" / first["output"]).size == (64, 48)
    with (root / "out/timing.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_default_weights_path_selected_when_present(demo_files):
    root, path = demo_files
    weights = root / "runs/formal/best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"model")
    args = demo.parser().parse_args(["--input", str(path), "--out", str(root / "out")])
    assert demo.choose_source(args, root) == ("unet", weights.resolve(), sha256_file(weights))


def test_external_paths_do_not_enter_command(demo_files):
    root, path = demo_files
    args = demo.parser().parse_args(["--input", str(root.parent / "external.png"), "--out", str(root / "out"), "--source", "m1"])
    command = demo.command_for(args, root, "m1", None)
    assert "$DEMO_INPUT" in command
    assert str(root.parent) not in command


def test_m1_rejects_irrelevant_weights(demo_files):
    root, path = demo_files
    args = demo.parser().parse_args(["--input", str(path), "--out", str(root / "out"), "--source", "m1", "--weights", "fixture.pt"])
    with pytest.raises(ValueError, match="不使用"):
        demo.choose_source(args, root)
