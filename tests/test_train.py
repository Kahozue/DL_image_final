"""前處理、loss 與 checkpoint 精確續跑驗收。"""
import random
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.train import (prepare_pair, cropped_l1, read_rows, seed_all, capture_rng, restore_rng,
                       save_checkpoint, restore_checkpoint, train_epoch, evaluate_low)


def test_pair_resize_padding_and_synchronized_flips():
    image = np.random.default_rng(0).integers(0, 256, (512, 683, 3), dtype=np.uint8)
    plain, _ = prepare_pair(image, image)
    flipped, target = prepare_pair(image, image, horizontal=True, vertical=True)
    assert flipped.shape == (3, 256, 352)
    assert flipped.dtype == torch.float32
    torch.testing.assert_close(flipped, target)
    torch.testing.assert_close(flipped[..., :342], plain[..., :342].flip((-2, -1)))
    torch.testing.assert_close(flipped[..., 342:], flipped[..., 331:341].flip(-1))


def test_padding_is_excluded_from_loss():
    output = torch.zeros(1, 3, 256, 352)
    target = output.clone()
    output[..., 342:] = 1
    assert cropped_l1(output, target).item() == 0
    output[..., :342] = 0.25
    assert cropped_l1(output, target).item() == 0.25


def test_test_split_rejected_before_reading(tmp_path):
    with pytest.raises(ValueError, match="manifest"):
        read_rows(tmp_path / "test.csv", tmp_path)


def test_rng_roundtrip():
    seed_all()
    generator = torch.Generator().manual_seed(0)
    state = capture_rng(generator)
    expected = (random.random(), np.random.rand(), torch.rand(3), torch.randperm(7, generator=generator))
    restore_rng(state, generator)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
    torch.testing.assert_close(torch.randperm(7, generator=generator), expected[3], rtol=0, atol=0)


class TinyShadow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 1)

    def forward(self, x):
        return 0.05 + 0.95 * torch.sigmoid(self.conv(x))


def test_checkpoint_resume_matches_uninterrupted_adam(tmp_path):
    seed_all()
    torch.set_num_threads(1)
    x = torch.rand(5, 3, 8, 8) * 0.3
    target = x * 1.4
    generator = torch.Generator().manual_seed(0)
    loader = DataLoader(TensorDataset(x, target), batch_size=2, shuffle=True, generator=generator)
    model = TinyShadow()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    device = torch.device("cpu")
    train_epoch(model, loader, optimizer, scaler, device)
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, optimizer, scaler, generator, epoch=1)
    expected_loss = train_epoch(model, loader, optimizer, scaler, device)
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    resumed = TinyShadow()
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=3e-4)
    restored = restore_checkpoint(path, resumed, resumed_optimizer, scaler, generator)
    actual_loss = train_epoch(resumed, loader, resumed_optimizer, scaler, device)
    assert restored["epoch"] == 1
    assert actual_loss == expected_loss
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_validation_averages_per_image_psnr():
    class Constant(torch.nn.Module):
        def forward(self, x):
            return torch.full_like(x, 0.5)
    x = torch.tensor([0.1, 0.2]).view(2, 1, 1, 1).expand(2, 3, 8, 8)
    target = torch.full_like(x, 0.3)
    result = evaluate_low(Constant(), [(x, target)], torch.device("cpu"))
    expected = (-10 * torch.log10(((x.double() * 2 - target.double()) ** 2).mean((1, 2, 3)))).mean()
    assert result["mean_psnr"] == pytest.approx(expected.item())
    assert result["n"] == 2

def _args(tmp_path, **changes):
    from argparse import Namespace
    from src.common import ROOT
    values = dict(config=ROOT / "configs/unet.yaml", smoke=False,
                  device="cpu", run_id="formal", resume=False, rdd_root=tmp_path,
                  smoke_summary=tmp_path / "smoke_summary.json")
    values.update(changes)
    return Namespace(**values)


def test_existing_run_requires_resume(tmp_path, monkeypatch):
    import src.train as module
    args = _args(tmp_path)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "runs/formal").mkdir(parents=True)
    with pytest.raises(ValueError, match="run 已存在"):
        module.run(args)


def test_resume_requires_checkpoint(tmp_path, monkeypatch):
    import src.train as module
    args = _args(tmp_path, resume=True)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="last.pt"):
        module.run(args)

@pytest.mark.parametrize("shape", [(512, 683, 3), (512, 512, 3)])
def test_dataset_accepts_native_sizes_and_normalizes_training(tmp_path, shape):
    from PIL import Image
    from src.train import PairedDataset
    rgb = np.full(shape, 128, np.uint8)
    for kind in ["img", "gt"]:
        (tmp_path / "train" / kind).mkdir(parents=True)
        Image.fromarray(rgb).save(tmp_path / "train" / kind / "fixture.png")
    dataset = PairedDataset([{"name": "fixture.png", "img": "train/img/fixture.png", "gt": "train/gt/fixture.png"}], tmp_path)
    x, target = dataset[0]
    assert x.shape == target.shape == (3, 256, 352)
    torch.testing.assert_close(x, target)
