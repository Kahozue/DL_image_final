"""模型尺寸、範圍與無下載權重載入驗收。"""
import torch
from src.models.unet_shadow import ShadowUNet, correct_tensor, load_model


def test_unet_shadow_range_and_shape():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = ShadowUNet(encoder_weights=None).eval()
        image = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            shadow = model(image)
            output = correct_tensor(image, shadow)
        assert shadow.shape == image.shape == output.shape
        assert shadow.dtype == torch.float32
        assert torch.all((shadow >= 0.05) & (shadow <= 1))
        assert torch.all((output >= 0) & (output <= 1))
    finally:
        torch.set_num_threads(threads)


def test_load_model_uses_saved_state_without_pretrained_download(tmp_path, monkeypatch):
    import src.models.unet_shadow as module
    calls = []
    class Tiny(torch.nn.Module):
        def __init__(self, encoder_weights):
            super().__init__()
            calls.append(encoder_weights)
            self.value = torch.nn.Parameter(torch.tensor(0.25))
    monkeypatch.setattr(module, "ShadowUNet", Tiny)
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": {"value": torch.tensor(0.75)}, "epoch": 1}, path)
    model = load_model(path)
    assert calls == [None]
    assert not model.training
    assert model.value.item() == 0.75
