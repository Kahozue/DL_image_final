"""以固定 ResNet-34 U-Net 估計 RGB 陰影圖。"""
from pathlib import Path
import segmentation_models_pytorch as smp
import torch
from torch import nn


class ShadowUNet(nn.Module):
    def __init__(self, encoder_weights="imagenet"):
        super().__init__()
        self.network = smp.Unet(encoder_name="resnet34", encoder_weights=encoder_weights,
                                in_channels=3, classes=3, activation=None)

    def forward(self, x):
        logits = self.network(x)
        return 0.05 + 0.95 * torch.sigmoid(logits.float())


def correct_tensor(x, shadow):
    return torch.clamp(x.float() / shadow.float(), 0.0, 1.0)


def load_model(weights_path, device="cpu"):
    model = ShadowUNet(encoder_weights=None)
    checkpoint = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model.to(device).eval()
