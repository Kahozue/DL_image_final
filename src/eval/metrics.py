"""以整張影像的 MSE 計算 PSNR。"""
from __future__ import annotations

import math
import numpy as np


def psnr(prediction: np.ndarray, target: np.ndarray, data_range: float = 255.0) -> float:
    """先轉 float64 避免 uint8 相減溢位；完全相同時回傳正無限大。"""
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape or prediction.size == 0:
        raise ValueError("影像尺寸必須相同且不得為空。")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range 必須是有限正數。")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("影像不得含非有限值。")
    mse = float(np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(data_range ** 2 / mse)
