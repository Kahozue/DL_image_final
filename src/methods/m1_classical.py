"""以 closing 與 median filter 估計各 RGB 通道的背景。"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import median_filter


@dataclass(frozen=True)
class M1Result:
    output: np.ndarray
    background: np.ndarray
    reference: np.ndarray


def _validate(rgb: np.ndarray, k_c: int, k_m: int) -> None:
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("輸入必須為 H×W×3 RGB 影像")
    if rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 1:
        raise ValueError("輸入必須為非空 uint8 RGB 影像")
    for name, value in (("k_c", k_c), ("k_m", k_m)):
        if not isinstance(value, int) or value < 1 or value % 2 != 1:
            raise ValueError(f"{name} 必須為正奇數")


def _median_float32(values: np.ndarray, size: int) -> np.ndarray:
    """整數值無損排序加速；分數值保持 float32 精確中位數。"""
    if values.min() >= 0 and values.max() <= 255 and np.equal(values, np.floor(values)).all():
        return cv2.medianBlur(values.astype(np.uint8), size).astype(np.float32)
    return median_filter(values, size=size, mode="nearest")


def estimate_background(
    rgb: np.ndarray, k_c: int = 7, k_m: int = 61
) -> tuple[np.ndarray, np.ndarray]:
    """回傳原尺寸 float32 背景與各通道的第 90 百分位紙色。"""
    _validate(rgb, k_c, k_m)
    height, width = rgb.shape[:2]
    work = rgb.astype(np.float32)
    if max(height, width) > 683:
        scale = 683 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        work = cv2.resize(work, size, interpolation=cv2.INTER_AREA)
    kernel = np.ones((k_c, k_c), dtype=np.uint8)
    channels = []
    for channel in range(3):
        closed = cv2.morphologyEx(
            work[..., channel], cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE
        )
        # 整數的轉型不改變排序結果，分數背景仍以 float32 計算。
        channels.append(_median_float32(closed, size=k_m))
    background = np.stack(channels, axis=2).astype(np.float32, copy=False)
    if background.shape[:2] != (height, width):
        background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    ordered = np.sort(background.reshape(-1, 3), axis=0)
    lower, remainder = divmod(9 * (len(ordered) - 1), 10)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = np.float32(remainder) / np.float32(10)
    reference = ordered[lower] + fraction * (ordered[upper] - ordered[lower])
    return background, reference.astype(np.float32, copy=False)


def process(rgb: np.ndarray, k_c: int = 7, k_m: int = 61) -> M1Result:
    """同時提供校正結果、背景與紙色，供陰影圖路徑共用。"""
    background, reference = estimate_background(rgb, k_c=k_c, k_m=k_m)
    corrected = rgb.astype(np.float32) / (background + np.float32(1)) * reference
    output = np.clip(corrected, np.float32(0), np.float32(255)).astype(np.uint8)
    return M1Result(output=output, background=background, reference=reference)


def correct(rgb: np.ndarray, k_c: int = 7, k_m: int = 61) -> np.ndarray:
    """回傳與輸入同尺寸的 uint8 RGB 校正影像。"""
    return process(rgb, k_c=k_c, k_m=k_m).output
