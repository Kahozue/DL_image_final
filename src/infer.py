"""共用一次陰影圖，分別在小圖與原尺寸套用。"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from src.common import ROOT, load_rgb, save_rgb, load_yaml, rdd_root
from src.methods.m1_classical import process

def prepare(rgb):
    h, w = rgb.shape[:2]
    scale = 342 / max(h, w)
    size = (max(1, int(w * scale + 0.5)), max(1, int(h * scale + 0.5)))
    x = rgb.astype(np.float32) / np.float32(255)
    low = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
    lh, lw = low.shape[:2]
    padded = np.pad(low, ((0, (-lh) % 32), (0, (-lw) % 32), (0, 0)), mode="reflect")
    return x, low, padded

def apply_paths(x, low, shadow):
    if shadow.shape != low.shape or not np.isfinite(shadow).all() or (shadow < 0.05 - 1e-7).any():
        raise ValueError("陰影圖尺寸或數值無效")
    shadow = shadow.astype(np.float32)
    size = (x.shape[1], x.shape[0])
    low_corrected = np.clip(low / shadow, 0, 1).astype(np.float32)
    m2 = cv2.resize(low_corrected, size, interpolation=cv2.INTER_LINEAR)
    up = cv2.resize(shadow, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    m3 = np.clip(x / up, 0, 1).astype(np.float32)
    return {"M2": (m2 * np.float32(255)).astype(np.uint8), "M3": (m3 * np.float32(255)).astype(np.uint8), "S_up": up}

def predict_shadow(rgb, source="unet", model=None, m1_config=None, device="cpu", classical=None):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("輸入必須是 uint8 RGB")
    x, low, padded = prepare(rgb)
    if source == "m1":
        config = m1_config or load_yaml(ROOT / "configs/m1.yaml")
        if classical is None:
            classical = process(rgb, k_c=int(config["k_c"]), k_m=int(config["k_m"]))
        ref = np.asarray(classical.reference, dtype=np.float32)
        if (ref <= 0).any():
            raise ValueError("紙色參考值必須大於零")
        full = np.maximum(classical.background / ref, np.float32(0.05))
        shadow = cv2.resize(full, (low.shape[1], low.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    elif source == "unet":
        import torch
        if model is None:
            raise ValueError("U-Net 來源必須提供權重模型")
        model.eval()
        tensor = torch.from_numpy(padded.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            prediction = model(tensor).float()
        shadow = prediction[0].cpu().numpy().transpose(1, 2, 0)[:low.shape[0], :low.shape[1]].copy()
    else:
        raise ValueError("陰影圖來源必須為 m1 或 unet")
    return x, low, shadow

def apply_m3(x, shadow):
    if shadow.ndim != 3 or shadow.shape[2] != 3 or not np.isfinite(shadow).all() or (shadow < 0.05 - 1e-7).any():
        raise ValueError("陰影圖數值或通道無效")
    up = cv2.resize(shadow.astype(np.float32), (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (np.clip(x / up, 0, 1) * np.float32(255)).astype(np.uint8)

def run_methods(rgb, source="m1", model=None, m1_config=None, device="cpu"):
    config = m1_config or load_yaml(ROOT / "configs/m1.yaml")
    classical = process(rgb, k_c=int(config["k_c"]), k_m=int(config["k_m"]))
    x, low, shadow = predict_shadow(rgb, source, model, config, device, classical)
    return {"M0": rgb, "M1": classical.output, "S_low": shadow, **apply_paths(x, low, shadow)}

def main():
    parser = argparse.ArgumentParser(description="產生兩種套用路徑的原尺寸影像")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--split", choices=["train", "val", "dev200"])
    parser.add_argument("--source", choices=["m1", "unet"], default="m1")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["M2", "M3", "both"], default="both")
    args = parser.parse_args()
    model = None
    if args.source == "unet":
        if args.weights is None:
            parser.error("unet 來源需要 --weights")
        from src.models.unet_shadow import load_model
        model = load_model(args.weights, args.device)
    if args.split:
        with (ROOT / "data/manifests" / f"{args.split}.csv").open(encoding="utf-8", newline="") as stream:
            paths = [rdd_root() / row["img"] for row in csv.DictReader(stream)]
    else:
        paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if args.input.is_dir() else [args.input]
    for path in paths:
        result = run_methods(load_rgb(path), args.source, model=model, device=args.device)
        for method in (["M2", "M3"] if args.method == "both" else [args.method]):
            save_rgb(args.out / method / (path.name + ".png"), result[method])

if __name__ == "__main__":
    main()
