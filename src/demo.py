"""將單張照片以 M3 去除陰影，記錄 CPU 端到端執行時間。"""
from time import perf_counter
_PROCESS_STARTED = perf_counter()

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np
from src.common import ROOT, git_commit, load_rgb, load_yaml, save_rgb, sha256_file


def load_unet(path):
    from src.models.unet_shadow import load_model
    return load_model(path, device="cpu")


def choose_source(args, root):
    source = args.source or "unet"
    if source not in {"m1", "unet"}:
        raise ValueError("陰影圖來源必須為 m1 或 unet。")
    weights = args.weights
    if source == "m1" and weights is not None:
        raise ValueError("M1 陰影圖來源不使用模型權重。")
    if source == "unet" and weights is None:
        default_weights = root / "runs/formal/best.pt"
        if not default_weights.is_file():
            raise ValueError("找不到模型權重，請透過 --weights 指定路徑，或使用 --source m1。")
        weights = default_weights
    if weights is not None:
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise ValueError("找不到指定的模型權重。")
        actual = sha256_file(weights)
    else:
        actual = None
    return source, weights, actual


def safe_argument(path, root, placeholder):
    path = Path(path).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return placeholder


def command_for(args, root, source, weights):
    # repo 外的原始路徑可能含個資，用環境變數佔位保留執行方式。
    command = ["python", "-m", "src.demo", "--input", safe_argument(args.input, root, "$DEMO_INPUT"),
               "--out", safe_argument(args.out, root, "$DEMO_OUT"), "--source", source]
    if weights is not None:
        command += ["--weights", safe_argument(weights, root, "$DEMO_WEIGHTS")]
    if args.side_by_side:
        command.append("--side-by-side")
    return subprocess.list2cmdline(command)


def run_demo(args, *, repo_root=None, started_at=None):
    started_at = perf_counter() if started_at is None else started_at
    root = Path(repo_root or ROOT).resolve()
    input_path, out = Path(args.input).resolve(), Path(args.out).resolve()
    if not input_path.is_file():
        raise ValueError("--input 必須是一張存在的照片。")
    source, weights, weights_hash = choose_source(args, root)
    model = load_unet(weights) if source == "unet" else None
    image = load_rgb(input_path)
    input_hash = sha256_file(input_path)
    known_names = {f"case{index}_shadow.jpg" for index in (1, 2, 3)}
    name = input_path.name if input_path.name in known_names else f"image_{input_hash[:12]}"
    config_path = root / "configs/m1.yaml"
    config = load_yaml(config_path) if source == "m1" else None
    from src.infer import apply_m3, predict_shadow
    x, _, shadow = predict_shadow(image, source=source, model=model, m1_config=config, device="cpu")
    result = apply_m3(x, shadow)
    if result.dtype != np.uint8 or result.shape != image.shape:
        raise ValueError("M3 輸出必須是與原圖同尺寸的 uint8 RGB。")
    out.mkdir(parents=True, exist_ok=True)
    output_path = out / f"{Path(name).stem}_M3.png"
    side_path = out / f"{Path(name).stem}_side_by_side.png"
    if output_path == input_path or (args.side_by_side and side_path == input_path):
        raise ValueError("輸出路徑不得覆寫輸入照片。")
    save_rgb(output_path, result)
    if args.side_by_side:
        save_rgb(side_path, np.concatenate([image, result], axis=1))
    # 計時在所有影像輸出寫入後結束，紀錄檔本身的寫入不納入。
    cpu_seconds = perf_counter() - started_at
    run_id = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    metadata = {
        "run_id": run_id, "name": name, "width": int(image.shape[1]), "height": int(image.shape[0]),
        "cpu_seconds": cpu_seconds, "source": source, "device": "cpu", "method": "M3",
        "input_sha256": input_hash, "weights_sha256": weights_hash,
        "config_sha256": {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root / "configs").rglob("*")) if p.is_file()},
        "git_commit": git_commit(), "command": command_for(args, root, source, weights),
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "timing_scope": "程式啟動後到影像輸出完成，含模型載入、來源驗證、影像讀寫與並排圖；不含紀錄檔寫入。",
        "output": output_path.name, "output_sha256": sha256_file(output_path),
        "side_by_side": side_path.name if args.side_by_side else None,
        "over_60_seconds": cpu_seconds > 60,
    }
    record_path = out / "records" / f"{run_id}.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_path = out / "timing.csv"
    fields = ["run_id", "name", "width", "height", "cpu_seconds", "source", "input_sha256", "weights_sha256"]
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({field: metadata[field] for field in fields})
    return metadata


def parser():
    value = argparse.ArgumentParser(description="以 CPU 執行原尺寸陰影圖校正並保存 PNG。")
    value.add_argument("--input", type=Path, required=True)
    value.add_argument("--out", type=Path, required=True)
    value.add_argument("--side-by-side", action="store_true")
    value.add_argument("--source", choices=["m1", "unet"], default="unet", help="陰影圖來源（預設 unet，免權重測試可用 m1）。")
    value.add_argument("--weights", type=Path)
    return value


def main():
    try:
        result = run_demo(parser().parse_args(), started_at=_PROCESS_STARTED)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"demo 停止：{exc}") from exc
    print(f"已輸出 {result['output']}，尺寸 {result['width']}×{result['height']}，CPU 耗時 {result['cpu_seconds']:.2f} 秒。")


if __name__ == "__main__":
    main()
