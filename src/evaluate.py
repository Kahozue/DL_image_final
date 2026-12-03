"""依 manifest 評估 M0 至 M3 四種方法於原尺寸 uint8 RGB 的逐張 PSNR 與統計。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from src.common import git_commit, load_rgb, load_yaml, sha256_file
from src.eval.metrics import psnr

METHODS = ("M0", "M1", "M2", "M3")
TAIPEI = timezone(timedelta(hours=8))


def timestamp() -> str:
    return datetime.now(TAIPEI).isoformat(timespec="seconds")


def json_number(value: float) -> float | str:
    return "Infinity" if math.isinf(value) else float(value)


def summarize_rows(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("評估清單不得為空。")
    summary = {"n": len(rows), "methods": {}}
    for method in METHODS:
        values = np.array([float(row[method]) for row in rows], dtype=np.float64)
        if np.isnan(values).any() or np.isneginf(values).any():
            raise ValueError("PSNR 不得含 NaN 或負無限大。")
        summary["methods"][method] = {
            "mean": json_number(float(np.mean(values))),
            "median": json_number(float(np.median(values))),
            "n": len(values),
            "infinite_count": int(np.isposinf(values).sum()),
        }
    summary["m3_gt_m2_count"] = sum(float(row["M3"]) > float(row["M2"]) for row in rows)
    return summary


def write_results(rows: list[dict], out: Path, metadata: dict) -> dict:
    summary = summarize_rows(rows)
    summary.update(metadata)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", *METHODS])
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def read_manifest(path: Path, root: Path, split: str) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["name", "img", "gt"]:
            raise ValueError("manifest 欄位必須為 name,img,gt。")
        rows = list(reader)
    names = [row["name"] for row in rows]
    if not rows or names != sorted(set(names)):
        raise ValueError("manifest 必須按完整檔名字典序排序且不可重複。")
    prefix = "test" if split == "test" else "train"
    for row in rows:
        if not row["name"] or Path(row["name"]).name != row["name"] or "\\" in row["name"]:
            raise ValueError("manifest 檔名不可包含路徑。")
        for kind in ("img", "gt"):
            expected = f"{prefix}/{kind}/{row['name']}"
            if row[kind] != expected or not (root / row[kind]).resolve().is_relative_to(root.resolve()):
                raise ValueError("manifest 路徑與 split 不符或超出 RDD_ROOT。")
    if split == "test" and len(rows) != 545:
        raise ValueError("測試 manifest 必須恰為 545 對。")
    return rows


def evaluate(args: argparse.Namespace, *, repo_root: Path | None = None) -> dict:
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    rdd_root = Path(args.rdd_root or os.environ.get("RDD_ROOT", str(root / "data/rdd"))).resolve()
    out = Path(args.out).resolve() if args.out else root / "eval_out" / args.split
    rows = read_manifest(root / "data/manifests" / f"{args.split}.csv", rdd_root, args.split)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit 必須大於零。")
        rows = rows[:args.limit]
    command = subprocess.list2cmdline(["python", "-m", "src.evaluate", *sys.argv[1:]])
    return evaluate_rows(rows, args, root, rdd_root, out, command)


def evaluate_rows(
    rows: list[dict],
    args: argparse.Namespace,
    root: Path,
    rdd_root: Path,
    out: Path,
    command: str,
) -> dict:
    source = args.source or "unet"
    weights = Path(args.weights) if args.weights else (root / "runs/formal/best.pt" if source == "unet" else None)
    if weights is not None and not weights.is_absolute():
        weights = (root / weights).resolve()
    model = None
    if source == "unet" and args.outputs_root is None:
        if weights is None or not weights.is_file():
            raise ValueError("找不到 U-Net 模型權重，請先下載 best.pt 並以 --weights 指定路徑。")
        from src.models.unet_shadow import load_model
        model = load_model(weights, device=args.device)
    m1_config = load_yaml(root / "configs/m1.yaml")
    if args.outputs_root is None:
        from src.infer import run_methods
    measured = []
    dimensions = {}
    for row in rows:
        truth = load_rgb(rdd_root / row["gt"])
        original = load_rgb(rdd_root / row["img"])
        if truth.ndim != 3 or truth.shape[2] != 3 or min(truth.shape[:2]) < 1 or original.shape != truth.shape:
            raise ValueError(f"RDD 輸入與真值必須為相同原尺寸 RGB：{row['name']}")
        size_key = f"{original.shape[1]}x{original.shape[0]}"
        dimensions[size_key] = dimensions.get(size_key, 0) + 1
        if args.outputs_root is not None:
            outputs = {"M0": original}
            for method in METHODS[1:]:
                outputs[method] = load_rgb(Path(args.outputs_root) / method / (row["name"] + ".png"))
        else:
            outputs = run_methods(original, source=source, model=model, m1_config=m1_config, device=args.device)
        result = {"name": row["name"]}
        for method in METHODS:
            output = outputs[method]
            if output.dtype != np.uint8 or output.shape != truth.shape:
                raise ValueError(f"{method} 輸出必須是原尺寸 uint8 RGB。")
            result[method] = psnr(output, truth, data_range=255)
        measured.append(result)
    configs = {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted((root / "configs").rglob("*"))
        if p.is_file()
    }
    commit = git_commit()
    return write_results(measured, out, {
        "git_commit": commit,
        "config_sha256": configs,
        "generated_at": timestamp(),
        "command": command,
        "split": args.split,
        "shadow_source": source,
        "weights_sha256": sha256_file(weights) if weights and weights.is_file() else None,
        "manifest_sha256": sha256_file(root / "data/manifests" / f"{args.split}.csv"),
        "native_dimensions": dimensions,
        "data_range": 255,
        "infinite_psnr_encoding": "Infinity",
    })


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="計算 RDD 四種方法的逐張 PSNR 與統計。")
    value.add_argument("--split", choices=["dev200", "train", "val", "test"], required=True)
    value.add_argument("--rdd-root")
    value.add_argument("--source", choices=["m1", "unet"], default="unet")
    value.add_argument("--weights")
    value.add_argument("--device", default="cpu")
    value.add_argument("--out")
    value.add_argument("--limit", type=int)
    value.add_argument("--outputs-root", help="讀取預存的 M1 至 M3 輸出資料夾進行評估。")
    return value


def main() -> None:
    try:
        summary = evaluate(parser().parse_args())
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"評估停止：{exc}") from exc
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
