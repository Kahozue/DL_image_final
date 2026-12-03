"""僅在完整驗證集比較固定九組 M1 設定。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import yaml

from src.eval.metrics import psnr
from src.methods.m1_classical import correct


CLOSING_CANDIDATES = (5, 7, 9)
MEDIAN_CANDIDATES = (41, 61, 81)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"影像無法解碼：{path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def validation_rows(manifest: Path, root: Path) -> list[dict]:
    if manifest.name != "val.csv":
        raise ValueError("M1 調參只接受 val.csv")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 437 or any(set(row) != {"name", "img", "gt"} for row in rows):
        raise ValueError("驗證集必須包含完整 437 對與 name,img,gt 欄位")
    names = [row["name"] for row in rows]
    if names != sorted(set(names)):
        raise ValueError("驗證集檔名必須唯一且依字典序排列")
    for row in rows:
        for field in ("img", "gt"):
            relative = Path(row[field])
            if relative.is_absolute() or len(relative.parts) != 3 or relative.parts[:2] != ("train", field) or relative.name != row["name"]:
                raise ValueError("驗證資料僅能來自 train/img 與 train/gt")
            path = (root / relative).resolve()
            if not path.is_relative_to((root / "train" / field).resolve()) or not path.is_file():
                raise ValueError("驗證影像不存在或路徑超出 RDD_ROOT")
    return rows


def tune(manifest: Path, root: Path, output: Path, config: Path) -> dict:
    rows = validation_rows(manifest, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    from src.common import git_commit
    source_commit = git_commit()
    initial_config_hash = _sha256(config)
    scores = {(k_c, k_m): [] for k_c in CLOSING_CANDIDATES for k_m in MEDIAN_CANDIDATES}
    for index, row in enumerate(rows):
        image = _read_rgb(root / row["img"])
        target = _read_rgb(root / row["gt"])
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1 or target.shape != image.shape:
            raise ValueError(f"RDD 驗證影像尺寸不符：{row['name']}")
        for (k_c, k_m), values in scores.items():
            values.append(psnr(correct(image, k_c=k_c, k_m=k_m), target))
        print(f"驗證進度：{index + 1}/{len(rows)}", flush=True)
    records = [dict(k_c=k_c, k_m=k_m, mean_psnr=float(np.mean(values)),
                    median_psnr=float(np.median(values)), n=len(values))
               for (k_c, k_m), values in scores.items()]
    # 同分時固定選字典序較前的組合，避免人工選擇。
    selected = max(records, key=lambda item: item["mean_psnr"])
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    selected_config = dict(k_c=selected["k_c"], k_m=selected["k_m"],
                           max_long_edge=683, reference_percentile=90,
                           selection="validation_mean_psnr")
    config.write_text(yaml.safe_dump(selected_config, sort_keys=False), encoding="utf-8")
    metadata = dict(command=subprocess.list2cmdline(["python", "-m", "src.methods.tune_m1", *sys.argv[1:]]),
                    git_commit=source_commit, manifest_sha256=_sha256(manifest),
                    initial_config_sha256=initial_config_hash, config_sha256=_sha256(config),
                    candidates={"k_c": list(CLOSING_CANDIDATES), "k_m": list(MEDIAN_CANDIDATES)},
                    selected=selected, created_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="在完整驗證集選定 M1 參數")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/val.csv"))
    parser.add_argument("--rdd-root", type=Path, default=Path(os.environ.get("RDD_ROOT", "data/rdd")))
    parser.add_argument("--output", type=Path, default=Path("results/val/m1_tuning.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/m1.yaml"))
    args = parser.parse_args()
    metadata = tune(args.manifest, args.rdd_root, args.output, args.config)
    print(json.dumps(metadata["selected"], ensure_ascii=False))


if __name__ == "__main__":
    main()
