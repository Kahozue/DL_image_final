"""影像讀寫與實驗來源紀錄。"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[1]

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def git_commit():
    try:
        # 若於 git 專案內執行則記錄 HEAD；無 .git 的原始碼目錄改回傳實際原始碼雜湊。
        if not (ROOT / ".git").exists():
            raise OSError("獨立執行環境無 .git 目錄")
        return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        digest = hashlib.sha256()
        for path in sorted((ROOT / "src").rglob("*.py")):
            digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
        return f"standalone-sha256:{digest.hexdigest()[:16]}"

def load_rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)

def save_rgb(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), "RGB").save(path)

def load_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)

def now_iso():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()

def provenance(config_paths=()):
    configs = {}
    for value in config_paths:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        configs[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    # 寫入可重現指令，移除本機使用者目錄等環境識別資訊。
    argv = [Path(sys.executable).name, "-m", getattr(sys.modules.get("__main__"), "__spec__", None).name] if getattr(sys.modules.get("__main__"), "__spec__", None) else ["python", sys.argv[0]]
    argv += sys.argv[1:]
    return {"command": subprocess.list2cmdline(argv), "git_commit": git_commit(), "config_sha256": configs, "created_at": now_iso()}

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def rdd_root():
    return Path(os.environ.get("RDD_ROOT", ROOT / "data/rdd"))
