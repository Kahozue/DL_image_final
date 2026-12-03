"""建立 RDD 遠端索引並依 profile（dev、train、test）下載資料。"""
import argparse
import hashlib
import html
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .make_splits import make_splits, provenance, read_csv, write_csv

ROOT_ID = "1nS-p9qKCsFjOFyzq5q2m-Dq-PJVmLfNc"
ENTRY = re.compile(r'<div class="flip-entry" id="entry-([^"]+)"[^>]*>.*?<a href="([^"]+)".*?<div class="flip-entry-title">(.*?)</div>', re.S)
LOG_FIELDS = ["path", "size", "sha256"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def retry(action):
    for attempt in range(4):
        try:
            return action()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if attempt == 3:
                raise
            time.sleep((2, 4, 8)[attempt])


def get_bytes(url):
    def request():
        with urllib.request.urlopen(url, timeout=90) as response:
            return response.read()
    return retry(request)


def parse_listing(text):
    if not text.rstrip().endswith("</html>") or 'class="flip-entries"' not in text:
        raise ValueError("Drive 清單未完整結束或沒有可辨識的項目容器")
    if re.search(r'nextPageToken|next-page|load-more|show-more|pagination', text, re.I):
        raise ValueError("Drive 清單含分頁標記，不能確認完整")
    entries = []
    for file_id, url, name in ENTRY.findall(text):
        entries.append({"id": file_id, "name": html.unescape(re.sub('<[^>]+>', '', name)),
                        "folder": "/folders/" in html.unescape(url)})
    count = text.count('class="flip-entry"')
    if not entries or len(entries) != count:
        raise ValueError("Drive 項目數與解析結果不符或清單為空")
    if len({x["id"] for x in entries}) != count:
        raise ValueError("Drive 清單含重複 ID")
    return sorted(entries, key=lambda x: (x["name"], x["id"]))


def list_folder(folder_id):
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}"
    first = parse_listing(get_bytes(url).decode("utf-8"))
    second = parse_listing(get_bytes(url).decode("utf-8"))
    if first != second:
        raise ValueError("同一遠端資料夾兩次列出的檔案不一致，停止建立索引")
    return first


def child_folder(entries, name):
    found = [x for x in entries if x["name"] == name and x["folder"]]
    if len(found) != 1:
        raise ValueError(f"找不到唯一的遠端資料夾：{name}")
    return found[0]["id"]


def build_remote_index(manifest_dir):
    manifest_dir = Path(manifest_dir)
    root = list_folder(ROOT_ID)
    records, folders = [], []
    for split in ("train", "test"):
        children = list_folder(child_folder(root, split))
        for kind in ("img", "gt", "back_gt"):
            folder_id = child_folder(children, kind)
            entries = list_folder(folder_id)
            if any(x["folder"] for x in entries):
                raise ValueError("影像資料夾出現額外子資料夾，停止索引")
            # 已知公開資料規模作為截斷警報；實際配對依完整清單交集決定。
            expected = {4371, 4379} if split == "train" else {545}
            if len(entries) not in expected:
                raise ValueError(f"{split}/{kind} 實際列出 {len(entries)}，與規劃觀察不符，需人工確認完整性")
            folders.append({"split": split, "kind": kind, "folder_id": folder_id,
                            "count": len(entries), "identical_independent_listings": 2})
            records.extend({"split": split, "kind": kind, "name": x["name"],
                            "file_id": x["id"]} for x in entries)
            print(f"已完整列出 {split}/{kind}: {len(entries)}", flush=True)
    path = manifest_dir / "remote_index.csv"
    write_csv(path, records, ["split", "kind", "name", "file_id"])
    proof = {**provenance(), "complete": True, "source_folder_id": ROOT_ID,
             "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
             "index_sha256": sha256(path), "folders": folders,
             "validation": "兩次獨立清單一致、HTML 完整結尾、全部 entry 解析、無分頁、規模核對"}
    path.with_suffix(".json").write_text(json.dumps(proof, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return path


def validate_image(path):
    from PIL import Image
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        if image.width <= 0 or image.height <= 0:
            raise ValueError("下載影像尺寸無效")


def resolve_relative(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("資料路徑超出 RDD_ROOT")
    return path


def _fetch(manifest_paths, index_path, rdd_root, *, allow_test=False, zip_url=None, workers=4):
    if workers < 1 or workers > 16:
        raise ValueError("下載平行數必須介於 1 與 16")
    rdd_root = Path(rdd_root)
    wanted = {}
    for manifest in manifest_paths:
        for row in read_csv(manifest):
            for field in ("img", "gt"):
                relative = row[field]
                parts = Path(relative).parts
                if len(parts) != 3 or parts[0] not in ("train", "test") or parts[1] not in ("img", "gt"):
                    raise ValueError("manifest 路徑格式無效")
                if parts[0] == "test" and not allow_test:
                    raise PermissionError("下載測試集請明確指定 --profile test")
                wanted[relative] = None
    index = {f'{r["split"]}/{r["kind"]}/{r["name"]}': r["file_id"] for r in read_csv(index_path)}
    missing = set(wanted) - set(index)
    if missing:
        raise ValueError(f"遠端索引缺少 manifest 項目：{sorted(missing)[:3]}")
    log_path = rdd_root / "download_log.csv"
    log = {r["path"]: r for r in read_csv(log_path)} if log_path.exists() else {}
    pending = []
    skipped = 0
    for relative in sorted(wanted):
        target = resolve_relative(rdd_root, relative)
        previous = log.get(relative)
        if previous and target.exists() and target.stat().st_size == int(previous["size"]):
            if sha256(target) == previous["sha256"]:
                skipped += 1
                continue
        pending.append(relative)
    if not pending:
        return {"downloaded": 0, "skipped": skipped}
    rdd_root.mkdir(parents=True, exist_ok=True)
    archive_path = None
    archive = None
    members = {}
    if zip_url:
        # 若為非 test profile，壓縮檔不可含 test 目錄以避免混用切分。
        archive_path = rdd_root / "source.zip.part"
        archive_path.write_bytes(get_bytes(zip_url))
        archive = zipfile.ZipFile(archive_path)
        for info in archive.infolist():
            parts = Path(info.filename.replace("\\", "/")).parts
            if ".." in parts or info.filename.startswith("/"):
                archive.close()
                raise ValueError("壓縮檔含不安全路徑")
            if "test" in parts and not allow_test:
                archive.close()
                raise PermissionError("開發壓縮檔不可包含 test，請提供只有 train 的壓縮檔")
            for position in range(len(parts)-2):
                relative = "/".join(parts[position:])
                if relative in wanted:
                    if relative in members:
                        archive.close()
                        raise ValueError("壓縮檔內同一資料路徑重複")
                    members[relative] = info
    def download_one(relative):
        target = resolve_relative(rdd_root, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        if archive is not None:
            if relative not in members:
                raise ValueError(f"壓縮檔缺少 {relative}")
            with archive.open(members[relative]) as source, part.open("wb") as dest:
                shutil.copyfileobj(source, dest)
        else:
            url = f"https://drive.usercontent.google.com/download?id={index[relative]}&export=download"
            part.write_bytes(get_bytes(url))
        validate_image(part)
        part.replace(target)
        return {"path": relative, "size": target.stat().st_size, "sha256": sha256(target)}

    downloaded = 0
    try:
        # 單一主執行緒更新下載紀錄，網路與影像解碼可平行處理。
        parallel = workers if archive is None else 1
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            remaining = iter(pending)
            active = {pool.submit(download_one, name) for name in [next(remaining, None) for _ in range(parallel)] if name is not None}
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    record = future.result()
                    log[record["path"]] = record
                    temporary_log = log_path.with_name(log_path.name + ".part")
                    write_csv(temporary_log, [log[k] for k in sorted(log)], LOG_FIELDS)
                    temporary_log.replace(log_path)
                    downloaded += 1
                    if downloaded % 25 == 0:
                        print(f"已下載 {downloaded}/{len(pending)}，略過 {skipped}", flush=True)
                    name = next(remaining, None)
                    if name is not None:
                        active.add(pool.submit(download_one, name))
    finally:
        if archive:
            archive.close()
        if archive_path and archive_path.exists():
            archive_path.unlink()
    return {"downloaded": downloaded, "skipped": skipped}


def fetch_profile(repo_root, rdd_root, profile="dev", *, zip_url=None, workers=4):
    if profile not in ("dev", "train", "test"):
        raise ValueError("profile 只接受 dev、train 或 test")
    manifests = Path(repo_root) / "data/manifests"
    rdd_root = Path(rdd_root)
    prefix = "test" if profile == "test" else "train"
    for kind in ("img", "gt"):
        (rdd_root / prefix / kind).mkdir(parents=True, exist_ok=True)
    if profile == "test":
        return _fetch([manifests / "test.csv"], manifests / "remote_index.csv", rdd_root, allow_test=True, zip_url=zip_url, workers=workers)
    splits = ("dev200", "val") if profile == "dev" else ("train", "val")
    return _fetch([manifests / f"{x}.csv" for x in splits], manifests / "remote_index.csv", rdd_root, zip_url=zip_url, workers=workers)


def fetch_test(repo_root, rdd_root, *, workers=4):
    return fetch_profile(repo_root, rdd_root, profile="test", workers=workers)


def main():
    parser = argparse.ArgumentParser(description="建立 RDD 遠端索引或下載 dev、train、test 切分資料")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--rdd-root", type=Path, default=Path(os.environ.get("RDD_ROOT", "data/rdd")))
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--profile", choices=("dev", "train", "test"), default="dev")
    parser.add_argument("--workers", type=int, default=4, help="下載平行數，預設 4")
    parser.add_argument("--zip-url", help="對應所選 profile 的資料壓縮檔網址")
    args = parser.parse_args()
    manifests = args.repo_root / "data/manifests"
    if args.index_only:
        index_path = build_remote_index(manifests)
        result = make_splits(index_path, manifests, args.repo_root / "results/data/pairing_log.txt")
    else:
        result = fetch_profile(args.repo_root, args.rdd_root, args.profile, zip_url=args.zip_url, workers=args.workers)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
