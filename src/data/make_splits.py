"""依完整遠端檔名索引建立固定的 RDD 切分。"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def provenance(repo_root=None, command=None):
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    from src.common import git_commit
    try:
        commit = git_commit()
    except RuntimeError:
        commit = "無法取得"
    return {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "command": command or subprocess.list2cmdline(["python", *sys.orig_argv[1:]]),
        "git_commit": commit,
        "generator_sha256": {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "src/data/fetch_rdd.py", root / "src/data/make_splits.py") if p.exists()},
    }


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_splits(index_path, output_dir, log_path, *, val_count=437, dev_count=200,
                require_evidence=True):
    index_path, output_dir = Path(index_path), Path(output_dir)
    if require_evidence:
        proof_path = index_path.with_suffix(".json")
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
        if not proof.get("complete") or proof.get("index_sha256") != digest:
            raise ValueError("遠端清單完整性證據遺失或 sha256 不符，停止切分")
    rows = read_csv(index_path)
    groups = {}
    group_counts = {}
    duplicates = {}
    for row in rows:
        key = (row["split"], row["kind"])
        group_counts[key] = group_counts.get(key, 0) + 1
        if key not in groups:
            groups[key] = {}
        name = row["name"]
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("遠端檔名含路徑")
        if name in groups[key]:
            if key[1] != "back_gt":
                raise ValueError(f"遠端清單含重複檔名：{key} {name}")
            duplicates.setdefault(key, []).append(name)
        groups[key][name] = row
    metadata = provenance()
    if require_evidence:
        proof["last_manifest_verification"] = metadata
        proof_path.write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    paired, lines = {}, ["產生紀錄：" + json.dumps(metadata, ensure_ascii=False, sort_keys=True)]
    for split in ("train", "test"):
        for kind in ("img", "gt", "back_gt"):
            if (split, kind) not in groups:
                raise ValueError(f"遠端清單缺少 {split}/{kind}")
            lines.append(f"{split}/{kind}: {group_counts[split, kind]}")
        lines.append(f"{split}/back_gt 重複名稱：{json.dumps(sorted(duplicates.get((split, 'back_gt'), [])), ensure_ascii=False)}")
        images, truths = set(groups[split, "img"]), set(groups[split, "gt"])
        lines.append(f"{split} 僅 img：{json.dumps(sorted(images-truths), ensure_ascii=False)}")
        lines.append(f"{split} 僅 gt：{json.dumps(sorted(truths-images), ensure_ascii=False)}")
        names = sorted(images & truths)
        lines.append(f"{split} 配對交集：{len(names)}")
        paired[split] = [{"name": n, "img": f"{split}/img/{n}",
                          "gt": f"{split}/gt/{n}"} for n in names]
    if len(paired["train"]) < val_count + dev_count:
        raise ValueError("訓練配對不足以切出指定驗證集及開發集")
    if require_evidence and len(paired["test"]) != 545:
        raise ValueError("測試配對數量與規範不符，停止切分")
    splits = {"train": paired["train"][:-val_count],
              "val": paired["train"][-val_count:], "test": paired["test"]}
    splits["dev200"] = splits["train"][:dev_count]
    for split, items in splits.items():
        write_csv(output_dir / f"{split}.csv", items, ["name", "img", "gt"])
        lines.append(f"{split}.csv: {len(items)}")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = {key: len(value) for key, value in splits.items()}
    summary = {**metadata, "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(), "counts": counts, "manifest_sha256": {key: hashlib.sha256((output_dir / f"{key}.csv").read_bytes()).hexdigest() for key in splits}}
    Path(log_path).with_name("index_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return counts


def main():
    parser = argparse.ArgumentParser(description="從完整遠端索引建立固定切分")
    parser.add_argument("--index", type=Path, default=Path("data/manifests/remote_index.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/manifests"))
    parser.add_argument("--log", type=Path, default=Path("results/data/pairing_log.txt"))
    args = parser.parse_args()
    print(json.dumps(make_splits(args.index, args.out, args.log), ensure_ascii=False))


if __name__ == "__main__":
    main()
