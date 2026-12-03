"""資料索引、固定切分、隔離與續傳行為測試。"""
import io
import json
from pathlib import Path
import zipfile

import pytest
from PIL import Image

from src.data.fetch_rdd import _fetch, fetch_test, parse_listing
from src.data.make_splits import make_splits, read_csv, write_csv


def index_fixture(path):
    rows = []
    for split in ("train", "test"):
        for kind in ("img", "gt", "back_gt"):
            names = ["A.jpg", "a.jpg", "b.JPG", "c.jpg", "d.jpg"]
            if kind == "img":
                names += ["only_img.jpg"]
            if kind == "gt":
                names += ["only_gt.jpg"]
            rows.extend({"split": split, "kind": kind, "name": n, "file_id": n} for n in reversed(names))
    write_csv(path, rows, ["split", "kind", "name", "file_id"])


def test_pair_intersection_sorting_and_determinism(tmp_path):
    index = tmp_path / "remote_index.csv"
    index_fixture(index)
    counts = make_splits(index, tmp_path / "first", tmp_path / "first.log", val_count=2, dev_count=2, require_evidence=False)
    make_splits(index, tmp_path / "second", tmp_path / "second.log", val_count=2, dev_count=2, require_evidence=False)
    assert counts == {"train": 3, "val": 2, "test": 5, "dev200": 2}
    assert [r["name"] for r in read_csv(tmp_path / "first/train.csv")] == ["A.jpg", "a.jpg", "b.JPG"]
    assert [r["name"] for r in read_csv(tmp_path / "first/val.csv")] == ["c.jpg", "d.jpg"]
    assert "only_img.jpg" in (tmp_path / "first.log").read_text(encoding="utf-8")
    assert "only_gt.jpg" in (tmp_path / "first.log").read_text(encoding="utf-8")
    for split in counts:
        assert (tmp_path / f"first/{split}.csv").read_bytes() == (tmp_path / f"second/{split}.csv").read_bytes()


def test_missing_completeness_evidence_rejected(tmp_path):
    index = tmp_path / "remote_index.csv"
    index_fixture(index)
    with pytest.raises(FileNotFoundError):
        make_splits(index, tmp_path / "out", tmp_path / "log")
    index.with_suffix(".json").write_text(json.dumps({"complete": True, "index_sha256": "incorrect"}))
    with pytest.raises(ValueError, match="sha256"):
        make_splits(index, tmp_path / "out", tmp_path / "log")
    assert not (tmp_path / "out/train.csv").exists()


def test_listing_rejects_truncation_and_unparsed_entries():
    page = '<html><div class="flip-entries"><div class="flip-entry" id="entry-ID"><a href="https://drive.google.com/file/d/ID/view"><div class="flip-entry-title">a.JPG</div></a></div></div></html>'
    assert parse_listing(page) == [{"id": "ID", "name": "a.JPG", "folder": False}]
    with pytest.raises(ValueError):
        parse_listing(page[:-7])
    with pytest.raises(ValueError):
        parse_listing(page.replace('</html>', '<div class="flip-entry"></div></html>'))


def test_download_is_decoded_hashed_and_idempotent(tmp_path, monkeypatch):
    index, manifest = tmp_path / "index.csv", tmp_path / "dev.csv"
    write_csv(index, [{"split": "train", "kind": "img", "name": "a.jpg", "file_id": "ID"}], ["split", "kind", "name", "file_id"])
    write_csv(manifest, [{"name": "a.jpg", "img": "train/img/a.jpg", "gt": "train/img/a.jpg"}], ["name", "img", "gt"])
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), "white").save(buffer, format="JPEG")
    calls = []
    def fake_download(url):
        calls.append(url)
        return buffer.getvalue()
    monkeypatch.setattr("src.data.fetch_rdd.get_bytes", fake_download)
    root = tmp_path / "rdd"
    assert _fetch([manifest], index, root) == {"downloaded": 1, "skipped": 0}
    assert _fetch([manifest], index, root) == {"downloaded": 0, "skipped": 1}
    assert len(calls) == 1
    assert len(read_csv(root / "download_log.csv")[0]["sha256"]) == 64
    assert not (root / "train/img/a.jpg.part").exists()
    (root / "train/img/a.jpg").write_bytes(b"corrupted")
    assert _fetch([manifest], index, root)["downloaded"] == 1


def test_invalid_download_never_becomes_final_image(tmp_path, monkeypatch):
    index, manifest = tmp_path / "index.csv", tmp_path / "dev.csv"
    write_csv(index, [{"split": "train", "kind": "img", "name": "a.jpg", "file_id": "ID"}], ["split", "kind", "name", "file_id"])
    write_csv(manifest, [{"name": "a.jpg", "img": "train/img/a.jpg", "gt": "train/img/a.jpg"}], ["name", "img", "gt"])
    monkeypatch.setattr("src.data.fetch_rdd.get_bytes", lambda url: b"<html>quota exceeded</html>")
    with pytest.raises(OSError):
        _fetch([manifest], index, tmp_path / "rdd")
    assert not (tmp_path / "rdd/train/img/a.jpg").exists()
    assert not (tmp_path / "rdd/download_log.csv").exists()


def test_test_download_requires_explicit_allow_test(tmp_path):
    manifest = tmp_path / "test.csv"
    write_csv(manifest, [{"name": "a.jpg", "img": "test/img/a.jpg", "gt": "test/gt/a.jpg"}], ["name", "img", "gt"])
    with pytest.raises(PermissionError, match="--profile test"):
        _fetch([manifest], tmp_path / "missing-index.csv", tmp_path / "rdd")


def test_back_gt_duplicate_names_are_recorded_not_used(tmp_path):
    index = tmp_path / "index.csv"
    index_fixture(index)
    rows = read_csv(index)
    rows.append({"split": "train", "kind": "back_gt", "name": "A.jpg", "file_id": "another-ID"})
    write_csv(index, rows, ["split", "kind", "name", "file_id"])
    counts = make_splits(index, tmp_path / "out", tmp_path / "log", val_count=2, dev_count=2, require_evidence=False)
    assert counts["train"] == 3
    log = (tmp_path / "log").read_text(encoding="utf-8")
    assert "train/back_gt: 6" in log
    assert 'train/back_gt 重複名稱：["A.jpg"]' in log


def test_train_zip_extracts_only_selected_manifest_entries(tmp_path, monkeypatch):
    index, manifest = tmp_path / "index.csv", tmp_path / "dev.csv"
    write_csv(index, [{"split": "train", "kind": "img", "name": "a.jpg", "file_id": "ID"}], ["split", "kind", "name", "file_id"])
    write_csv(manifest, [{"name": "a.jpg", "img": "train/img/a.jpg", "gt": "train/img/a.jpg"}], ["name", "img", "gt"])
    image = io.BytesIO()
    Image.new("RGB", (5, 4), "white").save(image, format="JPEG")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("RDD_data/train/img/a.jpg", image.getvalue())
        handle.writestr("RDD_data/train/img/unused.jpg", image.getvalue())
    monkeypatch.setattr("src.data.fetch_rdd.get_bytes", lambda url: archive.getvalue())
    root = tmp_path / "rdd"
    assert _fetch([manifest], index, root, zip_url="https://example.invalid/train.zip")["downloaded"] == 1
    assert not (root / "train/img/unused.jpg").exists()
    assert not (root / "source.zip.part").exists()


@pytest.mark.parametrize("bad_name", ["../train/img/a.jpg", "/train/img/a.jpg"])
def test_zip_rejects_unsafe_member_paths(tmp_path, monkeypatch, bad_name):
    index, manifest = tmp_path / "index.csv", tmp_path / "dev.csv"
    write_csv(index, [{"split": "train", "kind": "img", "name": "a.jpg", "file_id": "ID"}], ["split", "kind", "name", "file_id"])
    write_csv(manifest, [{"name": "a.jpg", "img": "train/img/a.jpg", "gt": "train/img/a.jpg"}], ["name", "img", "gt"])
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(bad_name, b"invalid")
    monkeypatch.setattr("src.data.fetch_rdd.get_bytes", lambda url: archive.getvalue())
    with pytest.raises(ValueError, match="不安全"):
        _fetch([manifest], index, tmp_path / "rdd", zip_url="https://example.invalid/train.zip")
    assert not (tmp_path / "rdd/train/img/a.jpg").exists()
