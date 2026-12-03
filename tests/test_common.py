"""驗證版本識別在 git 與獨立目錄環境下的行為。"""
import re
import pytest
from src import common


def test_standalone_commit_hashes_source_files(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    first = common.git_commit()
    assert re.fullmatch(r"standalone-sha256:[0-9a-f]{16}", first)
    assert common.git_commit() == first
    (tmp_path / "src/a.py").write_text("x = 2\n", encoding="utf-8")
    assert common.git_commit() != first


@pytest.mark.parametrize("git_marker", [False, True])
def test_commit_uses_project_boundary(tmp_path, monkeypatch, git_marker):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("pass\n", encoding="utf-8")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common.subprocess, "check_output", lambda *args, **kwargs: "b" * 40)
    if git_marker:
        (tmp_path / ".git").write_text("gitdir: worktree-path", encoding="utf-8")
        assert common.git_commit() == "b" * 40
    else:
        assert common.git_commit().startswith("standalone-sha256:")
