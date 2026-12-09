"""評測測試集位置：環境變數與 repo 備援都要是一般檔案，sha256 也要對。"""

import conftest
import pytest
from conftest import TEST_SEED, committed

from evidencego import eval_data, generate, scenario


def write_canonical(path):
    scenario.write_rows(str(path), generate.generate("test", 300, TEST_SEED))


def test_environment_directory_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA", str(tmp_path))
    with pytest.raises(ValueError, match="不是一般檔案"):
        eval_data.resolve_test_data_path(tmp_path)


def test_environment_empty_file_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA", str(path))
    with pytest.raises(ValueError, match="sha256 不符"):
        eval_data.resolve_test_data_path(tmp_path)


def test_environment_wrong_content_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "wrong.jsonl"
    path.write_text('{"id":"wrong"}\n', encoding="utf-8")
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA", str(path))
    with pytest.raises(ValueError, match="sha256 不符"):
        eval_data.resolve_test_data_path(tmp_path)


def test_repo_fallback_wrong_content_is_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("EVIDENCEGO_TEST_DATA", raising=False)
    data = tmp_path / "evidencego_data"
    data.mkdir()
    (data / "test.jsonl").write_text('{"id":"wrong"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 不符"):
        eval_data.resolve_test_data_path(tmp_path)


def test_repo_fallback_valid_file_is_accepted(tmp_path, monkeypatch):
    monkeypatch.delenv("EVIDENCEGO_TEST_DATA", raising=False)
    data = tmp_path / "evidencego_data"
    data.mkdir()
    path = data / "test.jsonl"
    write_canonical(path)
    assert eval_data.resolve_test_data_path(tmp_path) == path


def test_committed_fails_when_configured_path_is_missing(tmp_path, monkeypatch):
    missing = tmp_path / "missing.jsonl"
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA", str(missing))
    with pytest.raises(BaseException, match="指向不存在的檔案"):
        committed("test")


def test_committed_fails_when_required_and_no_test_data(tmp_path, monkeypatch):
    monkeypatch.delenv("EVIDENCEGO_TEST_DATA", raising=False)
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA_REQUIRED", "1")
    monkeypatch.setattr(conftest, "ROOT", tmp_path)
    with pytest.raises(BaseException, match="找不到 EvidenceGo 測試集"):
        committed("test")


def test_committed_fails_when_configured_file_has_wrong_hash(tmp_path, monkeypatch):
    path = tmp_path / "wrong.jsonl"
    path.write_text('{"id":"wrong"}\n', encoding="utf-8")
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA", str(path))
    with pytest.raises(BaseException, match="sha256 不符"):
        committed("test")
