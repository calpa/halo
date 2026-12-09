"""Synthetic-secret tests for the trajectory redaction and packaging utility."""

import base64
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest


def load_module():
    path = Path(__file__).resolve().parents[2] / "halo" / "tools" / "traj_pack.py"
    spec = importlib.util.spec_from_file_location("traj_pack_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


traj_pack = load_module()

HF_SECRET = "hf_" + "a" * 30
SK_SECRET = "sk-proj-" + "b" * 30
GH_SECRET = "ghp_" + "c" * 30
AWS_SECRET = "AKIA" + "D" * 16
HEX_SECRET = "".join(f"{value:016x}" for value in range(0x12345678, 0x12345678 + 4))
B64_SECRET = base64.b64encode(bytes(range(32, 92))).decode("ascii")
PRIVATE_KEY = "-----BEGIN TEST PRIVATE KEY-----\nabc123\n-----END TEST PRIVATE KEY-----"


def write_synthetic_session(root: Path):
    events = [
        {"message": f"hf token {HF_SECRET}", "nested": {"token": SK_SECRET}},
        {"command": f"curl -H 'Bearer {GH_SECRET}'", "aws": AWS_SECRET},
        {"key": PRIVATE_KEY, "hex": HEX_SECRET, "blob": B64_SECRET},
    ]
    (root / "session.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    (root / "metadata.json").write_text(json.dumps({"access_token": "token-value-123456789"}), encoding="utf-8")
    (root / "blobs").mkdir()
    (root / "blobs" / "plain").write_text("ordinary session metadata", encoding="utf-8")


def test_redaction_preserves_json_and_extracted_archive_has_zero_hits(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "out"
    source.mkdir()
    write_synthetic_session(source)

    manifest = traj_pack.pack_trajectories(source, output)

    assert manifest["source"]["file_count"] == 3
    assert manifest["initial_scan"]["huggingface_token"]["hits"] == 1
    assert manifest["initial_scan"]["openai_key"]["hits"] == 1
    assert manifest["initial_scan"]["github_token"]["hits"] == 1
    assert manifest["initial_scan"]["aws_access_key"]["hits"] == 1
    assert manifest["initial_scan"]["private_key"]["hits"] == 1
    assert manifest["initial_scan"]["long_hex"]["hits"] == 1
    assert manifest["initial_scan"]["long_base64"]["hits"] == 1
    assert manifest["verification"]["total_hits"] == 0

    redacted_jsonl = (output / "staging" / "trajectories" / "session.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in redacted_jsonl.splitlines()]
    assert len(rows) == 3
    metadata = json.loads((output / "staging" / "trajectories" / "metadata.json").read_text(encoding="utf-8"))
    assert rows[2]["key"] == traj_pack.REDACTED
    assert metadata["access_token"] == traj_pack.REDACTED
    for secret in (HF_SECRET, SK_SECRET, GH_SECRET, AWS_SECRET, HEX_SECRET, B64_SECRET):
        assert secret not in redacted_jsonl

    with tarfile.open(output / "trajectories.tar.gz", "r:gz") as tar:
        names = tar.getnames()
    assert "trajectories/session.jsonl" in names
    assert "trajectories/metadata.json" in names
    assert manifest["archive"]["sha256"] == traj_pack.sha256_path(output / "trajectories.tar.gz")
    member_names = {member["name"] for member in manifest["archive"]["members"]}
    assert "trajectories/session.jsonl" in member_names


def test_output_directory_must_be_empty(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "out"
    source.mkdir()
    output.mkdir()
    (output / "occupied").write_text("x", encoding="utf-8")
    write_synthetic_session(source)
    with pytest.raises(ValueError, match="not empty"):
        traj_pack.pack_trajectories(source, output)


def test_cli_returns_zero_for_clean_verification(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "out"
    source.mkdir()
    write_synthetic_session(source)
    assert traj_pack.main([str(source), "--out", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification"]["total_hits"] == 0


def test_same_source_packages_to_the_same_sha256_twice(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_synthetic_session(source)
    # Long enough to exercise tar long-name handling, but broken into segments that are neither
    # long hex runs nor long base64 runs, since file names are scanned with the same secret patterns.
    long_name = "nested-" + "a" * 50 + "." + "b" * 50 + ".txt"
    (source / long_name).write_text("long-name member", encoding="utf-8")

    first = tmp_path / "first"
    second = tmp_path / "second"
    traj_pack.pack_trajectories(source, first)
    traj_pack.pack_trajectories(source, second)

    first_archive = first / "trajectories.tar.gz"
    second_archive = second / "trajectories.tar.gz"
    assert traj_pack.sha256_path(first_archive) == traj_pack.sha256_path(second_archive)
    assert first_archive.read_bytes() == second_archive.read_bytes()


def write_clean_session(root: Path):
    (root / "session.jsonl").write_text('{"message":"ordinary session line"}\n', encoding="utf-8")


def install_fake_trufflehog(tmp_path: Path, monkeypatch, body: str):
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    script = bindir / "trufflehog"
    script.write_text(body, encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    return script


def test_jsonl_split_only_on_lf_preserves_unicode_line_separators(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    raw_line = '{"text":"escaped\\u2028here \u2028 middle \u2029 end"}' + "\n"
    assert "\u2028" in raw_line and "\u2029" in raw_line and "\\u2028" in raw_line
    (source / "session.jsonl").write_text(raw_line, encoding="utf-8")

    output = tmp_path / "out"
    traj_pack.pack_trajectories(source, output)

    expected = json.loads(raw_line)
    redacted = (output / "staging" / "trajectories" / "session.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in redacted.split("\n") if line.strip()]
    assert len(rows) == 1
    assert rows[0] == expected
    assert rows[0]["text"] == expected["text"]

    extracted = output / "verify" / "trajectories" / "session.jsonl"
    verify_rows = [json.loads(line) for line in extracted.read_text(encoding="utf-8").split("\n") if line.strip()]
    assert len(verify_rows) == 1
    assert verify_rows[0] == expected


def test_secret_shaped_file_name_is_refused_before_any_copy(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    (source / f"session-{HF_SECRET}.jsonl").write_text('{"a":1}\n', encoding="utf-8")

    output = tmp_path / "out"
    with pytest.raises(ValueError) as excinfo:
        traj_pack.pack_trajectories(source, output)
    message = str(excinfo.value)
    assert HF_SECRET not in message
    assert traj_pack.REDACTED in message
    assert not (output / "manifest.json").exists()
    assert not (output / "staging").exists()


def test_secret_shaped_output_path_is_refused(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    output = tmp_path / f"out-{HF_SECRET}"
    with pytest.raises(ValueError) as excinfo:
        traj_pack.pack_trajectories(source, output)
    assert HF_SECRET not in str(excinfo.value)


def test_external_scan_ran_clean_when_scanner_exits_zero(tmp_path, monkeypatch):
    install_fake_trufflehog(tmp_path, monkeypatch, "#!/bin/sh\nexit 0\n")
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    output = tmp_path / "out"
    assert traj_pack.main([str(source), "--out", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "ran"
    assert manifest["external_scan"]["findings"] == 0


def test_external_scan_ran_findings_make_cli_fail(tmp_path, monkeypatch):
    install_fake_trufflehog(tmp_path, monkeypatch, '#!/bin/sh\necho "{\\"DetectorName\\":\\"x\\"}"\nexit 0\n')
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    output = tmp_path / "out"
    assert traj_pack.main([str(source), "--out", str(output)]) == 2
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "ran"
    assert manifest["external_scan"]["findings"] == 1


def test_external_scan_failed_on_nonzero_exit(tmp_path, monkeypatch):
    install_fake_trufflehog(tmp_path, monkeypatch, "#!/bin/sh\nexit 1\n")
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    output = tmp_path / "out"
    assert traj_pack.main([str(source), "--out", str(output)]) == 2
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "failed"
    assert manifest["external_scan"]["exit_code"] == 1
    assert "reason" in manifest["external_scan"]


def test_external_scan_failed_on_timeout(tmp_path, monkeypatch):
    install_fake_trufflehog(tmp_path, monkeypatch, "#!/bin/sh\nexec /bin/sleep 5\n")
    monkeypatch.setattr(traj_pack, "EXTERNAL_SCAN_TIMEOUT", 1)
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    output = tmp_path / "out"
    assert traj_pack.main([str(source), "--out", str(output)]) == 2
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "failed"
    assert "timed out" in manifest["external_scan"]["reason"]


def test_external_scan_failed_on_unparseable_output(tmp_path, monkeypatch):
    install_fake_trufflehog(tmp_path, monkeypatch, "#!/bin/sh\necho not-json-at-all\nexit 0\n")
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)
    output = tmp_path / "out"
    assert traj_pack.main([str(source), "--out", str(output)]) == 2
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "failed"
    assert "parseable" in manifest["external_scan"]["reason"]


def test_external_scan_unavailable_nonfatal_unless_required(tmp_path, monkeypatch):
    empty_bin = tmp_path / "emptybin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.delenv("TRAJ_PACK_REQUIRE_EXTERNAL_SCAN", raising=False)
    source = tmp_path / "source"
    source.mkdir()
    write_clean_session(source)

    first = tmp_path / "first"
    assert traj_pack.main([str(source), "--out", str(first)]) == 0
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "unavailable"

    monkeypatch.setenv("TRAJ_PACK_REQUIRE_EXTERNAL_SCAN", "1")
    second = tmp_path / "second"
    assert traj_pack.main([str(source), "--out", str(second)]) == 2
    manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["external_scan"]["status"] == "unavailable"
