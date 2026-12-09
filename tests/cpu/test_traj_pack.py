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
    assert json.loads((output / "staging" / "trajectories" / "metadata.json").read_text(encoding="utf-8"))
    for secret in (HF_SECRET, SK_SECRET, GH_SECRET, AWS_SECRET, HEX_SECRET, B64_SECRET, PRIVATE_KEY):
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
    long_name = "nested-" + "a" * 110
    (source / long_name).write_text("long-name member", encoding="utf-8")

    first = tmp_path / "first"
    second = tmp_path / "second"
    traj_pack.pack_trajectories(source, first)
    traj_pack.pack_trajectories(source, second)

    first_archive = first / "trajectories.tar.gz"
    second_archive = second / "trajectories.tar.gz"
    assert traj_pack.sha256_path(first_archive) == traj_pack.sha256_path(second_archive)
    assert first_archive.read_bytes() == second_archive.read_bytes()
