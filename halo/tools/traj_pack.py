"""Redact and package agent session trajectories without printing session content.

    python halo/tools/traj_pack.py /path/to/session-dir --out /tmp/trajectory-package

The output directory receives a redacted staging tree, a deterministic ``trajectories.tar.gz``, and a
``manifest.json`` with counts, file names, sizes and hashes. Secret values are never written to stdout or the
manifest. The module uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REDACTED = "[REDACTED]"
SENSITIVE_ASSIGNMENT_KEY_RE = re.compile(r"(?i)^(?:token|access_token|api[_-]?key)$")
EXTERNAL_SCAN_TIMEOUT = 120
REQUIRE_EXTERNAL_SCAN_ENV = "TRAJ_PACK_REQUIRE_EXTERNAL_SCAN"


@dataclass(frozen=True)
class SecretPattern:
    """One detector. ``prefix_group`` keeps a non-secret label such as ``Bearer `` outside the redaction."""

    name: str
    regex: re.Pattern[str]
    sample: str
    prefix_group: str | None = None

    def substitute(self, text: str) -> str:
        if self.prefix_group is None:
            return self.regex.sub(REDACTED, text)
        return self.regex.sub(lambda match: match.group(self.prefix_group) + REDACTED, text)


SECRET_PATTERNS = (
    SecretPattern(
        "private_key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        REDACTED,
    ),
    SecretPattern(
        "bearer_header",
        re.compile(r"(?i)(?P<prefix>bearer\s+)(?P<secret>[A-Za-z0-9._~+/=-]{16,})"),
        "Bearer [REDACTED]",
        "prefix",
    ),
    SecretPattern(
        "token_assignment",
        re.compile(
            r"(?i)(?P<prefix>(?:token|access_token|api[_-]?key)[\"'\s]*[=:]\s*[\"']?)"
            r"(?P<secret>[A-Za-z0-9._~+/=-]{12,})"
        ),
        "token=[REDACTED]",
        "prefix",
    ),
    SecretPattern("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "hf_[REDACTED]"),
    SecretPattern("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"), "sk-[REDACTED]"),
    SecretPattern(
        "github_token",
        re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "github_[REDACTED]",
    ),
    SecretPattern("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AKIA[REDACTED]"),
    SecretPattern("long_hex", re.compile(r"(?<![A-Fa-f0-9])[A-Fa-f0-9]{64,}(?![A-Fa-f0-9])"), REDACTED),
    SecretPattern(
        "long_base64",
        re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{80,}={0,2}(?![A-Za-z0-9+/_=-])"),
        REDACTED,
    ),
)


@dataclass(frozen=True)
class SourceFile:
    path: Path
    relative: str
    size: int
    suffixes: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(source: Path) -> tuple[list[SourceFile], list[str]]:
    """List regular files, including dotfiles, without following or admitting symlinks."""
    files: list[SourceFile] = []
    symlinks: list[str] = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source).as_posix()
        if path.is_symlink():
            symlinks.append(relative)
        elif path.is_file():
            files.append(
                SourceFile(
                    path=path,
                    relative=relative,
                    size=path.stat().st_size,
                    suffixes="".join(path.suffixes) or "<none>",
                )
            )
    return files, symlinks


def scan_text(text: str) -> Counter[str]:
    """Count detector hits in one text. Counts are independent, so overlapping kinds can both count."""
    return Counter({pattern.name: len(pattern.regex.findall(text)) for pattern in SECRET_PATTERNS})


def redact_text(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.substitute(text)
    return text


def decode_bytes(data: bytes) -> str:
    """Decode arbitrary bytes while preserving them byte-for-byte if no replacement touches a region."""
    return data.decode("utf-8", errors="surrogateescape")


def encode_text(text: str) -> bytes:
    return text.encode("utf-8", errors="surrogateescape")


def scan_path_segments(path_text: str) -> Counter[str]:
    """Count detector hits in each segment of a relative or absolute path, so names cannot carry secrets."""
    counts: Counter[str] = Counter()
    for segment in path_text.replace("\\", "/").split("/"):
        counts.update(scan_text(segment))
    return counts


def require_clean_path(path_text: str, what: str) -> None:
    """Refuse a file or directory name that matches a secret pattern. Only the redacted form is ever shown."""
    hits = scan_path_segments(path_text)
    if any(hits.values()):
        kinds = ",".join(sorted(kind for kind, count in hits.items() if count))
        raise ValueError(f"{what} {redact_text(path_text)} matches secret pattern(s) {kinds}; refusing to package")


def scan_manifest_strings(manifest: dict[str, Any]) -> Counter[str]:
    """Rescan every string in the manifest before it is written, except sha256 digests (hex hashes, not secrets)."""
    totals: Counter[str] = Counter()

    def walk(value: Any, key: str | None = None) -> None:
        if isinstance(value, str):
            if key == "sha256":
                return
            totals.update(scan_path_segments(value))
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for inner_key, item in value.items():
                walk(item, str(inner_key))

    walk(manifest)
    return totals


def scan_files(files: list[SourceFile]) -> tuple[Counter[str], dict[str, list[str]]]:
    totals: Counter[str] = Counter()
    by_kind: dict[str, list[str]] = defaultdict(list)
    for item in files:
        counts = scan_text(decode_bytes(item.path.read_bytes()))
        totals.update(counts)
        for kind, count in counts.items():
            if count:
                by_kind[kind].append(item.relative)
    return totals, {kind: sorted(set(paths)) for kind, paths in by_kind.items()}


def scan_report(totals: Counter[str], by_kind: dict[str, list[str]]) -> dict[str, Any]:
    """Statistics safe to print: no matched value and no surrounding session text."""
    patterns = {pattern.name: pattern for pattern in SECRET_PATTERNS}
    return {
        kind: {
            "hits": totals.get(kind, 0),
            "files": by_kind.get(kind, []),
            "redacted_sample": patterns[kind].sample,
        }
        for kind in sorted(patterns)
    }


def redact_json_value(value: Any) -> Any:
    """Redact every string and object key after JSON decoding, so escape sequences cannot be cut in half."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_json_value(item) for item in value]
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            key_text = str(key)
            if isinstance(item, str) and SENSITIVE_ASSIGNMENT_KEY_RE.fullmatch(key_text.strip()):
                item = REDACTED
            else:
                item = redact_json_value(item)
            redacted[redact_text(key_text)] = item
        return redacted
    return value


def redact_structured(text: str, path: Path) -> str | None:
    """Return canonical redacted JSON/JSONL, or None for a file that is not structured by suffix."""
    suffixes = "".join(path.suffixes)
    if suffixes.endswith(".jsonl"):
        rows = text.split("\n")
        trailing_newline = text.endswith("\n")
        if trailing_newline:
            rows.pop()
        lines = []
        for line_number, line in enumerate(rows, 1):
            if not line.strip():
                lines.append(line)
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {line_number} is not parseable JSONL before redaction") from error
            lines.append(json.dumps(redact_json_value(value), ensure_ascii=False, separators=(",", ":")))
        return "\n".join(lines) + ("\n" if trailing_newline else "")
    if suffixes.endswith(".json"):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not parseable JSON before redaction") from error
        return json.dumps(redact_json_value(value), ensure_ascii=False, indent=2) + "\n"
    return None


def validate_structured(path: Path, text: str) -> None:
    """Require .json and .jsonl files to remain parseable after redaction; errors carry no file content."""
    suffixes = "".join(path.suffixes)
    if suffixes.endswith(".jsonl"):
        for line_number, line in enumerate(text.split("\n"), 1):
            if line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path} line {line_number} is not parseable JSONL after redaction") from error
    elif suffixes.endswith(".json"):
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not parseable JSON after redaction") from error


def require_empty_output(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory {output} exists and is not empty")
    output.mkdir(parents=True, exist_ok=True)


def copy_redacted(files: list[SourceFile], staging: Path) -> tuple[Counter[str], dict[str, list[str]], list[str]]:
    """Write redacted copies under staging/trajectories and validate structured session files."""
    root = staging / "trajectories"
    totals: Counter[str] = Counter()
    by_kind: dict[str, list[str]] = defaultdict(list)
    validated: list[str] = []
    for item in files:
        original = item.path.read_bytes()
        text = decode_bytes(original)
        counts = scan_text(text)
        totals.update(counts)
        for kind, count in counts.items():
            if count:
                by_kind[kind].append(item.relative)
        redacted = redact_structured(text, item.path)
        if redacted is None:
            redacted = redact_text(text)
        destination = root / item.relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(encode_text(redacted))
        shutil.copymode(item.path, destination, follow_symlinks=False)
        suffixes = item.suffixes
        if suffixes.endswith((".json", ".jsonl")):
            validate_structured(destination, redacted)
            validated.append(item.relative)
    return totals, {kind: sorted(set(paths)) for kind, paths in by_kind.items()}, sorted(validated)


def create_archive(staging: Path, archive: Path) -> None:
    """Write a deterministic gzip tar whose top-level member is trajectories/.

    Entries are sorted by archive name and written from explicit TarInfo objects, so filesystem ordering, file
    ownership, permission bits, mtimes and tar implementations cannot leak run-dependent metadata into the archive.
    """
    root = staging / "trajectories"
    entries = [("trajectories", root)]
    entries.extend(
        sorted([((Path("trajectories") / path.relative_to(root)).as_posix(), path) for path in root.rglob("*")])
    )
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for arcname, path in entries:
            info = tarfile.TarInfo(arcname)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if path.is_dir():
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                info.size = 0
                tar.addfile(info)
            elif path.is_file():
                info.type = tarfile.REGTYPE
                info.mode = 0o644
                info.size = path.stat().st_size
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                raise ValueError(f"staging member {path} is neither a regular file nor a directory")


def archive_members(archive: Path) -> list[dict[str, Any]]:
    members = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            entry = {
                "name": member.name,
                "size": member.size,
                "type": "file" if member.isfile() else member.type.decode(),
            }
            if member.isfile():
                digest = hashlib.sha256()
                handle = tar.extractfile(member)
                if handle is not None:
                    for chunk in iter(lambda read=handle.read: read(1024 * 1024), b""):
                        digest.update(chunk)
                entry["sha256"] = digest.hexdigest()
            members.append(entry)
    return members


def extract_archive(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(destination, filter="data")


def extension_stats(files: list[SourceFile]) -> dict[str, dict[str, int]]:
    grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0})
    for item in files:
        grouped[item.suffixes]["count"] += 1
        grouped[item.suffixes]["bytes"] += item.size
    return dict(sorted(grouped.items()))


def external_scan(path: Path) -> dict[str, Any]:
    """Use a preinstalled trufflehog when present. Never copy its raw output into the manifest.

    Three statuses: ``ran`` (exit code 0 with parseable JSON-lines output), ``unavailable`` (no executable on
    PATH) and ``failed`` (timeout, nonzero exit or unparseable output). A failure means the scan did not happen,
    so it must never read as a pass.
    """
    executable = shutil.which("trufflehog")
    if executable is None:
        return {
            "status": "unavailable",
            "reason": "no preinstalled trufflehog executable; uvx was not used because it may download a package",
        }
    try:
        completed = subprocess.run(
            [executable, "filesystem", str(path), "--json", "--no-update"],
            check=False,
            capture_output=True,
            text=True,
            timeout=EXTERNAL_SCAN_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": f"trufflehog timed out after {EXTERNAL_SCAN_TIMEOUT} seconds"}
    except OSError as error:
        return {"status": "failed", "reason": f"trufflehog did not run: {type(error).__name__}"}
    if completed.returncode:
        return {
            "status": "failed",
            "reason": f"trufflehog exited with code {completed.returncode}; stderr was captured and intentionally not copied",
            "exit_code": completed.returncode,
        }
    findings = 0
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError:
            return {"status": "failed", "reason": "trufflehog output was not parseable as JSON lines", "exit_code": 0}
        findings += 1
    return {"status": "ran", "findings": findings, "exit_code": 0}


def external_scan_ok(scan: dict[str, Any]) -> bool:
    """Whether the external scan result may count toward a zero exit code.

    ``unavailable`` is non-fatal by default, but setting TRAJ_PACK_REQUIRE_EXTERNAL_SCAN=1 makes it fatal, for
    the final pre-submission packaging run.
    """
    status = scan["status"]
    if status == "ran":
        return scan.get("findings", 0) == 0
    if status == "unavailable":
        return os.environ.get(REQUIRE_EXTERNAL_SCAN_ENV) != "1"
    return False


def write_lines(lines: list[str]) -> None:
    sys.stdout.write("\n".join(lines) + "\n")


def pack_trajectories(source: Path, output: Path) -> dict[str, Any]:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise ValueError(f"source directory {source} does not exist")
    require_clean_path(str(output), "output path")
    require_empty_output(output)
    files, symlinks = inventory(source)
    if not files:
        raise ValueError(f"source directory {source} has no regular files")
    for item in files:
        require_clean_path(item.relative, "file name")
    for symlink in symlinks:
        require_clean_path(symlink, "symlink name")

    staging = output / "staging"
    initial_totals, initial_by_kind, validated = copy_redacted(files, staging)
    external = external_scan(staging / "trajectories")
    archive = output / "trajectories.tar.gz"
    create_archive(staging, archive)
    members = archive_members(archive)
    for member in members:
        require_clean_path(member["name"], "archive member name")
    verify = output / "verify"
    extract_archive(archive, verify)
    verify_files, verify_symlinks = inventory(verify / "trajectories")
    verify_totals, verify_by_kind = scan_files(verify_files)

    manifest = {
        "source": {
            "file_count": len(files),
            "bytes": sum(item.size for item in files),
            "extensions": extension_stats(files),
        },
        "skipped_symlinks": symlinks,
        "initial_scan": scan_report(initial_totals, initial_by_kind),
        "structured_files_validated": validated,
        "external_scan": external,
        "archive": {
            "path": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": sha256_path(archive),
            "members": members,
        },
        "verification": {
            "file_count": len(verify_files),
            "symlinks": verify_symlinks,
            "scan": scan_report(verify_totals, verify_by_kind),
            "total_hits": sum(verify_totals.values()),
        },
    }
    manifest_hits = scan_manifest_strings(manifest)
    if any(manifest_hits.values()):
        kinds = ",".join(sorted(kind for kind, count in manifest_hits.items() if count))
        raise ValueError(f"manifest text matches secret pattern(s) {kinds}; refusing to write it")
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="redact and package one agent session directory")
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = pack_trajectories(args.source, args.out)
    except (OSError, ValueError, tarfile.TarError) as error:
        sys.stderr.write(f"traj_pack: {error}\n")
        return 2
    initial_hits = sum(section["hits"] for section in manifest["initial_scan"].values())
    verify_hits = manifest["verification"]["total_hits"]
    write_lines(
        [
            f"files {manifest['source']['file_count']}; source bytes {manifest['source']['bytes']}",
            f"initial detector hits {initial_hits}; verification hits {verify_hits}",
            f"archive bytes {manifest['archive']['bytes']}; sha256 {manifest['archive']['sha256']}",
            f"external scanner: {manifest['external_scan']['status']}",
            f"manifest {args.out.resolve() / 'manifest.json'}",
        ]
    )
    return 0 if verify_hits == 0 and external_scan_ok(manifest["external_scan"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
