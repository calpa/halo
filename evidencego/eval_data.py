"""EvidenceGo 評測測試集的位置。

正式來源是 Hugging Face 的 `calpaliu/evidencego` 固定 revision；本地開發可用
`EVIDENCEGO_TEST_DATA` 指向 jsonl。為了今天的過渡期，repo 裡還有
`evidencego_data/test.jsonl` 時沿用它；兩邊都沒有就給出取得方式。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

HF_DATASET = "calpaliu/evidencego"
HF_REVISION = "ebaa943f5919f6d01e21a7de1c12df835133f686"
TEST_SHA256 = "817896827b083fd8329f6d3db1a8734e076deca0559d6b0ce67a1e237f105c89"
REBUILD_COMMAND = "python -m evidencego.generate --families all --n 300 --seed 20261208 --split test --out <路徑>"
ENV_VAR = "EVIDENCEGO_TEST_DATA"


def acquisition_instructions() -> str:
    return (
        f"請設 {ENV_VAR} 指向測試集 jsonl。正式來源是 Hugging Face dataset "
        f"{HF_DATASET} revision {HF_REVISION}（工作期間是私有 repo）；也可以用 `{REBUILD_COMMAND}` 重建，"
        f"sha256 應是 {TEST_SHA256}。"
    )


def validate_test_data_path(path: Path) -> Path:
    """測試集必須是一般檔案，而且 sha256 要跟固定 revision 的 test.jsonl 相同。"""
    if not path.is_file():
        raise ValueError(f"EvidenceGo 測試集不是一般檔案：{path}。{acquisition_instructions()}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TEST_SHA256:
        raise ValueError(
            f"EvidenceGo 測試集 sha256 不符：{path} 是 {digest}，應是 {TEST_SHA256}。{acquisition_instructions()}"
        )
    return path


def resolve_test_data_path(root: Path | None = None) -> Path:
    """回測試集 jsonl；`EVIDENCEGO_TEST_DATA` 優先，其次是過渡期的 repo 內檔。"""
    configured = os.environ.get(ENV_VAR)
    if configured:
        path = Path(configured).expanduser()
        if path.exists():
            return validate_test_data_path(path)
        raise FileNotFoundError(f"{ENV_VAR} 指向不存在的檔案：{path}。{acquisition_instructions()}")
    base = root if root is not None else Path(__file__).resolve().parents[1]
    committed = base / "evidencego_data" / "test.jsonl"
    if committed.exists():
        return validate_test_data_path(committed)
    raise FileNotFoundError(f"找不到 EvidenceGo 測試集。{acquisition_instructions()}")
