"""測試集不進 git：evidencego_data/ 底下不能有被追蹤的 jsonl（歷史改寫以後的閘門）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tracked_jsonl() -> list[str]:
    """回被 git 追蹤、放在 evidencego_data/ 底下的 jsonl；不是 git 工作樹的時候回空的。"""
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--", "evidencego_data"], capture_output=True, text=True
    )
    if listed.returncode != 0:
        return []
    return [line for line in listed.stdout.splitlines() if line.endswith(".jsonl")]


def test_eval_dataset_is_not_tracked() -> None:
    assert tracked_jsonl() == [], f"evidencego_data/ 底下有被追蹤的 jsonl：{tracked_jsonl()}；測試集不進 git"
