"""測試共用的 fixture：現場產生的小批資料，跟 repo 裡已經產生好的 evidencego_data/*.jsonl。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from evidencego import eval_data, evaluate, generate, scenario

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidencego_data"
# 跟 evidencego_data/manifest.json 一致的 seed
TRAIN_SEED, TEST_SEED = 20261207, 20261208
# 常常不小心打成簡體的字（守門用，不是完整的表）
SIMPLIFIED_GUARD = set(
    "\u4e1c\u4e2a\u4e3a\u4e48\u4e50\u4e60\u4e66\u4e70\u4eec\u4f53\u5173\u52a1\u534e\u5355\u5356\u536b\u5385\u53d1\u53d8\u5417\u542c\u5458\u56e2\u56ed\u56fe\u5706\u5904\u5b9e\u5ba1\u5bf9\u5e10\u5e7f\u5e94\u5f00\u5f55\u6237\u6267\u62a5\u636e\u65f6\u673a\u6743\u6765\u6837\u6ca1\u73b0\u786e\u79cd\u7b7e\u7ea7\u7ecf\u7edc\u7edf\u7f51\u8054\u8ba4\u8ba9\u8bb0\u8bbe\u8bc1\u8bc4\u8bc6\u8be5\u8bf4\u8bf7\u8d26\u8d2d\u8d44\u8f66\u8fc7\u8fd8\u8fd9\u94b1\u94c1\u94f6\u9500\u957f\u95e8\u95ee\u9669\u9898\u989d\u98de\u9a6c\u9c7c\u9e1f\u9f99"
)  # 本字寫成 \uXXXX：這個檔案自己不能有簡體字


def committed(split: str) -> list[dict]:
    """evidencego_data/<split>.jsonl；test 也接受 EVIDENCEGO_TEST_DATA 的外部檔。"""
    if split == "test":
        configured = bool(os.environ.get(eval_data.ENV_VAR))
        required = os.environ.get("EVIDENCEGO_TEST_DATA_REQUIRED") == "1"
        try:
            path = eval_data.resolve_test_data_path(ROOT)
        except FileNotFoundError as error:
            if configured or required:
                pytest.fail(str(error))
            pytest.skip(str(error))
        except ValueError as error:
            pytest.fail(str(error))
    else:
        path = DATA / f"{split}.jsonl"
        if not path.exists():
            pytest.skip(f"{path} 還沒有產生")
    return list(scenario.iter_rows(str(path)))


@pytest.fixture(scope="session")
def pool():
    """兩個 split 各 200 列，每一個（家族, 模板, 變體）都會出現。"""
    return generate.generate("train", 200, 11) + generate.generate("test", 200, 12)


@pytest.fixture(scope="session")
def train_rows():
    return committed("train")


@pytest.fixture(scope="session")
def test_rows():
    return committed("test")


@pytest.fixture(scope="session")
def manifest():
    path = DATA / "manifest.json"
    if not path.exists():
        pytest.skip(f"{path} 還沒有產生")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def baseline_runs(test_rows):
    """四個基線在整個測試集上的每一局。"""
    return evaluate.collect(test_rows)
