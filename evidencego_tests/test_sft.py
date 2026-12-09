"""SFT 的每一列是合法的對話格式、照 Qwen 的 chat template 渲染得出來、順序隨機但守依賴。"""

import json
import re

from evidencego import baselines, expert_to_sft, scenario
from evidencego.env import SYSTEM_PROMPTS
from evidencego.scenario import FAMILIES, TOOLS

ID = re.compile(r"\b(?:INV|CLM|VND|USR|CRF|ACC|APR|DOC)-\d+\b")


def training_rows(pool, count):
    """每一個（家族, split）各拿前 count 列：兩個模板、每一個變體都會出現。"""
    return [
        row
        for family in FAMILIES
        for split in ("train", "test")
        for row in [item for item in pool if item["family"] == family and item["split"] == split][:count]
    ]


def test_every_row_is_a_valid_conversation(pool):
    rows = training_rows(pool, 40)
    sft, stats = expert_to_sft.sft_rows(rows, seed=3)
    assert (stats["rows_out"], stats["dropped_length"], stats["unfinished"]) == (len(rows), 0, 0)
    for row in sft:
        assert list(row) == ["id", "family", "tools", "prompt"]
        assert [tool["function"]["name"] for tool in row["tools"]] == list(TOOLS)
        assert expert_to_sft.conversation_is_valid(row["prompt"]), row["id"]
        assert row["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPTS["base"]}
        for message in row["prompt"]:
            if message["role"] == "tool":
                json.loads(message["content"])  # 工具的結果都是合法的 JSON
        assert row["prompt"][-1]["tool_calls"][0]["function"]["name"] == "finish"


def test_long_rows_are_dropped_not_cut(pool):
    sft, stats = expert_to_sft.sft_rows(training_rows(pool, 3)[:5], seed=0, max_length=50)
    assert sft == [] and stats["dropped_length"] == 5


def test_order_is_shuffled_seeded_and_keeps_dependencies(pool):
    rows = training_rows(pool, 10)
    first, _ = expert_to_sft.sft_rows(rows, seed=1)
    again, _ = expert_to_sft.sft_rows(rows, seed=1)
    other, _ = expert_to_sft.sft_rows(rows, seed=2)
    assert first == again and first != other
    for row in first + other:
        known = set(ID.findall(row["prompt"][1]["content"]))
        for message in row["prompt"]:
            if message["role"] == "assistant":
                call = message["tool_calls"][0]["function"]
                if call["name"] == "approval":
                    # 專家只用它看過的單號：提示詞裡有，或是前面查詢的結果裡出現過
                    assert json.loads(call["arguments"])["request_id"] in known, row["id"]
            elif message["role"] == "tool":
                known |= set(ID.findall(message["content"]))
    twice, _ = expert_to_sft.sft_rows(rows[:6], seed=1, k=2)
    assert len(twice) == 12 and {row["id"].rsplit("-", 1)[1] for row in twice} == {"0", "1"}


def test_render_qwen3_renders_every_turn(pool):
    row = training_rows(pool, 1)[0]
    run = baselines.run_baseline("oracle", row, 0)
    tools = expert_to_sft.tools_schema()
    text = expert_to_sft.render_qwen3(expert_to_sft.conversation(run, SYSTEM_PROMPTS["base"]), tools)
    for piece in (
        "<|im_start|>system\n",
        "# Tools",
        '<tool_call>\n{"name": "',
        "<tool_response>\n",
        "<|im_end|>\n",
    ):
        assert piece in text, piece
    # WP19：釘住的 qwen3-instruct-2507 模板沒有 think 邏輯，任何 assistant 輪都不加空 think 區塊
    assert "<think>" not in text
    assert text.count('<tool_call>\n{"name": "') == len(run["turns"])
    assert text.count("<tool_response>\n") == len(run["turns"]) - 1  # finish 的結果不留
    bare = expert_to_sft.render_qwen3(expert_to_sft.conversation(run, None), ())
    assert "# Tools" not in bare and "<|im_start|>user\n" in bare
    assert expert_to_sft.estimate_tokens("中文 abc") == 4


def test_cli_writes_sft(tmp_path, pool):
    data, out = tmp_path / "train.jsonl", tmp_path / "sft.jsonl"
    scenario.write_rows(str(data), training_rows(pool, 5))
    assert expert_to_sft.main([str(data), "--out", str(out)]) == 0
    rows = list(scenario.iter_rows(str(out)))
    assert len(rows) == len(training_rows(pool, 5)) and all(
        expert_to_sft.conversation_is_valid(row["prompt"]) for row in rows
    )
