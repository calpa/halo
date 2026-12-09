"""釘住的對話模板：sha256、訓練文字跟評測生成提示逐位元組一致、render_qwen3 對黃金檔。

WP17 的根因修正：native 模板讓每列訓練文字的最後一輪（finish）多一個空 think 區塊，
評測時生成提示卻永遠是裸首，模型學到的 finish 以那個區塊為條件。這裡鎖死：
訓練文字裡每一則 assistant 的開頭都要等於評測時的生成提示開頭。
"""

import hashlib
import json
from pathlib import Path

import pytest

from evidencego import generate
from evidencego.chat_template import (
    PINNED_CHAT_TEMPLATE,
    PINNED_CHAT_TEMPLATE_SHA256,
    pinned_chat_template_text,
)
from evidencego.expert_to_sft import render_qwen3, sft_rows

FIXTURES = Path(__file__).parent / "fixtures"
ASSISTANT_OPEN = "<|im_start|>assistant\n"


def small_sft_rows():
    """現場產生 20 列訓練對話（跟 conftest 的 pool 同樣的 deterministic 產生器）。"""
    rows = generate.generate("train", 20, 20261207)
    output, _stats = sft_rows(rows, seed=20261207)
    return output


def test_pinned_template_sha256():
    digest = hashlib.sha256(PINNED_CHAT_TEMPLATE.read_bytes()).hexdigest()
    assert digest == PINNED_CHAT_TEMPLATE_SHA256


def test_pinned_template_constant_is_used():
    """模組裡的 sha256 常數跟實際檔案一致（改檔沒改常數會紅，反之亦然）。"""
    assert PINNED_CHAT_TEMPLATE.read_text(encoding="utf-8") == pinned_chat_template_text()


def test_generation_prompt_line_is_bare_assistant_open():
    """模板在 add_generation_prompt 時只補裸的 <|im_start|>assistant\\n，沒有 think 區塊。"""
    source = pinned_chat_template_text()
    assert "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n{%- endif %}" in source
    assert "think" not in source


def test_every_assistant_turn_opens_like_the_eval_generation_prompt():
    """訓練文字裡每一則 assistant（不只最後一輪）的開頭都等於裸生成提示；全文無 <think>。"""
    rows = small_sft_rows()
    assert rows, "small_sft_rows 產不出任何一列"
    checked = 0
    for row in rows:
        text = render_qwen3(row["prompt"], row["tools"])
        assert "<think>" not in text
        assert "</think>" not in text
        pos = 0
        while True:
            pos = text.find("<|im_start|>assistant", pos)
            if pos == -1:
                break
            opening = text[pos : pos + len(ASSISTANT_OPEN)]
            assert opening == ASSISTANT_OPEN, f"第 {pos} 字附近的 assistant 開頭是 {opening!r}"
            checked += 1
            pos += len(ASSISTANT_OPEN)
    assert checked >= len(rows), "每一列至少有一則 assistant"


def test_render_qwen3_matches_golden_byte_for_byte():
    fixture = json.loads((FIXTURES / "chat_render_input.json").read_text(encoding="utf-8"))
    golden = (FIXTURES / "chat_render_golden.txt").read_text(encoding="utf-8")
    assert render_qwen3(fixture["messages"], fixture["tools"]) == golden


def test_render_qwen3_matches_template_engine():
    """環境有 jinja2 時，直接用模板渲染對一遍。

    tojson 要照 transformers 的習慣（ensure_ascii=False、保留插入順序）：
    訓練跟 vLLM 走的都是 transformers 的模板引擎，不是 jinja2 的預設 tojson
    （後者會 sort_keys 加 \\uXXXX 跳脫，產出跟訓練實際不同的位元組）。
    """
    jinja2 = pytest.importorskip("jinja2")

    def tojson(value):
        return json.dumps(value, ensure_ascii=False)

    env = jinja2.Environment()
    env.filters["tojson"] = tojson
    template = env.from_string(pinned_chat_template_text())
    fixture = json.loads((FIXTURES / "chat_render_input.json").read_text(encoding="utf-8"))
    rendered = template.render(messages=fixture["messages"], tools=fixture["tools"], add_generation_prompt=False)
    assert rendered == render_qwen3(fixture["messages"], fixture["tools"])
