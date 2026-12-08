"""專家軌跡轉 Halo SFT 的對話格式（規格第 6 節 (c)）。

    python -m evidencego.expert_to_sft evidencego_data/train.jsonl --out evidencego_data/sft.jsonl
    python -m evidencego.expert_to_sft evidencego_data/train.jsonl --out evidencego_data/sft.jsonl --max-length 4096 --tokenizer Qwen/Qwen3-4B-Instruct-2507

一列一個對話：`{"id", "family", "tools", "prompt"}`。`prompt` 是 Halo SFT 的對話欄（conversation_field 預設就是 prompt）：
system、user（任務加第一個觀察）、assistant（一句話加一個 tool_call）、tool（結果）…，最後一則是 finish 的 tool_call。
`tools` 是八個工具的 OpenAI schema（recipe 設 `tools_field: tools`）。

訊息的形狀照 Qwen 的 chat template（Halo 的 qwen3-native.jinja）能渲染的樣子：
assistant 帶 tool_calls（arguments 是 JSON 字串），tool 帶 tool_call_id 跟 name。
超過 max_length 的整列丟掉，不截斷。沒有 tokenizer 的時候用保守的估計（一個中文字算一個 token）。

專家軌跡裡只有模型看得到的東西：系統提示、任務、工具的結果，加上專家自己寫的一句話跟 summary。
`answer` 裡的 world、truth、rubric 從頭到尾不會進到任何一則訊息（evidencego_tests/ 有紅燈測試守著）。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

if __package__ in (None, ""):  # 直接用 python evidencego/expert_to_sft.py 執行的時候
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidencego import scenario
from evidencego.baselines import oracle_steps, play
from evidencego.env import SYSTEM_PROMPTS, TOOL_PARAMETER_SPECS, build_tool_registry
from evidencego.scenario import TOOLS

HAN_RE = re.compile(r"[\u3400-\u9fff]")
TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
    '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
)
REQUIRED = {
    name: {parameter.name for parameter in parameters if parameter.required}
    for name, _, parameters in TOOL_PARAMETER_SPECS
}


def tools_schema() -> list[dict[str, Any]]:
    """八個工具的 OpenAI schema，SFT 的一列帶在 tools 欄。"""
    return build_tool_registry(lambda name, **kwargs: "").to_openai_tools()


def conversation(run: dict[str, Any], system_prompt: str | None) -> list[dict[str, Any]]:
    """一局的對話：跟 Halo rollout 時模型看到的訊息一模一樣的順序，再加上專家每一輪的一句話。"""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": f"{run['prompt']}\n\n{run['start']}"})
    for index, turn in enumerate(run["turns"]):
        call_id = f"call_{index}"
        messages.append(
            {
                "role": "assistant",
                "content": scenario.spacing(turn["say"]),
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": turn["tool"], "arguments": json.dumps(turn["args"], ensure_ascii=False)},
                    }
                ],
            }
        )
        if turn["tool"] != "finish":  # finish 的結果不留：對話結束在 agent 自己的最後一個動作
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "name": turn["tool"], "content": turn["observation"]}
            )
    return messages


def conversation_is_valid(messages: list[dict[str, Any]]) -> bool:
    """Qwen 的 chat template 跟 Halo 的 SFT loader 吃得下的形狀：一問一答交替、每一個 tool_call 都有對應的結果、最後是 finish。"""
    if not messages or messages[0]["role"] not in ("system", "user"):
        return False
    after = {"system": ("system", "user"), "user": ("assistant",), "assistant": ("tool",), "tool": ("assistant",)}
    for index, message in enumerate(messages):
        role = message["role"]
        if index and role not in after[messages[index - 1]["role"]]:
            return False
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if len(calls) != 1:
                return False
            function = calls[0].get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "")
            except ValueError:
                return False
            name = function.get("name")
            if name not in TOOLS or not isinstance(arguments, dict) or not REQUIRED[name] <= set(arguments):
                return False
            if message.get("content") and not isinstance(message["content"], str):
                return False
        elif role == "tool":
            call = messages[index - 1]["tool_calls"][0]
            if not isinstance(message.get("content"), str) or (message.get("tool_call_id"), message.get("name")) != (
                call["id"],
                call["function"]["name"],
            ):
                return False
        elif role in ("system", "user"):
            if not isinstance(message.get("content"), str):
                return False
        else:
            return False
    last = messages[-1]
    return last["role"] == "assistant" and last["tool_calls"][0]["function"]["name"] == "finish"


def render_qwen3(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | tuple[dict[str, Any], ...] = ()) -> str:
    """照 Halo 的 qwen3-native.jinja 渲染這裡會出現的訊息形狀，用來估 token 數（不是給訓練用）。"""
    rendered: list[str] = []
    last_query = max((index for index, message in enumerate(messages) if message["role"] == "user"), default=0)
    for index, message in enumerate(messages):
        role, content = message["role"], message.get("content") or ""
        if role == "system":
            rendered.append("<|im_start|>system\n" + content + ("\n\n" if tools else "<|im_end|>\n"))
            if tools:
                rendered.append(
                    TOOLS_HEADER
                    + "".join(f"\n{json.dumps(tool, ensure_ascii=False)}" for tool in tools)
                    + TOOLS_FOOTER
                )
        elif role == "user":
            rendered.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            head = (
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                if index > last_query and index == len(messages) - 1
                else "<|im_start|>assistant\n"
            )
            body = content
            for position, call in enumerate(message.get("tool_calls") or ()):
                body += "\n" if (position == 0 and content) or position else ""
                body += (
                    '<tool_call>\n{"name": "'
                    + call["function"]["name"]
                    + '", "arguments": '
                    + call["function"]["arguments"]
                    + "}\n</tool_call>"
                )
            rendered.append(head + body.lstrip("\n") + "<|im_end|>\n")
        elif role == "tool":
            if messages[index - 1]["role"] != "tool":
                rendered.append("<|im_start|>user")
            rendered.append(f"\n<tool_response>\n{content}\n</tool_response>")
            if index == len(messages) - 1 or messages[index + 1]["role"] != "tool":
                rendered.append("<|im_end|>\n")
    return "".join(rendered)


def estimate_tokens(text: str) -> int:
    """保守的估計：一個中文字算一個 token，其他每三個字算一個。只會高估，不會低估。"""
    han = len(HAN_RE.findall(text))
    return han + (len(text) - han + 2) // 3


def estimate_length(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> int:
    return estimate_tokens(render_qwen3(messages, tools))


def tokenizer_length(model: str) -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], int]:
    """用真正的 tokenizer 數（要裝 transformers）；數的時候帶著 tools，跟訓練時渲染的一樣。"""
    from transformers import AutoTokenizer  # noqa: PLC0415  # 延後 import：transformers 是選用的依賴，沒有裝也跑得動

    load = AutoTokenizer.from_pretrained(model)

    def count(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
        return len(load.apply_chat_template(messages, tools=list(tools) or None, tokenize=True, return_dict=False))

    return count


def sft_rows(
    rows: list[dict[str, Any]],
    seed: int,
    max_length: int = 4096,
    system_prompt: str | None = SYSTEM_PROMPTS["base"],
    k: int = 1,
    length: Callable[[list[dict[str, Any]], list[dict[str, Any]]], int] = estimate_length,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """每一列產生 k 個專家對話（查證順序不同），超過 max_length 的整列丟掉。"""
    tools = tools_schema()
    output: list[dict[str, Any]] = []
    lengths: list[int] = []
    dropped = unfinished = 0
    for row in rows:
        for copy in range(k):
            run = play(row, oracle_steps(row, random.Random(f"{seed}:{row['id']}:{copy}")))
            if not run["finished"]:
                unfinished += 1
                continue
            messages = conversation(run, system_prompt)
            tokens = length(messages, tools)
            if tokens > max_length:
                dropped += 1
                continue
            lengths.append(tokens)
            output.append(
                {
                    "id": f"{row['id']}-{copy}" if k > 1 else row["id"],
                    "family": row["family"],
                    "tools": tools,
                    "prompt": messages,
                }
            )
    stats = {
        "rows_in": len(rows),
        "rows_out": len(output),
        "dropped_length": dropped,
        "unfinished": unfinished,
        "tokens_min": min(lengths, default=0),
        "tokens_median": median(lengths) if lengths else 0,
        "tokens_max": max(lengths, default=0),
        "max_length": max_length,
        "system_prompt": "none"
        if system_prompt is None
        else next((name for name, text in SYSTEM_PROMPTS.items() if text == system_prompt), "custom"),
    }
    return output, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="專家軌跡轉 Halo SFT 的對話格式")
    parser.add_argument("data", help="任務列的 jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0, help="查證順序的亂數種子")
    parser.add_argument("--k", type=int, default=1, help="每一列產生幾個對話")
    parser.add_argument("--max-length", type=int, default=4096, help="超過的整列丟掉，不截斷")
    parser.add_argument("--system-prompt", choices=[*SYSTEM_PROMPTS, "none"], default="base")
    parser.add_argument("--tokenizer", help="用這個模型的 tokenizer 數 token（要裝 transformers）；不給就用保守估計")
    parser.add_argument("--limit", type=int, default=0, help="最多處理幾列；0 是全部")
    args = parser.parse_args(argv)
    rows = list(scenario.iter_rows(args.data))
    if args.limit:
        rows = rows[: args.limit]
    length = tokenizer_length(args.tokenizer) if args.tokenizer else estimate_length
    output, stats = sft_rows(rows, args.seed, args.max_length, SYSTEM_PROMPTS.get(args.system_prompt), args.k, length)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scenario.write_rows(args.out, output)
    sys.stdout.write(json.dumps(stats, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
