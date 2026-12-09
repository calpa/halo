#!/usr/bin/env python3
"""在 vLLM 的映像檔裡跑的探針（要一台已經起好的 vLLM，帶釘住的模板、--return-tokens-as-token-ids）。

    python3 evidencego/vllm_raw_probe.py --reference e2-t0-20261209.jsonl --base http://127.0.0.1:8000 --model <名字> \\
        --model-dir <模型> --repo /work --out /tmp/vllm-turns.json

對參考軌跡最前面的幾列，每一個 assistant 回合都做三件事：
1. 用釘住的模板渲染那一回合以前的對話，跟 vLLM 要貪心的原始文字（沒有經過工具呼叫剖析的那一段）跟每一個位置的前五名。
2. 同一段對話用 vLLM 的 /tokenize 切，跟 transformers 這邊渲染再切的 token id 比。
3. 原始文字過 vLLM 的 Hermes 剖析器跟我們的（evidencego.serve_transformers），比工具呼叫跟內文。
結果寫進 --out，也印成一行（gzip 再 base64），因為 bucket 的同步不保證、log 平台會留。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def call(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:  # 把伺服器說的原因印出來，才看得出是哪個欄位它不收
        raise SystemExit(f"{url} 回 {error.code}：{error.read().decode('utf-8', 'replace')[:600]}") from None


def tokenize(base: str, model: str, prefix: list, tools, template: str):
    """/tokenize 的三種送法，回傳（token id, 用第幾種, 失敗的原因）。伺服器是用釘住的模板起的，不帶 chat_template 也一樣。"""
    payloads = [
        {"model": model, "messages": prefix, "tools": tools, "add_generation_prompt": True, "chat_template": template},
        {"model": model, "messages": prefix, "tools": tools, "add_generation_prompt": True},
        {"model": model, "messages": prefix, "add_generation_prompt": True},
    ]
    last = None
    for index, payload in enumerate(payloads):
        try:
            tokens = call(f"{base}/tokenize", payload)["tokens"]
            return [token_id(token) if isinstance(token, str) else token for token in tokens], index, None
        except SystemExit as error:
            last = str(error)
    return None, None, last


def token_id(token: str) -> int:
    return int(token.split(":")[-1]) if token.startswith("token_id:") else -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="請求的時候用的模型名")
    parser.add_argument("--model-dir", required=True, help="tokenizer 跟剖析器載哪一個目錄")
    parser.add_argument("--repo", required=True, help="repo 的根目錄（import evidencego）")
    parser.add_argument("--template", required=True)
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out", default="/tmp/vllm-turns.json")
    args = parser.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415

    sys.path.insert(0, args.repo)
    from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser  # noqa: PLC0415

    from evidencego import serve_transformers  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    hermes = Hermes2ProToolParser(tokenizer)
    template = Path(args.template).read_text(encoding="utf-8")

    lines = [json.loads(line) for line in Path(args.reference).read_text(encoding="utf-8").splitlines()]
    meta, episodes = lines[0], sorted(lines[1:], key=lambda row: row.get("index", 0))[: args.rows]
    tools = meta.get("tools")
    turns = []
    for episode in episodes:
        messages = episode["messages"]
        for position, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prefix = messages[:position]
            prompt = tokenizer.apply_chat_template(
                prefix, tools=tools, add_generation_prompt=True, chat_template=template, tokenize=False
            )
            ours_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            theirs, variant, trouble = tokenize(args.base, args.model, prefix, tools, template)
            done = call(
                f"{args.base}/v1/completions",
                {
                    "model": args.model,
                    "prompt": prompt,
                    "max_tokens": args.max_tokens,
                    "temperature": 0,
                    "logprobs": 5,
                },
            )["choices"][0]
            logprobs = done["logprobs"]
            text = done["text"]
            parsed = hermes.extract_tool_calls(text, None)
            theirs_calls = [(call_.function.name, call_.function.arguments) for call_ in parsed.tool_calls]
            ours = serve_transformers.completion(
                {"max_tokens": args.max_tokens}, text, [0] * len(logprobs["tokens"]), 0
            )
            ours_message = ours["choices"][0]["message"]
            ours_calls = [
                (call_["function"]["name"], call_["function"]["arguments"])
                for call_ in ours_message["tool_calls"] or []
            ]
            turns.append(
                {
                    "id": episode["id"],
                    "turn": sum(1 for earlier in prefix if earlier["role"] == "assistant") + 1,
                    "prompt": prompt,  # 渲染好的提示：transformers 那邊用同一個字串
                    "prompt_tokens": len(ours_ids),
                    "template_same": None if theirs is None else ours_ids == theirs,
                    "template_variant": variant,
                    "parse_same": (parsed.content, theirs_calls) == (ours_message["content"], ours_calls),
                    "hermes": [parsed.content, theirs_calls],
                    "ours": [ours_message["content"], ours_calls],
                    "finish": done["finish_reason"],
                    "tokens": [token_id(token) for token in logprobs["tokens"]],
                    "text": text,
                    "top": [
                        [(token_id(token), logprob) for token, logprob in slot.items()]
                        for slot in logprobs["top_logprobs"]
                    ],
                }
            )
            same = turns[-1]["template_same"]
            print(
                f"  {episode['id']} 第 {turns[-1]['turn']} 回合：範本 {'同' if same else '不同' if same is False else '沒比成'}"
                f"（/tokenize 第 {variant} 種）、剖析 {'同' if turns[-1]['parse_same'] else '不同'}、{len(turns[-1]['tokens'])} 個 token",
                flush=True,
            )
            if trouble:
                print(f"      /tokenize 失敗：{trouble[:500]}", flush=True)

    payload = json.dumps(turns, ensure_ascii=False)
    Path(args.out).write_text(payload, encoding="utf-8")
    summary = {
        "turns": len(turns),
        "template_same": sum(1 for turn in turns if turn["template_same"]),
        "template_untested": sum(1 for turn in turns if turn["template_same"] is None),
        "parse_same": sum(1 for turn in turns if turn["parse_same"]),
        "tool_calls": sum(len(turn["hermes"][1]) for turn in turns),
        "with_tool_call_text": sum(1 for turn in turns if "<tool_call>" in turn["text"]),
    }
    print("PROBE-SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    print("PROBE-DATA " + base64.b64encode(gzip.compress(payload.encode("utf-8"), 9)).decode("ascii"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
