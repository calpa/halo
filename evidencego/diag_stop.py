#!/usr/bin/env python
"""診斷：第一輪停不停得下來。同一批列各生兩次：

``chat``
    評測的方式：``chat.completions`` 帶 tools，server 用自己的模板。
``sft``
    SFT 訓練時的模板：Halo 的 jinja 把對話渲染成純文字，``completions`` 生成，遇到 ``<|im_end|>`` 停。

每一輪記 ``finish_reason``、生成的原始文字、``<|im_end|>`` 跟 ``<tool_call>`` 標籤各出現幾次、server 有沒有把它
剖析成工具呼叫。讀的是一份軌跡檔：第一行是 meta（``system_prompt``、``tools``），之後每局一筆，取每局前兩則
訊息（system、user）當第一輪的輸入。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


def _tags(text: str) -> dict[str, int]:
    return {
        "im_end": text.count("<|im_end|>"),
        "im_start": text.count("<|im_start|>"),
        "tool_call_open": text.count("<tool_call>"),
        "tool_call_close": text.count("</tool_call>"),
    }


def _tool_names(tool_calls: list[Any] | None) -> list[str]:
    return [tc.function.name for tc in (tool_calls or [])]


def _record(row: dict[str, Any], mode: str, started: float, **fields: Any) -> dict[str, Any]:
    rec = {"id": row["id"], "family": row.get("group"), "mode": mode, "elapsed_s": round(time.monotonic() - started, 2), **fields}
    return rec


def _run(client: OpenAI, args: argparse.Namespace, row: dict[str, Any], meta: dict[str, Any], renderer: Any) -> list[dict[str, Any]]:
    msgs = row["messages"][:2]
    if [m["role"] for m in msgs] != ["system", "user"]:
        raise ValueError(f"{row['id']} 的前兩則訊息不是 system、user")
    recs: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        chat = client.chat.completions.create(
            model=args.model,
            messages=msgs,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=0.95,
            tools=meta["tools"],
        )
        choice = chat.choices[0]
        content = choice.message.content or ""
        recs.append(
            _record(
                row,
                "chat",
                started,
                finish_reason=choice.finish_reason,
                completion_tokens=chat.usage.completion_tokens if chat.usage else None,
                content=content,
                tool_names=_tool_names(choice.message.tool_calls),
                **_tags(content),
            )
        )
    except Exception as e:  # 診斷要把失敗也記下來
        recs.append(_record(row, "chat", started, error=f"{type(e).__name__}: {e}"[:400]))
    if renderer is not None:
        started = time.monotonic()
        try:
            prompt = renderer(msgs, meta["tools"])
            completion = client.completions.create(
                model=args.model, prompt=prompt, max_tokens=args.max_tokens, temperature=args.temperature, top_p=0.95, stop=["<|im_end|>"]
            )
            choice = completion.choices[0]
            text = choice.text or ""
            recs.append(
                _record(
                    row,
                    "sft",
                    started,
                    finish_reason=choice.finish_reason,
                    completion_tokens=completion.usage.completion_tokens if completion.usage else None,
                    content=text,
                    tool_names=[],
                    **_tags(text),
                )
            )
            if not recs[-1].get("prompt_sample"):
                recs[-1]["prompt_sample"] = prompt[-600:]
        except Exception as e:
            recs.append(_record(row, "sft", started, error=f"{type(e).__name__}: {e}"[:400]))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base_url", required=True, help="例：http://vllm:8000/v1")
    ap.add_argument("--model", required=True, help="server 上的模型名")
    ap.add_argument("--trajectories", required=True, help="軌跡檔（第一行 meta，之後每局一筆）")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tokenizer", default=None, help="給了就跟 --template 一起多做 sft 那一種")
    ap.add_argument("--template", default=None, help="Halo 的 jinja 模板檔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=float, default=1200.0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.trajectories, encoding="utf-8")]
    meta, episodes = rows[0], rows[1:]
    renderer = None
    if args.tokenizer and args.template:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        template = open(args.template, encoding="utf-8").read()

        def renderer(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
            return tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True, chat_template=template
            )

    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout, max_retries=0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for row in episodes[: args.n]:
        records.extend(_run(client, args, row, meta, renderer))
        print(f"[diag] {args.tag} {row['id']} 完成（累計 {len(records)} 筆）", flush=True)

    with open(out / f"{args.tag}.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out / f"{args.tag}-readable.txt", "w", encoding="utf-8") as fh:
        for rec in records:
            body = rec.get("content") or rec.get("error") or ""
            fh.write(
                f"=== {rec['id']} ({rec['family']}) mode={rec['mode']} finish={rec.get('finish_reason')} "
                f"tokens={rec.get('completion_tokens')} tools={rec.get('tool_names')} "
                f"im_end={rec.get('im_end')} im_start={rec.get('im_start')} "
                f"<tool_call>={rec.get('tool_call_open')} </tool_call>={rec.get('tool_call_close')} "
                f"{rec['elapsed_s']}s\n{body}\n\n"
            )
    summary = {}
    for mode in ("chat", "sft"):
        sel = [r for r in records if r["mode"] == mode]
        if sel:
            summary[mode] = {
                "n": len(sel),
                "stop": sum(1 for r in sel if r.get("finish_reason") == "stop"),
                "length": sum(1 for r in sel if r.get("finish_reason") == "length"),
                "error": sum(1 for r in sel if r.get("error")),
                "parsed_as_tool_call": sum(1 for r in sel if r.get("tool_names")),
                "with_im_start": sum(1 for r in sel if r.get("im_start")),
            }
    with open(out / f"{args.tag}-summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"[diag] {args.tag} 彙整：{json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
