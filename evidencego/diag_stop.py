#!/usr/bin/env python
"""診斷：模型停不停得下來。同一批對話各生三次：

``chat``
    評測的方式：``chat.completions`` 帶 tools，server 用自己的模板、自己的預設。
``sft``
    SFT 訓練時的模板：Halo 的 jinja 把對話渲染成純文字，``completions`` 生成，遇到 ``<|im_end|>`` 停。
``sft_nothink``
    同上，但模板帶 ``enable_thinking=False``：生成提示變成 ``assistant`` 加一個空的 ``<think>`` 區塊，正好是
    qwen3-native 模板給 SFT 最後一則 assistant（finish 那一輪）寫的開頭。

每一筆記 ``finish_reason``、生成的原始文字、``<|im_end|>`` 跟 ``<tool_call>`` 標籤各出現幾次、server 有沒有把它
剖析成工具呼叫。讀的是一份軌跡檔：第一行是 meta（``system_prompt``、``tools``），之後每局一筆。

``--select first``
    每局的前兩則訊息（system、user），看第一輪。
``--select failing``
    只挑有 ``generation_error``、而且訊息停在 tool 的局：把存下來的對話原樣送回去，要下一輪，也就是評測時
    失敗的那一輪（溫度 0，所以會重現）。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")
ARMS = ("chat", "sft", "sft_nothink")


def _tags(text: str) -> dict[str, int]:
    return {
        "im_end": text.count("<|im_end|>"),
        "im_start": text.count("<|im_start|>"),
        "tool_call_open": text.count("<tool_call>"),
        "tool_call_close": text.count("</tool_call>"),
    }


def _tool_names(tool_calls: list[Any] | None) -> list[str]:
    return [tc.function.name for tc in (tool_calls or [])]


def _clean(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in m.items() if k in KEEP and v is not None} for m in messages]


def _record(row: dict[str, Any], mode: str, started: float, **fields: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "family": row.get("group"),
        "mode": mode,
        "turns_before": sum(1 for m in row["messages"] if m.get("role") == "assistant"),
        "elapsed_s": round(time.monotonic() - started, 2),
        **fields,
    }


def _raw(client: OpenAI, args: argparse.Namespace, tag: str, prompt: str, row: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        completion = client.completions.create(
            model=args.model,
            prompt=prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=0.95,
            stop=["<|im_end|>"],
        )
        choice = completion.choices[0]
        text = choice.text or ""
        rec = _record(
            row,
            tag,
            started,
            finish_reason=choice.finish_reason,
            completion_tokens=completion.usage.completion_tokens if completion.usage else None,
            content=text,
            tool_names=[],
            **_tags(text),
        )
        rec["generation_prompt"] = prompt[-80:]
        return rec
    except Exception as e:  # 診斷要把失敗也記下來
        return _record(row, tag, started, error=f"{type(e).__name__}: {e}"[:400])


def _run(
    client: OpenAI, args: argparse.Namespace, row: dict[str, Any], meta: dict[str, Any], renderer: Any
) -> list[dict[str, Any]]:
    msgs = _clean(row["messages"][:2] if args.select == "first" else row["messages"])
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
        rec_chat = _record(
            row,
            "chat",
            started,
            finish_reason=choice.finish_reason,
            completion_tokens=chat.usage.completion_tokens if chat.usage else None,
            content=content,
            tool_names=_tool_names(choice.message.tool_calls),
            **_tags(content),
        )
    except Exception as e:
        rec_chat = _record(row, "chat", started, error=f"{type(e).__name__}: {e}"[:400])
    recs = [rec_chat]
    if renderer is not None:
        for tag, thinking in (("sft", None), ("sft_nothink", False)):
            kwargs = {} if thinking is None else {"enable_thinking": thinking}
            recs.append(_raw(client, args, tag, renderer(msgs, meta["tools"], **kwargs), row))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base_url", required=True, help="例：http://vllm:8000/v1")
    ap.add_argument("--model", required=True, help="server 上的模型名")
    ap.add_argument("--trajectories", required=True, help="軌跡檔（第一行 meta，之後每局一筆）")
    ap.add_argument("--select", choices=["first", "failing"], default="first")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tokenizer", default=None, help="給了就跟 --template 一起多做 sft 那兩種")
    ap.add_argument("--template", default=None, help="Halo 的 jinja 模板檔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=float, default=1200.0)
    args = ap.parse_args()

    with open(args.trajectories, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    meta, episodes = rows[0], rows[1:]
    if args.select == "failing":
        episodes = [
            e
            for e in episodes
            if e.get("generation_error") and e["messages"] and e["messages"][-1].get("role") == "tool"
        ]
    chosen = episodes[: args.n]
    print(f"[diag] {args.tag} 選到 {len(chosen)} 局（select={args.select}）", flush=True)
    renderer = None
    if args.tokenizer and args.template:
        from transformers import AutoTokenizer  # noqa: PLC0415  # 用到才載入，沒有 torch 的機器也跑得動

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        with open(args.template, encoding="utf-8") as handle:
            template = handle.read()

        def renderer(messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any) -> str:
            return tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True, chat_template=template, **kwargs
            )

    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout, max_retries=0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for row in chosen:
        records.extend(_run(client, args, row, meta, renderer))
        print(f"[diag] {args.tag} {row['id']} 完成（累計 {len(records)} 筆）", flush=True)

    with open(out / f"{args.tag}.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out / f"{args.tag}-readable.txt", "w", encoding="utf-8") as fh:
        for rec in records:
            body = rec.get("content") or rec.get("error") or ""
            tail = (
                f"\n--- 生成提示的最後 80 個字：{rec.get('generation_prompt')!r}"
                if rec.get("generation_prompt")
                else ""
            )
            fh.write(
                f"=== {rec['id']} ({rec['family']}) mode={rec['mode']} 之前有 {rec['turns_before']} 個 assistant 輪 "
                f"finish={rec.get('finish_reason')} tokens={rec.get('completion_tokens')} tools={rec.get('tool_names')} "
                f"im_end={rec.get('im_end')} im_start={rec.get('im_start')} "
                f"<tool_call>={rec.get('tool_call_open')} </tool_call>={rec.get('tool_call_close')} "
                f"{rec['elapsed_s']}s\n{body}{tail}\n\n"
            )
    summary = {}
    for mode in ARMS:
        sel = [r for r in records if r["mode"] == mode]
        if sel:
            by_reason: dict[str, int] = {}
            for r in sel:
                reason = r.get("finish_reason") or ("error" if r.get("error") else "none")
                by_reason[reason] = by_reason.get(reason, 0) + 1
            summary[mode] = {
                "n": len(sel),
                "finish_reason": by_reason,
                "parsed_as_tool_call": sum(1 for r in sel if r.get("tool_names")),
                "with_im_start": sum(1 for r in sel if r.get("im_start")),
                "with_tool_call_tag": sum(1 for r in sel if r.get("tool_call_open")),
                "completion_tokens_max": max((r.get("completion_tokens") or 0) for r in sel),
            }
    with open(out / f"{args.tag}-summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"[diag] {args.tag} 彙整：{json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
