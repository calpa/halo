#!/usr/bin/env python
"""逐列比對兩台伺服器對同一批題目的輸出（溫度 0）：工具呼叫的文字、內文、回合數。

    python -m evidencego.compare_servers vLLM 的軌跡檔.jsonl transformers 的軌跡檔.jsonl [--limit 10]

兩份都是評測的軌跡檔（同一批列、同一份模板、同一個提示）。同一個 id 的兩局，一回合一回合比：assistant 的內文
（去掉頭尾空白）、工具呼叫（名字、剖析成 JSON 以後的參數）、回合數。全部一樣才算這一列一樣；不一樣的列出第一個
差在哪一回合。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return {row["id"]: row for row in rows[1:]}  # 第一行是 meta


def turns(episode: dict) -> list[tuple[str | None, list[tuple[str, object]]]]:
    out = []
    for message in episode["messages"]:
        if message["role"] != "assistant":
            continue
        calls = []
        for call in message.get("tool_calls") or []:
            raw = call["function"]["arguments"]
            try:
                arguments = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                arguments = raw
            calls.append((call["function"]["name"], arguments))
        out.append(((message.get("content") or "").strip() or None, calls))
    return out


def compare(first: dict, second: dict) -> dict:
    left, right = turns(first), turns(second)
    row = {"id": first["id"], "turns": [len(left), len(right)], "same": left == right}
    if not row["same"]:
        position = next(
            (i for i, (a, b) in enumerate(zip(left, right, strict=False)) if a != b), min(len(left), len(right))
        )
        row["first_diff_turn"] = position + 1
        if position < min(len(left), len(right)):
            a, b = left[position], right[position]
            if a[0] != b[0]:
                row["what"] = "content"
            elif [name for name, _ in a[1]] != [name for name, _ in b[1]]:
                row["what"] = "tool_names"
            else:
                row["what"] = "tool_arguments"
        else:
            row["what"] = "turn_count"
    return row


def dump(label: str, episode: dict) -> str:
    """一局裡每一個 assistant 回合：內文、工具呼叫的名字跟參數，一行一回合。"""
    lines = [f"  {episode['id']}（{label}）"]
    for number, (content, calls) in enumerate(turns(episode), 1):
        tools = "；".join(f"{name} {json.dumps(arguments, ensure_ascii=False)}" for name, arguments in calls)
        lines.append(f"      第 {number} 回合：{content or '（沒有內文）'}{' | ' + tools if tools else ''}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--dump", action="store_true", help="連兩邊每一回合的文字都印出來（留檔給人看）")
    args = parser.parse_args()
    left, right = load(Path(args.first)), load(Path(args.second))
    shared = [key for key in right if key in left][: args.limit]
    rows = [compare(left[key], right[key]) for key in shared]
    if args.dump:
        for row in rows:
            for label, episodes in (("vLLM", left), ("transformers", right)):
                print(dump(label, episodes[row["id"]]))
    for row in rows:
        detail = "" if row["same"] else f"  第 {row['first_diff_turn']} 回合起不一樣（{row['what']}）"
        print(
            f"  {row['id']:24} 回合 {row['turns'][0]} 對 {row['turns'][1]}  {'一樣' if row['same'] else '不一樣'}{detail}"
        )
    same = sum(1 for row in rows if row["same"])
    print(
        json.dumps(
            {"compared": len(rows), "same": same, "different": [row["id"] for row in rows if not row["same"]]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
