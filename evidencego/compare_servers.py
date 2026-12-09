#!/usr/bin/env python
"""逐列比對兩台伺服器對同一批題目的輸出（溫度 0）：每一回合的動作，跟整局的結果。

    python -m evidencego.compare_servers 參考.jsonl 另一台.jsonl --limit 10 --json 比對.json \
        --dump-first vLLM-每一回合.txt --dump-second transformers-每一回合.txt

兩份都是評測的軌跡檔（同一批列、同一份模板、同一個提示）。比的是參考檔最前面的 `--limit` 個 id（照 index 排），
兩邊都要有這些 id，少一個就直接失敗（退出 1）。同一個 id 的兩局：
- 一回合一回合：assistant 的內文（去掉頭尾空白）、工具呼叫（名字、剖析成 JSON 以後的參數）、回合數；
- 整局：reward、success、truncated（步數用完還沒 finish）、length_capped（有回合撞 token 上限，也就是那一回合的
  finish_reason 是 length）、generation_error。
全部一樣才算這一列一樣；不一樣的列出第一個差的回合跟差在哪。逐列的結果存成 JSON，兩邊每一回合的文字各存一份。
有任何一列不一樣就退出 1（`--allow-differences` 可以放行），排練才不會被讀成綠燈。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return {row["id"]: row for row in rows[1:]}  # 第一行是 meta


def ordered_ids(episodes: dict[str, dict], limit: int) -> list[str]:
    return [row["id"] for row in sorted(episodes.values(), key=lambda row: row.get("index", 0))][:limit]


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


def outcome(episode: dict) -> dict:
    stats = episode.get("stats") or {}
    reward = episode.get("reward")
    history = turns(episode)
    return {
        "reward": None if reward is None else round(float(reward), 4),
        "success": episode.get("success"),
        "truncated": episode.get("truncated"),
        "length_capped": bool(stats.get("length_capped")),
        "generation_error": episode.get("generation_error"),
        "tool_calls": stats.get("tool_calls"),
        "final_action": "tool_call" if history and history[-1][1] else "finish" if history else None,
    }


def compare(first: dict, second: dict) -> dict:
    left, right = turns(first), turns(second)
    row = {"id": first["id"], "turns": [len(left), len(right)], "first": outcome(first), "second": outcome(second)}
    row["turns_same"] = left == right
    row["outcome_same"] = row["first"] == row["second"]
    row["same"] = row["turns_same"] and row["outcome_same"]
    if not row["turns_same"]:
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
    elif not row["outcome_same"]:
        row["what"] = "outcome:" + ",".join(key for key in row["first"] if row["first"][key] != row["second"][key])
    return row


def dump(label: str, episode: dict) -> str:
    """一局裡每一個 assistant 回合：內文、工具呼叫的名字跟參數，一行一回合。"""
    lines = [f"{episode['id']}（{label}）"]
    for number, (content, calls) in enumerate(turns(episode), 1):
        tools = "；".join(f"{name} {json.dumps(arguments, ensure_ascii=False)}" for name, arguments in calls)
        lines.append(f"  第 {number} 回合：{content or '（沒有內文）'}{' | ' + tools if tools else ''}")
    lines.append(f"  結果：{json.dumps(outcome(episode), ensure_ascii=False)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--first-label", default="vLLM")
    parser.add_argument("--second-label", default="transformers")
    parser.add_argument("--json", type=Path, default=None, help="逐列的結果存成這個 JSON")
    parser.add_argument("--dump-first", type=Path, default=None)
    parser.add_argument("--dump-second", type=Path, default=None)
    parser.add_argument(
        "--allow-differences", action="store_true", help="有不一樣的列也不退出 1（預設有不一樣就退出 1）"
    )
    args = parser.parse_args()
    first, second = load(Path(args.first)), load(Path(args.second))
    ids = ordered_ids(first, args.limit)
    missing = [key for key in ids if key not in second]
    if len(ids) < args.limit or missing:
        print(
            json.dumps(
                {"error": "比對的 id 不夠", "wanted": args.limit, "found": len(ids), "missing_in_second": missing},
                ensure_ascii=False,
            )
        )
        sys.exit(1)

    rows = [compare(first[key], second[key]) for key in ids]
    for row in rows:
        detail = (
            ""
            if row["same"]
            else f"  第 {row['first_diff_turn']} 回合起不一樣（{row['what']}）"
            if not row["turns_same"]
            else f"  回合一樣，結果不一樣（{row['what']}）"
        )
        print(
            f"  {row['id']:24} 回合 {row['turns'][0]} 對 {row['turns'][1]}  {'一樣' if row['same'] else '不一樣'}{detail}"
        )
    summary = {
        "compared": len(rows),
        "same": sum(1 for row in rows if row["same"]),
        "turns_same": sum(1 for row in rows if row["turns_same"]),
        "outcome_same": sum(1 for row in rows if row["outcome_same"]),
        "different": [row["id"] for row in rows if not row["same"]],
        "first": str(args.first),
        "second": str(args.second),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.json:
        args.json.write_text(
            json.dumps({**summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    for path, label, episodes in (
        (args.dump_first, args.first_label, first),
        (args.dump_second, args.second_label, second),
    ):
        if path:
            path.write_text("\n".join(dump(label, episodes[key]) for key in ids) + "\n", encoding="utf-8")
    if summary["different"] and not args.allow_differences:  # 排練不可以被讀成綠燈
        print(f"[compare] {len(summary['different'])} 列不一樣，退出 1")
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
