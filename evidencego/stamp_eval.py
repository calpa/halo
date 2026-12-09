#!/usr/bin/env python
"""把這一輪評測的協定寫進輸出檔：模板（路徑、sha256）、每一回合的生成上限、溫度（取樣的時候還有 top_p 0.8、top_k 20）、
提示版本、arm。

    python -m evidencego.stamp_eval OUT.json OUT.jsonl --max_tokens 2048 --temperature 0 --prompt_variant base --arm E2b

JSON 的頂層多一個 ``protocol``；軌跡檔第一行的 meta 也多同一個 ``protocol``。以後對表的人一眼看得到兩個 arm
是不是同一份模板、同一個上限。模板的 sha256 從釘住的那一份現算，跟 ``evidencego.chat_template`` 的常數不一致就停。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evidencego import chat_template

KEY = "protocol"


def protocol(
    max_tokens: int | None,
    temperature: float | None,
    prompt_variant: str,
    arm: str,
    sampling: dict | None = None,
    server: dict | None = None,
) -> dict:
    actual = chat_template.pinned_chat_template_sha256()
    expected = chat_template.PINNED_CHAT_TEMPLATE_SHA256
    if actual != expected:
        raise SystemExit(f"釘住的模板變了：{actual}（常數是 {expected}）")
    entry = {
        "arm": arm,
        "prompt_variant": prompt_variant,
        "chat_template": {
            "path": "evidencego/chat_templates/qwen3-instruct-2507.jinja",
            "sha256": actual,
            "source": chat_template.PINNED_CHAT_TEMPLATE_SOURCE,
        },
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if sampling is not None:  # Halo 的評測每個請求自己送的取樣參數，從軌跡檔的 meta 讀，不寫死
        entry["sampling"] = sampling
    if server is not None:  # 這一輪的伺服器（評審環境的 transformers 伺服器）：實際用到的 attention、卡、同時幾列
        entry["server"] = server
    return entry


def stamp_json(path: Path, entry: dict) -> Path | None:
    """把 protocol 寫進 JSON 的頂層。eval 指令的輸出是一列一個物件、頂層是 list，寫不進去：
    這時候另存一份 <檔名>.protocol.json，回傳它的路徑；寫進原本的檔就回傳 None。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        sidecar = (
            path.with_name(path.name[: -len(".json")] + ".protocol.json")
            if path.suffix == ".json"
            else path.with_name(path.name + ".protocol.json")
        )
        sidecar.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return sidecar
    if not isinstance(data, dict):
        raise SystemExit(f"{path} 的頂層既不是物件也不是 list，不寫")
    data[KEY] = {**(data.get(KEY) or {}), **entry}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return None


def stamp_jsonl(path: Path, entry: dict) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit(f"{path} 是空的")
    meta = json.loads(lines[0])
    if "rollout" not in meta or "messages" in meta:
        raise SystemExit(f"{path} 的第一行不是 meta，不寫")
    meta[KEY] = {**(meta.get(KEY) or {}), **entry}
    lines[0] = json.dumps(meta, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def actual_settings(jsonl: Path) -> tuple[object, object, dict | None]:
    """軌跡檔第一行的 meta 記著真正跑過的設定（rollout.max_tokens、rollout.temperature，跟取樣的參數）。

    回傳（上限、溫度、取樣的參數或 None）。取樣的參數有 top_p、top_k（-1 或 0 是關掉）、min_p、repetition_penalty，
    meta 裡有才回傳。
    """
    with jsonl.open(encoding="utf-8") as handle:
        first = handle.readline()
    meta = json.loads(first)
    if "rollout" not in meta or "messages" in meta:
        raise SystemExit(f"{jsonl} 的第一行不是 meta，讀不到實際的設定")
    rollout = meta["rollout"]
    sampling = {key: rollout[key] for key in ("top_p", "top_k", "min_p", "repetition_penalty") if key in rollout}
    if not sampling:
        return rollout.get("max_tokens"), rollout.get("temperature"), None
    if sampling.get("top_k") is not None and float(sampling["top_k"]) <= 0:
        sampling["top_k"] = "off"
    return rollout.get("max_tokens"), rollout.get("temperature"), sampling


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("json", type=Path)
    ap.add_argument("jsonl", nargs="?", type=Path)
    ap.add_argument("--max_tokens", type=int, help="沒給就讀軌跡檔 meta 的實際值")
    ap.add_argument("--temperature", type=float, help="沒給就讀軌跡檔 meta 的實際值")
    ap.add_argument("--prompt_variant", required=True)
    ap.add_argument("--arm", default="")
    ap.add_argument(
        "--limits", type=Path, default=None, help="這一輪伺服器寫的 limits.json：把實際用到的 attention 寫進 protocol"
    )
    args = ap.parse_args()
    server = None
    if args.limits is not None:
        server = json.loads(args.limits.read_text(encoding="utf-8"))
    max_tokens, temperature, sampling = args.max_tokens, args.temperature, None
    if args.jsonl is not None and (max_tokens is None or temperature is None):
        actual_tokens, actual_temperature, sampling = actual_settings(args.jsonl)
        max_tokens = actual_tokens if max_tokens is None else max_tokens
        temperature = actual_temperature if temperature is None else temperature
    if max_tokens is None or temperature is None:
        raise SystemExit("沒有軌跡檔就一定要給 --max_tokens 跟 --temperature")
    entry = protocol(max_tokens, temperature, args.prompt_variant, args.arm, sampling, server)
    sidecar = stamp_json(args.json, entry)
    if args.jsonl is not None:
        stamp_jsonl(args.jsonl, entry)
    template = entry["chat_template"]["sha256"]
    print(
        f"[stamp] {args.json.name}：模板 {template[:12]}，上限 {entry['max_tokens']}，溫度 {entry['temperature']}，"
        f"取樣 {entry.get('sampling') or '-'}，提示 {entry['prompt_variant']}，arm {entry['arm'] or '-'}"
        + (f"，attention {entry['server'].get('attention')}" if entry.get("server") else "")
        + (f"（JSON 另存 {sidecar.name}）" if sidecar else ""),
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
