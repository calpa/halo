#!/usr/bin/env python
"""在評審的映像檔裡跑：同一批提示，三種生法比對，看伺服器的路（湊批、補左邊、分段生）跟一次生完的有沒有差、差在哪。

    python -m evidencego.transformers_batch_probe --probe /probe/vllm-turns.json --model <目錄> --turn 1

1. 一次生完、單獨一列（model.generate 從頭生到底）。
2. 走伺服器的分段生、單獨一列（Engine 的 advance，沒有補位）：跟 1 比，差的就是「分段」造成的。
3. 走伺服器的分段生、整批一起（補在左邊）：跟 2 比，差的就是「湊批跟補位」造成的。

比的是剖析以前的全文字（含 `<tool_call>`）。不一樣的時候印出第一個不同的字附近，跟三種生法各花的秒數，看時間花在哪。
提示字串跟 token 都跟伺服器一樣：同一份釘住的模板渲染好的字串，補在左邊，每一段 32 個 token。
token 的數量數的是結束的 token 以前的 token（跟伺服器回的 completion_tokens 一樣），不是解碼以後的字數。
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from pathlib import Path

# ruff: noqa: T201, T203


def first_difference(left: str, right: str) -> int | None:
    for position, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return position
    return None if left == right else min(len(left), len(right))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--turn", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=32)
    args = parser.parse_args()

    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from evidencego import serve_transformers as st  # noqa: PLC0415

    turns = [turn for turn in json.loads(Path(args.probe).read_text(encoding="utf-8")) if turn["turn"] == args.turn]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model, attention = st.load_model(args.model)
    ends = (*st.END_TOKENS, tokenizer.pad_token_id)
    print(
        json.dumps({"attention": attention, "prompts": len(turns), "chunk": args.chunk}, ensure_ascii=False),
        flush=True,
    )

    engine = object.__new__(st.Engine)  # 不跑 __init__：模型跟 tokenizer 已經載好了
    st.Deadline.__init__(engine, None, time.monotonic)
    engine.torch = torch
    engine.tokenizer = tokenizer
    engine.model = model  # Engine.generate 讀這幾個
    engine.chunk = args.chunk

    def text_and_tokens(generated: list[int]) -> tuple[str, list[int]]:
        """跟伺服器一樣在結束的 token 以前切掉（Engine.advance 的 kept），回剖析以前的全文字跟留下來的 token。"""
        stop = st.stopped(generated, ends, args.max_tokens)
        kept = generated[: stop if stop is not None else len(generated)]
        return tokenizer.decode(kept, skip_special_tokens=True), kept

    def one_shot(prompt: str) -> tuple[str, list[int]]:
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        with torch.inference_mode():
            out = model.generate(
                ids,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=list(st.END_TOKENS),
            )
        return text_and_tokens(out[0, ids.shape[1] :].tolist())

    def through_server(prompts: list[str]) -> tuple[list[str], list[list[int]], int]:
        """走伺服器的路（補在左邊、分段生），回每一列剖析以前的全文字、留下來的 token 跟生了幾段。"""
        items = [
            {"body": {"temperature": 0, "max_tokens": args.max_tokens}, "reply": queue.Queue(maxsize=1)}
            for _ in prompts
        ]
        packed = tokenizer(
            prompts, add_special_tokens=False, padding=True, return_tensors="pt"
        )  # 跟 Engine.begin 一樣
        lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
        group = st.Batch(items, packed["input_ids"].to("cuda"), packed["attention_mask"].to("cuda"), lengths)
        segments = 0
        while group.waiting:
            engine.advance(group)
            segments += 1
        texts, tokens = [], []
        for row in range(len(items)):
            text, kept = text_and_tokens(group.tokens[row])
            texts.append(text)
            tokens.append(kept)
        return texts, tokens, segments

    rows = []
    for turn in turns:
        started = time.monotonic()
        whole, whole_tokens = one_shot(turn["prompt"])
        whole_seconds = time.monotonic() - started
        started = time.monotonic()
        piece, piece_tokens, piece_segments = through_server([turn["prompt"]])
        rows.append(
            {
                "id": turn["id"],
                "prompt_tokens": turn["prompt_tokens"],
                "whole": whole,
                "whole_tokens": len(whole_tokens),
                "piece": piece[0],
                "piece_tokens": len(piece_tokens[0]),
                "whole_seconds": round(whole_seconds, 2),
                "piece_seconds": round(time.monotonic() - started, 2),
                "piece_segments": piece_segments,
            }
        )
    started = time.monotonic()
    together, together_tokens, together_segments = through_server([turn["prompt"] for turn in turns])
    together_seconds = time.monotonic() - started
    for row, batched, batched_tokens in zip(rows, together, together_tokens, strict=True):
        row["batched"] = batched
        row["batched_tokens"] = len(batched_tokens)
    longest = max(row["prompt_tokens"] for row in rows)
    padding = sum(longest - row["prompt_tokens"] for row in rows)

    summary = {
        "prompts": len(rows),
        "chunk_same": 0,
        "batch_same": 0,
        "longest_prompt_tokens": longest,
        "padding_tokens_total": padding,
        "generated_tokens": sum(row["whole_tokens"] for row in rows),
        "batched_generated_tokens": sum(row["batched_tokens"] for row in rows),
        "one_shot_seconds": round(sum(row["whole_seconds"] for row in rows), 2),
        "chunked_single_seconds": round(sum(row["piece_seconds"] for row in rows), 2),
        "batched_seconds": round(together_seconds, 2),
        "batched_segments": together_segments,
    }
    for row in rows:
        chunk_gap = first_difference(row["whole"], row["piece"])
        batch_gap = first_difference(row["piece"], row["batched"])
        summary["chunk_same"] += chunk_gap is None
        summary["batch_same"] += batch_gap is None
        record = {
            "id": row["id"],
            "tokens": row["whole_tokens"],
            "分段生 token": row["piece_tokens"],
            "整批生 token": row["batched_tokens"],
            "分段": "同" if chunk_gap is None else f"第 {chunk_gap} 個字起不同",
            "湊批": "同" if batch_gap is None else f"第 {batch_gap} 個字起不同",
            "一次生完秒": row["whole_seconds"],
            "分段生秒": row["piece_seconds"],
            "段數": row["piece_segments"],
        }
        if batch_gap is not None:
            record["單獨"] = row["piece"][max(0, batch_gap - 24) : batch_gap + 24]
            record["整批"] = row["batched"][max(0, batch_gap - 24) : batch_gap + 24]
        print(json.dumps(record, ensure_ascii=False), flush=True)
    print("BATCH-SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
