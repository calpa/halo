#!/usr/bin/env python
"""在評審的映像檔裡跑：同一批提示，三種生法比對，看伺服器的路（湊批、補左邊、分段生）跟一次生完的有沒有差、差在哪。

    python -m evidencego.transformers_batch_probe --probe /probe/vllm-turns.json --model <目錄> --turn 1

1. 一次生完、單獨一列（model.generate 從頭生到底）。
2. 走伺服器的分段生、單獨一列（Engine 的 begin 跟 advance，沒有補位）：跟 1 比，差的就是「分段」造成的。
3. 走伺服器的分段生、整批一起（補在左邊）：跟 2 比，差的就是「湊批跟補位」造成的。
不一樣的時候印出第一個不同的字附近，跟那一個位置在單獨一列時的前五名（幾乎平手的分岔是預期中的差異）。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from pathlib import Path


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
    print(json.dumps({"attention": attention, "prompts": len(turns)}, ensure_ascii=False), flush=True)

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
        return tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True), out[0, ids.shape[1] :].tolist()

    engine = object.__new__(st.Engine)  # 不跑 __init__：模型跟 tokenizer 已經載好了
    st.Deadline.__init__(engine, None, time.monotonic)
    engine.torch = torch
    engine.tokenizer = tokenizer
    engine.template = st.check_template()
    engine.batch = 64
    engine.wait_s = 0
    engine.chunk = 32
    engine.live = []
    engine.kv_bytes_per_token = 1
    engine.kv_peak_bytes = 0
    engine.model = model

    def through_server(prompts: list[str]) -> list[str]:
        items = [
            {"body": {"temperature": 0, "max_tokens": args.max_tokens}, "reply": queue.Queue(maxsize=1)}
            for _ in prompts
        ]
        group = engine.begin(items)
        while group.waiting:
            engine.advance(group)
        out = []
        for item in items:
            message = item["reply"].get_nowait()[1]["choices"][0]["message"]
            out.append(message["content"] or "")
        return out

    results = []
    for turn in turns:
        prompt = turn["prompt"]
        whole, _ = one_shot(prompt)
        piece = through_server([prompt])[0]
        results.append({"id": turn["id"], "prompt_tokens": turn["prompt_tokens"], "whole": whole, "piece": piece})
    together = through_server([turn["prompt"] for turn in turns])
    for row, batched in zip(results, together, strict=True):
        row["batched"] = batched

    summary = {"prompts": len(results), "chunking_same": 0, "batching_same": 0}
    for row in results:
        chunk_gap = first_difference(row["whole"], row["piece"])
        batch_gap = first_difference(row["piece"], row["batched"])
        summary["chunking_same"] += chunk_gap is None
        summary["batching_same"] += batch_gap is None
        record = {
            "id": row["id"],
            "chunking": "同" if chunk_gap is None else f"第 {chunk_gap} 個字起不同",
            "batching": "同" if batch_gap is None else f"第 {batch_gap} 個字起不同",
        }
        if batch_gap is not None:
            record["piece"] = row["piece"][max(0, batch_gap - 30) : batch_gap + 30]
            record["batched"] = row["batched"][max(0, batch_gap - 30) : batch_gap + 30]
        if chunk_gap is not None:
            record["whole"] = row["whole"][max(0, chunk_gap - 30) : chunk_gap + 30]
            record["piece_at"] = row["piece"][max(0, chunk_gap - 30) : chunk_gap + 30]
        print(json.dumps(record, ensure_ascii=False), flush=True)
    print("BATCH-SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
