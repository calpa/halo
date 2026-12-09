#!/usr/bin/env python
"""在評審的映像檔裡跑的探針：同一批提示用 transformers 貪心生，跟 vLLM 的原始文字（vllm_raw_probe.py 的輸出）找第一個分岔的 token，
印兩邊在那個位置的前五名。分岔點的前兩名幾乎平手，就是預期中的差異，不是實作錯了。

    python -m evidencego.transformers_raw_probe --probe /probe/vllm-turns.json --model <目錄>
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def first_difference(left: list[int], right: list[int]) -> int | None:
    for position, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return position
    return None if left == right else min(len(left), len(right))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    turns = json.loads(Path(args.probe).read_text(encoding="utf-8"))[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, dtype="bfloat16", attn_implementation="flash_attention_2")
        .to("cuda")
        .eval()
    )
    eos = tokenizer.eos_token_id
    rows = []
    for turn in turns:
        ids = tokenizer(turn["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
            "cuda"
        )  # 跟 vLLM 那邊同一個提示字串
        with torch.inference_mode():
            out = model.generate(
                ids, max_new_tokens=len(turn["tokens"]) + 16, do_sample=False, pad_token_id=eos, eos_token_id=eos
            )
        mine = out[0, ids.shape[1] :].tolist()
        stop = mine.index(eos) if eos in mine else len(mine)
        mine = mine[:stop]
        position = first_difference(mine, turn["tokens"])
        record = {
            "id": turn["id"],
            "turn": turn["turn"],
            "tokens_mine": len(mine),
            "tokens_vllm": len(turn["tokens"]),
            "first_diff": position,
        }
        if position is not None and position < len(mine) and position < len(turn["tokens"]):
            prefix = torch.cat([ids, torch.tensor([mine[:position]], device="cuda")], dim=1)
            with torch.inference_mode():
                logits = model(prefix).logits[0, -1].float()
            top = logits.softmax(-1).topk(5)
            record["mine_top5"] = [
                (tokenizer.decode([int(i)]), round(float(v), 4))
                for v, i in zip(top.values.tolist(), top.indices.tolist(), strict=False)
            ]
            if position < len(turn["top"]):
                record["vllm_top5"] = [(tokenizer.decode([t]), round(float(lp), 4)) for t, lp in turn["top"][position]]
            record["mine_token"] = tokenizer.decode([mine[position]])
            record["vllm_token"] = tokenizer.decode([turn["tokens"][position]])
        rows.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    same = [row for row in rows if row["first_diff"] is None]
    print(
        json.dumps({"turns": len(rows), "identical": len(same), "diverged": len(rows) - len(same)}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
