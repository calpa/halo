#!/usr/bin/env python
"""留出集驗證的幾個數：平均獎勵、success@1、撞 token 上限、步數用完還沒 finish、有 finish、格式正確、
平均回合數、產生的 token 數、工具呼叫次數。

    python -m evidencego.holdout_stats RUN/val-after-step1.jsonl

停損看的截斷是 Halo 的 token 截斷率（訓練那邊的，`train_stats.py`）；步數用完還沒 finish 的比率只進報表。
兩個這裡都印。回合數、token 數、工具呼叫次數用來看訓練有沒有讓模型話變長或變短。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import json
import sys
from pathlib import Path


def summarize(rows: list[dict]) -> dict:
    episodes = rows[1:]  # 第一行是 meta
    count = len(episodes)
    if not count:
        return {"n": 0}

    def share(predicate) -> float:
        return round(sum(1 for e in episodes if predicate(e)) / count, 4)

    rewards = [float(e["reward"]) for e in episodes if e.get("reward") is not None]
    return {
        "n": count,
        "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "success": share(lambda e: bool(e.get("success"))),
        "generation_errors": sum(1 for e in episodes if e.get("generation_error")),
        "hit_token_limit": share(lambda e: bool((e.get("stats") or {}).get("length_capped"))),
        "steps_exhausted": share(lambda e: bool(e.get("truncated"))),
        "finished": share(lambda e: bool(((e.get("info") or {}).get("evidencego") or {}).get("finished"))),
        "format_ok": share(lambda e: ((e.get("info") or {}).get("evidencego") or {}).get("format") == 1),
        "task_mean": round(
            sum(float(((e.get("info") or {}).get("evidencego") or {}).get("task") or 0) for e in episodes) / count, 4
        ),
        # 回合數、產生的 token 數、工具呼叫次數：訓練讓模型話變長、回合變多的時候，這三個會往上漂
        "turns": mean_of(episodes, lambda e: (e.get("stats") or {}).get("generations")),
        "completion_tokens": mean_of(episodes, lambda e: (e.get("stats") or {}).get("completion_tokens")),
        "tool_calls": mean_of(episodes, lambda e: (e.get("stats") or {}).get("tool_calls")),
    }


def mean_of(episodes: list[dict], pick) -> float | None:
    values = [float(pick(e)) for e in episodes if pick(e) is not None]
    return round(sum(values) / len(values), 2) if values else None


def main() -> None:
    for name in sys.argv[1:]:
        path = Path(name)
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        print(json.dumps({"file": path.name, **summarize(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
