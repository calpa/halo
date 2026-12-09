#!/usr/bin/env python
"""評審那一輪的總結：幾列跑完、幾列沒跑完；沒跑完的列照 WP15b 算（`summarize_eval.py` 的 `FAILED_ROW_REWARD`，獎勵 0.5、
成功 False），超過 30 列標 incomplete。

    python -m evidencego.judge_summary OUT.jsonl --budget-s 1320 --expect-rows 300

跟計畫的列數對帳（`--expect-rows`）：檔案裡的紀錄少於計畫就寫明少了幾列，少的也照 WP15b 算。沒跑完的列是
`generation_error` 有值的，照實際的原因計數（牆鐘，不然是訊息裡的例外名稱）。stdout 的第一行是給評審看的一句話。
結果寫進 `<檔名>.summary.json`（跟輸出放在一起）。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from evidencego.summarize_eval import DEFAULT_MAX_FAILED_ROWS, FAILED_ROW_REWARD

WALL_CLOCK = "wall_clock"
BASIS = f"WP15b（summarize_eval.py）：沒跑完的、沒有紀錄的列獎勵算 {FAILED_ROW_REWARD}、成功算 False"


def _cause(message: object) -> str:
    """沒跑完的原因：牆鐘，不然是訊息裡的例外名稱（APITimeoutError、BadRequestError…），都沒有就記訊息的開頭。"""
    text = str(message)
    if WALL_CLOCK in text:
        return WALL_CLOCK
    named = re.search(r"\b(\w+(?:Error|Exception|Timeout))\b", text)
    return named.group(1) if named else (text.split(" - ")[0][:60] or "unknown")


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(episodes: list[dict], budget_s: float | None, expected_rows: int | None = None) -> dict:
    unfinished = [row for row in episodes if row.get("generation_error")]
    causes: dict[str, int] = {}
    for row in unfinished:
        causes[_cause(row["generation_error"])] = causes.get(_cause(row["generation_error"]), 0) + 1
    stopped = [row for row in unfinished if WALL_CLOCK in str(row["generation_error"])]
    other = len(unfinished) - len(stopped)
    finished = [row for row in episodes if not row.get("generation_error")]
    planned = expected_rows if expected_rows is not None else len(episodes)
    missing = max(0, planned - len(episodes))

    def reward_of(row: dict) -> float:  # 沒跑完的列照 WP15b 算
        return FAILED_ROW_REWARD if row.get("generation_error") or row.get("reward") is None else float(row["reward"])

    # 平均的分母是計畫的列數：沒跑完的、沒有紀錄的都照 WP15b 算（R=0，表上 0.5）
    rewards = [reward_of(row) for row in episodes] + [FAILED_ROW_REWARD] * missing
    successes = [1.0 if row.get("success") and not row.get("generation_error") else 0.0 for row in episodes] + [
        0.0
    ] * missing

    families = sorted({row.get("group") or "" for row in episodes})

    def family_mean(family: str) -> float | None:
        return _mean([reward_of(row) for row in episodes if (row.get("group") or "") == family])

    parts = []
    if stopped:
        parts.append(
            f"{len(stopped)} 列沒跑完，原因是牆鐘" + (f"（滿 {budget_s:.0f} 秒就不再生）" if budget_s else "")
        )
    for cause, count in sorted(causes.items()):
        if cause != WALL_CLOCK:
            parts.append(f"{count} 列沒跑完，原因是 {cause}")
    if missing:
        parts.append(f"{missing} 列沒有紀錄（計畫 {planned} 列，檔案裡只有 {len(episodes)} 列）")
    headline = (
        "、".join(parts) + f"，這些列照 WP15b 算（獎勵 {FAILED_ROW_REWARD}、成功 False）"
        if parts
        else f"{planned} 列全部跑完"
    )
    return {
        "headline": headline,
        "basis": BASIS,
        "failed_row_reward": FAILED_ROW_REWARD,
        "rows_planned": planned,
        "rows": len(episodes),
        "rows_missing": missing,
        "finished": len(finished),
        "unfinished": len(unfinished),
        "stopped_by_wall_clock": len(stopped),
        "unfinished_by_cause": causes,
        "other_errors": other,
        "incomplete": len(unfinished) + missing > DEFAULT_MAX_FAILED_ROWS,
        "mean_reward": _mean(rewards),
        "success@1": _mean(successes),
        "mean_reward_finished_rows": _mean(
            [float(row["reward"]) for row in finished if row.get("reward") is not None]
        ),
        "mean_reward_by_family": {family: family_mean(family) for family in families},
        "wall_clock_budget_s": budget_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trajectories")
    parser.add_argument("--budget-s", type=float, default=None, help="牆鐘保護的秒數，寫進總結裡給看的人對")
    parser.add_argument("--expect-rows", type=int, default=None, help="計畫要跑的列數；檔案裡的紀錄少於這個數就寫明")
    args = parser.parse_args()
    path = Path(args.trajectories)
    with path.open(encoding="utf-8") as handle:
        episodes = [json.loads(line) for line in handle][1:]  # 第一行是 meta
    summary = summarize(episodes, args.budget_s, args.expect_rows)
    out = (
        path.with_name(path.name[: -len(".jsonl")] + ".summary.json")
        if path.suffix == ".jsonl"
        else path.with_name(path.name + ".summary.json")
    )
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary["headline"])
    print(json.dumps(summary, ensure_ascii=False))
    print(f"[judge] 總結寫在 {out}")


if __name__ == "__main__":
    sys.exit(main())
