#!/usr/bin/env python
"""評審那一輪的總結：幾列跑完、幾列沒跑完；沒跑完的列算 R=0、success False（WP15b），超過 30 列標 incomplete。

    python -m evidencego.judge_summary OUT.jsonl --budget-s 1440 --expect-rows 300

跟計畫的列數對帳（`--expect-rows`）：檔案裡的紀錄少於計畫就寫明少了幾列，少的也算 0。沒跑完的列是 `generation_error`
有值的，分成牆鐘（訊息裡有 `wall_clock`）跟別的錯誤。stdout 的第一行是給評審看的一句話。結果寫進
`<檔名>.summary.json`（跟輸出放在一起）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WALL_CLOCK = "wall_clock"
INCOMPLETE_ABOVE = 30


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(episodes: list[dict], budget_s: float | None, expected_rows: int | None = None) -> dict:
    unfinished = [row for row in episodes if row.get("generation_error")]
    stopped = [row for row in unfinished if WALL_CLOCK in str(row["generation_error"])]
    other = len(unfinished) - len(stopped)
    finished = [row for row in episodes if not row.get("generation_error")]
    planned = expected_rows if expected_rows is not None else len(episodes)
    missing = max(0, planned - len(episodes))

    def reward_of(row: dict) -> float:  # 沒跑完的列算 0
        return 0.0 if row.get("generation_error") or row.get("reward") is None else float(row["reward"])

    # 平均的分母是計畫的列數：沒跑完的、沒有紀錄的都算 0
    rewards = [reward_of(row) for row in episodes] + [0.0] * missing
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
    if other:
        parts.append(f"{other} 列沒跑完，原因是別的錯誤")
    if missing:
        parts.append(f"{missing} 列沒有紀錄（計畫 {planned} 列，檔案裡只有 {len(episodes)} 列）")
    headline = "、".join(parts) + "，這些列都算 0" if parts else f"{planned} 列全部跑完"
    return {
        "headline": headline,
        "rows_planned": planned,
        "rows": len(episodes),
        "rows_missing": missing,
        "finished": len(finished),
        "unfinished": len(unfinished),
        "stopped_by_wall_clock": len(stopped),
        "other_errors": other,
        "incomplete": len(unfinished) + missing > INCOMPLETE_ABOVE,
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
