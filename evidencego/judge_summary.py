#!/usr/bin/env python
"""評審那一輪的總結：幾列跑完、幾列沒跑完；沒跑完的列算 R=0、success False（WP15b），超過 30 列標 incomplete。

    python -m evidencego.judge_summary OUT.jsonl --budget-s 1440

沒跑完的列是 `generation_error` 有值的；牆鐘保護停下來的那些，訊息裡有 `wall_clock`。stdout 的第一行是給評審看的一句話
（幾列沒跑完、原因是什麼）。結果寫進 `<檔名>.summary.json`（跟輸出放在一起）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

WALL_CLOCK = "wall_clock"
INCOMPLETE_ABOVE = 30


def summarize(episodes: list[dict], budget_s: float | None) -> dict:
    unfinished = [row for row in episodes if row.get("generation_error")]
    stopped = [row for row in unfinished if WALL_CLOCK in str(row["generation_error"])]
    finished = [row for row in episodes if not row.get("generation_error")]

    def reward_of(row: dict) -> float:  # 沒跑完的列算 0
        return 0.0 if row.get("generation_error") or row.get("reward") is None else float(row["reward"])

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    def share(predicate: Callable[[dict], bool]) -> float | None:
        return round(sum(1 for row in episodes if predicate(row)) / len(episodes), 4) if episodes else None

    families = sorted({row.get("group") or "" for row in episodes})
    if stopped:
        headline = (
            f"{len(stopped)} 列沒跑完，原因是牆鐘"
            + (f"（滿 {budget_s:.0f} 秒就不再接新的回合）" if budget_s else "")
            + "，這些列算 0"
        )
    elif unfinished:
        headline = f"{len(unfinished)} 列沒跑完（不是牆鐘，是別的錯誤），這些列算 0"
    else:
        headline = f"{len(episodes)} 列全部跑完"
    return {
        "headline": headline,
        "rows": len(episodes),
        "finished": len(finished),
        "unfinished": len(unfinished),
        "stopped_by_wall_clock": len(stopped),
        "other_errors": len(unfinished) - len(stopped),
        "incomplete": len(unfinished) > INCOMPLETE_ABOVE,
        "mean_reward": mean([reward_of(row) for row in episodes]),
        "success@1": share(lambda row: bool(row.get("success")) and not row.get("generation_error")),
        "mean_reward_finished_rows": mean([float(row["reward"]) for row in finished if row.get("reward") is not None]),
        "mean_reward_by_family": {
            family: mean([reward_of(row) for row in episodes if (row.get("group") or "") == family])
            for family in families
        },
        "wall_clock_budget_s": budget_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trajectories")
    parser.add_argument("--budget-s", type=float, default=None, help="牆鐘保護的秒數，寫進總結裡給看的人對")
    args = parser.parse_args()
    path = Path(args.trajectories)
    with path.open(encoding="utf-8") as handle:
        episodes = [json.loads(line) for line in handle][1:]  # 第一行是 meta
    summary = summarize(episodes, args.budget_s)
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
