#!/usr/bin/env python
"""評審那一輪的總結：幾列跑完、幾列沒跑完，只算跑完的列的平均獎勵跟 success@1。

    python -m evidencego.judge_summary OUT.jsonl --budget-s 1440

沒跑完的列是 `generation_error` 有值的；牆鐘保護停下來的那些，訊息裡有 `wall_clock`。結果寫進 `<檔名>.summary.json`
（跟輸出放在一起），也印出來。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WALL_CLOCK = "wall_clock"


def summarize(episodes: list[dict], budget_s: float | None) -> dict:
    unfinished = [row for row in episodes if row.get("generation_error")]
    stopped = [row for row in unfinished if WALL_CLOCK in str(row["generation_error"])]
    finished = [row for row in episodes if not row.get("generation_error")]
    rewards = [float(row["reward"]) for row in finished if row.get("reward") is not None]

    def share(predicate) -> float | None:
        return round(sum(1 for row in finished if predicate(row)) / len(finished), 4) if finished else None

    families = sorted({(row.get("group") or row.get("info", {}).get("family") or "") for row in finished})
    return {
        "rows": len(episodes),
        "finished": len(finished),
        "unfinished": len(unfinished),
        "stopped_by_wall_clock": len(stopped),
        "other_errors": len(unfinished) - len(stopped),
        "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "success@1": share(lambda row: bool(row.get("success"))),
        "mean_reward_by_family": {
            family: round(
                sum(
                    float(row["reward"])
                    for row in finished
                    if (row.get("group") or "") == family and row.get("reward") is not None
                )
                / max(
                    1,
                    sum(1 for row in finished if (row.get("group") or "") == family and row.get("reward") is not None),
                ),
                4,
            )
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
    print(json.dumps(summary, ensure_ascii=False))
    print(f"[judge] 總結寫在 {out}")


if __name__ == "__main__":
    sys.exit(main())
