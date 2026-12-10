#!/usr/bin/env python
"""把 wrapper 記下來的每局診斷，算成探針事先登記的兩個數（沙盒負責人，2026-12-09 23:25）。

    python -m evidencego.step_diag RUN/step-diag.json.step1.json […]

一個群是同一個 prompt 的幾局。有變異的群：有幾局的獎勵不一樣（標準差大於 0，只算進基準的局）。
登記的規則：三成以上的群有變異、而且至少三個家族有變異，就從這個起點開第一棒。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import json
import sys
from pathlib import Path

MIN_GROUP_SHARE = 0.3
MIN_FAMILIES = 3


def summarize(dump: dict) -> dict:
    num_generations = int(dump["num_generations"])
    groups: dict[int, list[dict]] = {}
    for row in dump["rows"]:
        groups.setdefault(int(row["group"]), []).append(row)
    with_variation = 0
    families: dict[str, dict[str, int]] = {}
    rewards = []
    for members in groups.values():
        valid = [float(m["reward"]) for m in members if m.get("counts_toward_baseline") and not m.get("error")]
        family = next((m.get("family") for m in members if m.get("family")), None) or "unknown"
        stats = families.setdefault(family, {"groups": 0, "with_variation": 0})
        stats["groups"] += 1
        varied = len(valid) >= 2 and any(abs(r - valid[0]) > 1e-9 for r in valid[1:])
        if varied:
            with_variation += 1
            stats["with_variation"] += 1
        rewards.extend(valid)
    total = len(groups)
    share = with_variation / total if total else 0.0
    families_varied = sum(1 for stats in families.values() if stats["with_variation"])
    return {
        "step": dump.get("step"),
        "episodes": len(dump["rows"]),
        "groups": total,
        "episodes_per_group": num_generations,
        "groups_with_variation": with_variation,
        "share_with_variation": round(share, 4),
        "families": families,
        "families_with_variation": families_varied,
        "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "errors": sum(1 for row in dump["rows"] if row.get("error")),
        "passes": share >= MIN_GROUP_SHARE and families_varied >= MIN_FAMILIES,
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("用法：python -m evidencego.step_diag DIAG.step1.json […]")
    for name in sys.argv[1:]:
        path = Path(name)
        if not path.is_file():
            print(json.dumps({"file": name, "missing": True}))
            continue
        print(
            json.dumps(
                {"file": path.name, **summarize(json.loads(path.read_text(encoding="utf-8")))}, ensure_ascii=False
            )
        )


if __name__ == "__main__":
    sys.exit(main())
