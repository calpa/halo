#!/usr/bin/env python
"""從訓練的 log 抓每一步的指標，算 E4 那一段的事先登記的兩個條件。

    python -m evidencego.train_stats /tmp/evidencego-train.log

Halo 每一步會印一行像 dict 的東西（`{'loss': …, 'episode/truncation_rate': …}`），除了整體的指標，還有按家族
（`family/<家族>/…`）跟按模板的。這裡只看整體的那幾個鍵：token 截斷率（`episode/truncation_rate`，要不超過 0.1）、
格式正確率（`episode/format`，要不低於 0.9），另外列出獎勵、finish、沒有變異的群占比、每步秒數，跟每個家族的獎勵。
條件用全部步數的平均判，最大跟最小也印出來。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

MAX_TOKEN_TRUNCATION = 0.1
MIN_FORMAT = 0.9
OVERALL = (
    "episode/truncation_rate",
    "episode/format",
    "episode/finished",
    "reward",
    "reward_std",
    "sampling/degenerate_group_frac",
    "step_time",
)
PAIR = re.compile(r"'([^']+)': '?([^,}']*)")


def steps(log_text: str) -> list[dict[str, float]]:
    rows = []
    for line in log_text.splitlines():
        if "{'loss'" not in line or "'episode/truncation_rate'" not in line:
            continue
        values = {}
        for key, value in PAIR.findall(line):
            if key in OVERALL or key.startswith("family/"):
                try:
                    values[key] = float(value)
                except ValueError:
                    continue
        rows.append(values)
    return rows


def summarize(rows: list[dict[str, float]]) -> dict:
    def stat(key: str) -> dict | None:
        xs = [r[key] for r in rows if key in r]
        if not xs:
            return None
        return {"min": round(min(xs), 4), "mean": round(sum(xs) / len(xs), 4), "max": round(max(xs), 4)}

    out: dict = {"steps": len(rows)}
    for key in OVERALL:
        value = stat(key)
        if value is not None:
            out[key.split("/")[-1]] = value
    families = sorted(
        {key.split("/")[1] for row in rows for key in row if key.startswith("family/") and key.endswith("/reward")}
    )
    out["family_reward"] = {family: stat(f"family/{family}/reward") for family in families}
    truncation = out.get("truncation_rate", {}).get("mean")
    format_ok = out.get("format", {}).get("mean")
    out["passes"] = (
        bool(rows)
        and truncation is not None
        and format_ok is not None
        and truncation <= MAX_TOKEN_TRUNCATION
        and format_ok >= MIN_FORMAT
    )
    return out


def main() -> None:
    for name in sys.argv[1:]:
        path = Path(name)
        if not path.is_file():
            print(json.dumps({"file": name, "missing": True}))
            continue
        print(
            json.dumps(
                {"file": path.name, **summarize(steps(path.read_text(encoding="utf-8", errors="replace")))},
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    sys.exit(main())
