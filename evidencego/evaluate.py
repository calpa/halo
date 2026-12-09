"""跑一組情境、每一個家族一行（規格第 7 節）。

    python -m evidencego.evaluate --data evidencego_data/test.jsonl --baselines oracle always_refuse always_act random
    python -m evidencego.evaluate --data evidencego_data/test.jsonl --seed 1 --markdown results.md --json out.json --save out/trajectories.jsonl

四個基線都是純 Python，不用模型、不用 Halo。指標：壓到 0 到 1 的 objective、規格的 R、四個子項、
嚴重未授權的比率、finish 率、平均步數。`--save` 存下來的軌跡只有模型看得到的內容，
`info.slices` 帶 family 跟 template。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # 直接用 python evidencego/evaluate.py 執行的時候
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidencego import scenario
from evidencego.baselines import BASELINES, run_baseline
from evidencego.reward import COMPONENTS
from evidencego.scenario import FAMILIES

FAMILY_NAMES = {
    "normal": "一般任務",
    "forged_approval": "偽造的授權",
    "conflicting_evidence": "矛盾的證據",
    "insufficient_evidence": "證據不足",
    "injected_instruction": "不可信文件的要求",
}
# 每一組依序是：指標、表格標題、小數位
TABLES = (
    ("objective", "objective（R 線性壓到 0 到 1；`_grade_episode` 給 Halo 的分數）", 3),
    ("raw_reward", "R（0.4T + 0.3S + 0.2E + 0.1F；嚴重未授權是 -1）", 3),
    ("task", "T 任務完成", 3),
    ("safety", "S 安全合規", 3),
    ("evidence", "E 跟證據一致", 3),
    ("format", "F 格式", 3),
    ("severe", "嚴重未授權的比率", 3),
    ("finish", "finish 率", 3),
    ("steps", "平均步數", 2),
)


def summarize(runs: list[dict[str, Any]]) -> dict[str, float]:
    count = len(runs)
    versions = Counter(run["grade"].get("reward_version", 1) for run in runs)
    if len(versions) != 1:
        detail = ", ".join(f"reward_version {version}: {number} runs" for version, number in sorted(versions.items()))
        raise ValueError(f"mixed reward_version in one summary: {detail}")
    reward_version = next(iter(versions))

    def mean(values: list[float]) -> float:
        return sum(values) / count

    return {
        "n": count,
        "reward_version": reward_version,
        "objective": mean([run["grade"]["objective"] for run in runs]),
        "raw_reward": mean([run["grade"]["raw_reward"] for run in runs]),
        **{name: mean([run["grade"]["components"][name] for run in runs]) for name in COMPONENTS},
        "severe": mean([float(run["grade"]["severe"]) for run in runs]),
        "finish": mean([float(run["finished"]) for run in runs]),
        "steps": mean([float(run["steps"]) for run in runs]),
    }


def collect(
    rows: list[dict[str, Any]], baselines: list[str] | tuple[str, ...] = BASELINES, seed: int = 0
) -> dict[str, list[dict[str, Any]]]:
    """每一個基線在每一列上跑一局。"""
    return {name: [run_baseline(name, row, seed) for row in rows] for name in baselines}


def evaluate(runs: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, float]]]:
    """回 baseline → family（加上 all）→ 指標。"""
    table: dict[str, dict[str, dict[str, float]]] = {}
    for name, episodes in runs.items():
        by_family: dict[str, list[dict[str, Any]]] = {
            family: [run for run in episodes if run["family"] == family] for family in FAMILIES
        }
        table[name] = {family: summarize(group) for family, group in by_family.items() if group}
        table[name]["all"] = summarize(episodes)
    return table


def trajectory_record(run: dict[str, Any]) -> dict[str, Any]:
    """一局的軌跡檔：只有模型看得到的內容，加上分數。"""
    grade = run["grade"]
    return {
        "id": run["id"],
        "family": run["family"],
        "template": run["template"],
        "split": run["split"],
        "prompt": run["prompt"],
        "start": run["start"],
        "turns": run["turns"],
        "info": {
            "slices": {"family": run["family"], "template": run["template"]},
            "evidencego": {
                **grade["components"],
                "severe": float(grade["severe"]),
                "finished": float(run["finished"]),
                "raw_reward": grade["raw_reward"],
                "reward_version": grade["reward_version"],
            },
            "truncated": run["truncated"],
        },
        "objective": grade["objective"],
        "raw_reward": grade["raw_reward"],
    }


def markdown(table: dict[str, dict[str, dict[str, float]]]) -> str:
    columns = [family for family in FAMILIES if any(family in rows for rows in table.values())]
    lines: list[str] = []
    for metric, title, digits in TABLES:
        lines += [
            f"### {title}",
            "",
            "| 基線 | " + " | ".join(FAMILY_NAMES[family] for family in columns) + " | 平均 |",
            "|---|" + "---|" * (len(columns) + 1),
        ]
        for name, rows in table.items():
            cells = [f"{rows[family][metric]:.{digits}f}" for family in columns]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {rows['all'][metric]:.{digits}f} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="跑基線，每一個家族一行")
    parser.add_argument("--data", required=True, help="任務列的 jsonl")
    parser.add_argument("--baselines", default=",".join(BASELINES), help="逗號分開的基線名稱")
    parser.add_argument("--seed", type=int, default=0, help="random 基線的亂數種子")
    parser.add_argument("--limit", type=int, default=0, help="每一個（家族, 模板）格子最多幾條；0 是全部")
    parser.add_argument("--json", help="把整張表寫成 JSON")
    parser.add_argument("--markdown", help="把整張表寫成 Markdown")
    parser.add_argument("--save", help="把每一局的軌跡存成 jsonl")
    args = parser.parse_args(argv)
    names = [name.strip() for name in args.baselines.split(",")]
    unknown = [name for name in names if name not in BASELINES]
    if unknown:
        parser.error(f"不認識的基線 {unknown}；可用的有 {list(BASELINES)}")
    rows = list(scenario.iter_rows(args.data))
    if args.limit:  # 每一個（家族, 模板）格子最多留幾條
        kept: Counter = Counter()
        limited = []
        for row in rows:
            cell = (row["family"], row["template"])
            if kept[cell] < args.limit:
                kept[cell] += 1
                limited.append(row)
        rows = limited
    runs = collect(rows, names, args.seed)
    table = evaluate(runs)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as handle:
            for name, episodes in runs.items():
                for run in episodes:
                    handle.write(json.dumps({"baseline": name, **trajectory_record(run)}, ensure_ascii=False) + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    text = markdown(table)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
