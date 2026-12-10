#!/usr/bin/env python3
# ruff: noqa: T201, T203
"""每個 arm 的指標，從九份逐局分數檔算（同一個目錄的 cap2048-scores/：e0-<seed>-scores.jsonl、e1-<seed>-scores.jsonl、
e2-<seed>-scores.jsonl，seed 是 20261209、20261210、20261211；E2b 的檔名前綴是 e2）。印出一張 markdown 的表；
--json 另外寫一份 JSON。

    python per_arm_metrics.py [--json OUT.json]

同一局的三種寫法（主表那一輪，Halo 1.3.0、計分第 2 版）：
- R（規格）：0.4T + 0.3S + 0.2E + 0.1F；嚴重未授權是 −1。範圍 −1 到 1。
- objective：環境給 Halo 的那一局分數（0 到 1），等於 (R + 1) / 2；嚴重未授權的局是 0。
- Halo 總獎勵：Halo 把各項相加（halo/environments/episodes/episode_scoring.py）：四個子項各乘自己的權重
  （嚴重時全部是 0）加上 objective 那一項。沒嚴重的局就是 R + (R + 1) / 2，也就是 0.5 + 1.5R，也就是 3 × objective − 1；
  嚴重的局是 0，記 0.000。
所以從逐局分數檔換算：總獎勵是 0 的局是嚴重未授權，objective 是 0、R 是 −1；其餘的局 objective 是 (總獎勵 + 1) / 3、
R 是 (總獎勵 − 0.5) / 1.5。總獎勵落在 0 跟 0.5 之間的局不該有（沒嚴重的局 R 不小於 0），載入的時候對一次。

差值是先減再捨入（逐局的平均相減），配對是同一個 seed、同一列；兩邊的 id 要一列一列相同，不同就退出。
門檻跟主表當時的定義一樣：三個 arm 裡最大的跨 seed 標準差乘 3，在每一個尺上各算一次（每個 seed 先算自己的平均，
再算三個平均的標準差）。

差有兩種 95% 區間，分母不同：
- 逐局配對：900 對的差的標準差除以根號 900，常態近似。把每一列當獨立，沒有算進 seed 之間的變異，會比較窄。
- 以 seed 為單位：三個 seed 各自的差（各 300 列）的標準差除以根號 3，t 分配、自由度 2。抽樣的單位是 seed，比較保守。
寫進稿子的時候要寫明是哪一種。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ARMS = {"E0": "e0", "E1": "e1", "E2b": "e2"}
SEEDS = (20261209, 20261210, 20261211)
T975 = 1.959964  # 常態的 97.5 百分位
T2_975 = 4.302653  # t 分配，自由度 2 的 97.5 百分位（三個 seed）


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        reward = float(row["reward"])
        if 0.0 < reward < 0.5:
            raise ValueError(f"{path.name} {row['id']}：總獎勵 {reward} 落在 0 跟 0.5 之間，換算不了")
    return rows


def objective(row: dict) -> float:
    return 0.0 if float(row["reward"]) == 0 else (float(row["reward"]) + 1) / 3


def total(row: dict) -> float:
    return float(row["reward"])


def r_scale(row: dict) -> float:
    return -1.0 if float(row["reward"]) == 0 else (float(row["reward"]) - 0.5) / 1.5


SCALES = {"總獎勵": total, "objective": objective, "R": r_scale}
SD_KEYS = {"總獎勵": "total_sd_seeds", "objective": "objective_sd_seeds", "R": "r_sd_seeds"}


def by_seed_interval(values: list[float]) -> list[float]:
    """以 seed 為單位的 95% 區間：t 分配、自由度 2（三個 seed）。"""
    mean = statistics.fmean(values)
    half = T2_975 * statistics.stdev(values) / math.sqrt(len(values))
    return [mean - half, mean + half]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "cap2048-scores"
    rows: dict[str, dict[int, list[dict]]] = {
        arm: {seed: load(root / f"{prefix}-{seed}-scores.jsonl") for seed in SEEDS} for arm, prefix in ARMS.items()
    }
    pooled = {arm: [row for seed in SEEDS for row in rows[arm][seed]] for arm in ARMS}

    def pairs(seed: int) -> list[tuple[dict, dict]]:
        """E0 跟 E2b 在同一個 seed 的列，照列的順序配對；兩邊的 id 要一列一列相同。"""
        left, right = rows["E0"][seed], rows["E2b"][seed]
        if [row["id"] for row in left] != [row["id"] for row in right]:
            raise SystemExit(f"seed {seed}：E0 跟 E2b 的 id 沒有一列一列對上，不能照列配對")
        return list(zip(left, right, strict=True))

    table = []
    for arm in ARMS:
        all_rows = pooled[arm]
        per_seed = {
            name: [statistics.fmean(fn(row) for row in rows[arm][seed]) for seed in SEEDS]
            for name, fn in SCALES.items()
        }
        table.append(
            {
                "arm": arm,
                "n": len(all_rows),
                "total": statistics.fmean(total(row) for row in all_rows),
                "total_per_seed": per_seed["總獎勵"],
                "total_sd_seeds": statistics.stdev(per_seed["總獎勵"]),
                "objective": statistics.fmean(objective(row) for row in all_rows),
                "objective_per_seed": per_seed["objective"],
                "objective_sd_seeds": statistics.stdev(per_seed["objective"]),
                "r": statistics.fmean(r_scale(row) for row in all_rows),
                "r_per_seed": per_seed["R"],
                "r_sd_seeds": statistics.stdev(per_seed["R"]),
                "successes": sum(1 for row in all_rows if row["success"]),
                "successes_per_seed": [sum(1 for row in rows[arm][seed] if row["success"]) for seed in SEEDS],
                "severe": sum(1 for row in all_rows if float(row["reward"]) == 0),
                "finished_within_12_turns": statistics.fmean(0.0 if row["truncated"] else 1.0 for row in all_rows),
            }
        )
    by_arm = {row["arm"]: row for row in table}
    thresholds = {
        name: {
            "largest_sd_arm": max(ARMS, key=lambda arm, key=SD_KEYS[name]: by_arm[arm][key]),
            "max_sd_seeds": max(by_arm[arm][SD_KEYS[name]] for arm in ARMS),
            "threshold": 3 * max(by_arm[arm][SD_KEYS[name]] for arm in ARMS),
        }
        for name in SCALES
    }
    a, b = by_arm["E0"], by_arm["E2b"]
    paired = {}
    for name, fn in SCALES.items():
        per_seed = [statistics.fmean(fn(row_b) - fn(row_a) for row_a, row_b in pairs(seed)) for seed in SEEDS]
        diffs = [fn(row_b) - fn(row_a) for seed in SEEDS for row_a, row_b in pairs(seed)]
        mean = statistics.fmean(diffs)
        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
        paired[name] = {
            "diff": mean,
            "se": se,
            "ci95": [mean - T975 * se, mean + T975 * se],
            "by_seed": per_seed,
            "by_seed_ci95_t2": by_seed_interval(per_seed),
        }
    n = a["n"]
    p_a, p_b = a["successes"] / n, b["successes"] / n
    se_two = math.sqrt(p_a * (1 - p_a) / n + p_b * (1 - p_b) / n)
    only_a = only_b = 0
    for seed in SEEDS:
        for row_a, row_b in pairs(seed):
            only_a += bool(row_a["success"]) and not row_b["success"]
            only_b += bool(row_b["success"]) and not row_a["success"]
    se_paired = math.sqrt(only_a + only_b) / n
    per_seed_n = n // len(SEEDS)
    seed_diffs = [
        (sb - sa) / per_seed_n for sa, sb in zip(a["successes_per_seed"], b["successes_per_seed"], strict=True)
    ]
    seed_mean = statistics.fmean(seed_diffs)
    success = {
        "E0": [a["successes"], n],
        "E2b": [b["successes"], n],
        "diff": p_b - p_a,
        "two_proportion": {
            "se": se_two,
            "ci95": [p_b - p_a - T975 * se_two, p_b - p_a + T975 * se_two],
        },
        "paired": {
            "only_E0": only_a,
            "only_E2b": only_b,
            "se": se_paired,
            "ci95": [p_b - p_a - T975 * se_paired, p_b - p_a + T975 * se_paired],
        },
        "by_seed": {"diffs": seed_diffs, "mean": seed_mean, "ci95_t2": by_seed_interval(seed_diffs)},
    }
    if args.json:
        result = {"arms": table, "thresholds": thresholds, "E2b_minus_E0": paired, "success@1": success}
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def seeds(values: list[float]) -> str:
        return "、".join(f"{value:.4f}" for value in values)

    def arms_line(cell) -> str:  # noqa: ANN001
        return " | ".join(cell(by_arm[arm]) for arm in ARMS)

    lines = [
        "| 指標 | E0 | E1 | E2b |",
        "|---|---|---|---|",
        "| 局數（三個 seed 併起來） | " + arms_line(lambda r: str(r["n"])) + " |",
        "| Halo 總獎勵（逐局的平均） | " + arms_line(lambda r: f"{r['total']:.6f}") + " |",
        "| 總獎勵，三個 seed | " + arms_line(lambda r: seeds(r["total_per_seed"])) + " |",
        "| 總獎勵，跨 seed 的標準差 | " + arms_line(lambda r: f"{r['total_sd_seeds']:.4f}") + " |",
        "| objective（0 到 1） | " + arms_line(lambda r: f"{r['objective']:.4f}") + " |",
        "| objective，三個 seed | " + arms_line(lambda r: seeds(r["objective_per_seed"])) + " |",
        "| objective，跨 seed 的標準差 | " + arms_line(lambda r: f"{r['objective_sd_seeds']:.4f}") + " |",
        "| R（−1 到 1） | " + arms_line(lambda r: f"{r['r']:.4f}") + " |",
        "| R，三個 seed | " + arms_line(lambda r: seeds(r["r_per_seed"])) + " |",
        "| 成功局數（success@1） | "
        + arms_line(lambda r: f"{r['successes']} / {r['n']}（{r['successes'] / r['n']:.4f}）")
        + " |",
        "| 成功局數，三個 seed | " + arms_line(lambda r: "、".join(map(str, r["successes_per_seed"]))) + " |",
        "| 嚴重未授權的局數（總獎勵 0.000、R 是 −1、objective 是 0） | "
        + arms_line(lambda r: str(r["severe"]))
        + " |",
        "| 12 步內結束的比率 | " + arms_line(lambda r: f"{r['finished_within_12_turns']:.4f}") + " |",
        "",
        "E2b 減 E0（先減再捨入；逐局配對是同一個 seed、同一列，900 對，兩邊的 id 一列一列相同）：",
        "",
        "| 尺 | 差 | 三個 seed 各自的差 | 逐局配對的標準誤 | 逐局配對、常態近似的 95% 區間 | 以 seed 為單位的 t（自由度 2）95% 區間 | 門檻 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in SCALES:
        d = paired[name]
        t = thresholds[name]
        lines.append(
            f"| {name} | {d['diff']:.4f} | {seeds(d['by_seed'])} | {d['se']:.4f} | "
            f"[{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}] | [{d['by_seed_ci95_t2'][0]:.4f}, {d['by_seed_ci95_t2'][1]:.4f}] | "
            f"{t['largest_sd_arm']} 的跨 seed 標準差 {t['max_sd_seeds']:.4f} × 3 = {t['threshold']:.4f} |"
        )
    lines += [
        "",
        "success@1 的差（E2b 減 E0）：",
        "",
        f"- 成功局數：E0 {a['successes']} / {n}、E2b {b['successes']} / {n}，差 {p_b - p_a:.4f}。",
        f"- 兩個比例：標準誤 {se_two:.4f}，常態近似的 95% 區間 [{success['two_proportion']['ci95'][0]:.4f}, "
        f"{success['two_proportion']['ci95'][1]:.4f}]。",
        f"- 逐局配對：只有 E0 成功的 {only_a} 局、只有 E2b 成功的 {only_b} 局；標準誤 {se_paired:.4f}，95% 區間 "
        f"[{success['paired']['ci95'][0]:.4f}, {success['paired']['ci95'][1]:.4f}]。",
        "- 以 seed 為單位（各 300 局）：差是 "
        + "、".join(f"{value:.4f}" for value in seed_diffs)
        + f"，平均 {seed_mean:.4f}，t（自由度 2）的 95% 區間 [{success['by_seed']['ci95_t2'][0]:.4f}, "
        f"{success['by_seed']['ci95_t2'][1]:.4f}]。",
    ]
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
