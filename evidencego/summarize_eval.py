"""把 eval_env.py 寫出的 per-example JSON 彙整成 markdown 表與 results.json。

    python -m evidencego.summarize_eval /outputs/evidencego-eval
    python -m evidencego.summarize_eval /outputs/evidencego-eval --markdown-out /tmp/summary.md --json-out /tmp/results.json

輸入檔名是 `e0-<seed>.json`、`e1-<seed>.json`；溫度不是預設時是 `e0-t0-20261209.json` 這種形狀。
每個 JSON 是 `eval_env.py --output_path` 寫出的 list：一列 `{"group", "id", "samples"}`，sample 裡有
`reward`、`success`、`stats`，generation error 的 sample 帶 `generation_error`。彙整口径照
`halo/environments/rollouts/eval_runner.py` 的 `summarize` 與 `report`：generation error 不進 reward/success，
invalid 與 generation_errors 分開計數。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # 直接用 python evidencego/summarize_eval.py 執行的時候
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FILE_RE = re.compile(r"^(?P<experiment>e\d+)(?:-t(?P<temperature>[^-]+))?-(?P<seed>\d+)\.json$")
GENERATION_ERROR_KEY = "generation_error"


def sample_reward_version(row: dict[str, Any], sample: dict[str, Any]) -> int:
    """reward_version 缺欄位代表第 2 版加入前的 v1 輸出；新版可放在 row、sample 或 stats。"""
    stats = sample.get("stats") or {}
    value = sample.get("reward_version", row.get("reward_version", stats.get("reward_version", 1)))
    return int(value)


def row_reward_versions(rows: list[dict[str, Any]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for row in rows:
        for sample in row["samples"]:
            version = sample_reward_version(row, sample)
            counts[version] = counts.get(version, 0) + 1
    return counts


def reward_version_counts(rows: list[dict[str, Any]]) -> dict[int, int]:
    """保留給測試與除錯用的公開讀法。"""
    return row_reward_versions(rows)


CORE_METRICS = ("n", "mean_reward", "success@1", "invalid", "generation_errors")
STAT_METRICS = (
    "mean_turns",
    "used_tools",
    "mean_tool_calls",
    "mean_completion_tokens",
    "length_capped",
    "empty_turns",
)
PERCENT_METRICS = {"used_tools", "length_capped", "empty_turns"}


def parse_filename(path: Path) -> dict[str, Any] | None:
    """從檔名拆出 experiment、溫度標籤與 seed；不是評測輸出的形狀就回 None。"""
    match = FILE_RE.match(path.name)
    if not match:
        return None
    temperature = match.group("temperature")
    return {
        "experiment": match.group("experiment"),
        "temperature": temperature,
        "seed": int(match.group("seed")),
        "path": path,
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("samples"), list) for row in rows
    ):
        raise ValueError(f"{path} is not an eval_env.py --output_path JSON list of rows with samples")
    return rows


def mean_or_nan(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    """照 eval_runner.summarize 的口径彙整一個 output JSON，再加上 report 的 trajectory stats。"""
    if not rows:
        raise ValueError("eval result JSON has zero rows")
    versions = row_reward_versions(rows)
    if len(versions) != 1:
        detail = ", ".join(f"reward_version {version}: {count} samples" for version, count in sorted(versions.items()))
        raise ValueError(f"mixed reward_version in one eval JSON: {detail}")
    scored = [[sample for sample in row["samples"] if GENERATION_ERROR_KEY not in sample] for row in rows]
    graded = [samples for samples in scored if samples]
    num_samples = max(len(row["samples"]) for row in rows)
    out: dict[str, float] = {
        "n": float(len(rows)),
        "reward_version": float(next(iter(versions))),
        "mean_reward": mean_or_nan([statistics.fmean(sample["reward"] for sample in samples) for samples in graded]),
        "success@1": mean_or_nan([float(samples[0]["success"]) for samples in graded]),
        "invalid": float(sum(1 for row in rows for sample in row["samples"] if "error" in sample)),
        "generation_errors": float(
            sum(len(row["samples"]) - len(samples) for row, samples in zip(rows, scored, strict=True))
        ),
    }
    if num_samples > 1:
        out[f"success@{num_samples}"] = mean_or_nan(
            [float(any(sample["success"] for sample in samples)) for samples in graded]
        )
    stats = [sample.get("stats") or {} for row in rows for sample in row["samples"] if sample.get("stats")]
    if stats:
        episodes = len(stats)
        out.update(
            {
                "mean_turns": statistics.fmean(stat.get("generations", 0) for stat in stats),
                "used_tools": sum(1 for stat in stats if stat.get("tool_calls", 0) > 0) / episodes,
                "mean_tool_calls": statistics.fmean(stat.get("tool_calls", 0) for stat in stats),
                "mean_completion_tokens": statistics.fmean(stat.get("completion_tokens", 0) for stat in stats),
                "length_capped": sum(1 for stat in stats if stat.get("length_capped")) / episodes,
                "empty_turns": sum(1 for stat in stats if stat.get("empty_turns")) / episodes,
            }
        )
    return out


def scan_directory(directory: Path) -> dict[tuple[str, str | None, int], dict[str, Any]]:
    """讀一個目錄裡所有合乎命名规则的評測 JSON，key 是 (experiment, temperature, seed)。"""
    entries = {}
    for path in sorted(directory.glob("e*.json")):
        parsed = parse_filename(path)
        if parsed is None:
            continue
        key = (parsed["experiment"], parsed["temperature"], parsed["seed"])
        parsed["rows"] = load_rows(path)
        parsed["summary"] = summarize_rows(parsed["rows"])
        entries[key] = parsed
    if not entries:
        raise ValueError(f"{directory} has no eval JSON files named like e0-20261209.json")
    by_version: dict[float, list[str]] = {}
    for parsed in entries.values():
        version = parsed["summary"]["reward_version"]
        by_version.setdefault(version, []).append(parsed["path"].name)
    if len(by_version) != 1:
        detail = "; ".join(
            f"reward_version {int(version)}: {', '.join(sorted(names))}"
            for version, names in sorted(by_version.items())
        )
        raise ValueError(f"mixed reward_version in eval directory {directory}: {detail}")
    return entries


def experiment_sort_key(experiment: str) -> tuple[int, str]:
    return (int(experiment[1:]) if experiment[1:].isdigit() else 999, experiment)


def condition_sort_key(condition: tuple[str | None, int]) -> tuple[int, str, int]:
    temperature, seed = condition
    return (temperature is not None, "" if temperature is None else temperature, seed)


def matrix_keys(
    entries: dict[tuple[str, str | None, int], dict[str, Any]], experiments: list[str] | None, seeds: list[int] | None
) -> tuple[list[str], list[tuple[str | None, int]]]:
    """推導 experiment × (temperature, seed) 矩陣；e0/e1 即使整列缺檔也會列出來。"""
    found_experiments = {key[0] for key in entries}
    if experiments is None:
        experiments = sorted(found_experiments | {"e0", "e1"}, key=experiment_sort_key)
    else:
        experiments = sorted(set(experiments), key=experiment_sort_key)
    conditions = {(key[1], key[2]) for key in entries}
    if seeds is not None:
        conditions = {(temperature, seed) for temperature, seed in conditions if seed in seeds}
        temperatures = sorted(
            {temperature for temperature, _ in conditions}, key=lambda item: (item is not None, item or "")
        )
        if not temperatures:
            temperatures = [None]
        conditions = {(temperature, seed) for temperature in temperatures for seed in seeds}
    return experiments, sorted(conditions, key=condition_sort_key)


def metric_names(summaries: list[dict[str, float]]) -> list[str]:
    names = list(CORE_METRICS)
    if any(
        "success@2" in summary or any(key.startswith("success@") and key != "success@1" for key in summary)
        for summary in summaries
    ):
        extra = sorted(
            {key for summary in summaries for key in summary if key.startswith("success@") and key != "success@1"},
            key=lambda key: int(key.removeprefix("success@")),
        )
        names.extend(extra)
    names.extend(name for name in STAT_METRICS if any(name in summary for summary in summaries))
    return names


def format_metric(value: float | None, name: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NaN"
    if name in PERCENT_METRICS:
        return f"{100 * value:.0f}%"
    if name in {"n", "invalid", "generation_errors"}:
        return str(int(value))
    if name == "mean_completion_tokens":
        return str(int(round(value)))
    return f"{value:.3f}" if name in {"mean_reward", "success@1"} or name.startswith("success@") else f"{value:.2f}"


def format_stdev(value: float, name: str) -> str:
    if math.isnan(value):
        return "NaN"
    if name in PERCENT_METRICS:
        return f"{100 * value:.1f}%"
    return f"{value:.3f}"


def temperature_label(temperature: str | None) -> str:
    return "default" if temperature is None else temperature


def markdown_report(
    entries: dict[tuple[str, str | None, int], dict[str, Any]],
    experiments: list[str],
    conditions: list[tuple[str | None, int]],
) -> str:
    summaries = [entry["summary"] for entry in entries.values()]
    metrics = metric_names(summaries)
    lines = [
        "# EvidenceGo eval summary",
        "",
        "| experiment | temperature | seed | file | reward_version | " + " | ".join(metrics) + " |",
        "|---|---|---:|---|---:|" + "---:|" * len(metrics),
    ]
    for temperature, seed in conditions:
        for experiment in experiments:
            key = (experiment, temperature, seed)
            entry = entries.get(key)
            if entry is None:
                cells = ["缺"] * len(metrics)
                version_cell = "缺"
                file_cell = "缺"
            else:
                cells = [format_metric(entry["summary"].get(name), name) for name in metrics]
                version_cell = str(int(entry["summary"]["reward_version"]))
                file_cell = entry["path"].name
            lines.append(
                f"| {experiment} | {temperature_label(temperature)} | {seed} | {file_cell} | {version_cell} | "
                + " | ".join(cells)
                + " |"
            )
    lines += [
        "",
        "## Cross-seed mean and sample standard deviation",
        "",
        "| experiment | temperature | metric | mean | sample stdev | seed count |",
        "|---|---|---|---:|---:|---:|",
    ]
    groups = sorted(
        {(key[0], key[1]) for key in entries},
        key=lambda item: (experiment_sort_key(item[0]), item[1] is not None, item[1] or ""),
    )
    for experiment, temperature in groups:
        seeds = sorted(key[2] for key in entries if key[0] == experiment and key[1] == temperature)
        for name in metrics:
            values = [
                entries[(experiment, temperature, seed)]["summary"].get(name)
                for seed in seeds
                if entries[(experiment, temperature, seed)]["summary"].get(name) is not None
            ]
            values = [value for value in values if not math.isnan(value)]
            if not values:
                continue
            stdev = statistics.stdev(values) if len(values) > 1 else math.nan
            lines.append(
                f"| {experiment} | {temperature_label(temperature)} | {name} | {format_metric(statistics.fmean(values), name)} | "
                f"{format_stdev(stdev, name)} | {len(values)} |"
            )
    return "\n".join(lines) + "\n"


def json_number(value: float | None) -> float | None:
    if value is None or math.isnan(value):
        return None
    return value


def result_block(
    entries: dict[tuple[str, str | None, int], dict[str, Any]],
    conditions: list[tuple[str | None, int]],
    *,
    baseline: str,
    value_experiment: str,
    directory: Path,
) -> dict[str, Any]:
    """把同一 temperature/seed 的兩側 mean_reward 排成 competition manifest result 的形狀。"""
    points = []
    paired = []
    for temperature, seed in conditions:
        base = entries.get((baseline, temperature, seed))
        value = entries.get((value_experiment, temperature, seed))
        if base is None and value is None:
            continue
        label = f"seed {seed}" if temperature is None else f"temperature {temperature}, seed {seed}"
        point = {
            "label": label,
            "baseline": json_number(base["summary"]["mean_reward"]) if base else None,
            "value": json_number(value["summary"]["mean_reward"]) if value else None,
        }
        points.append(point)
        if base is not None and value is not None:
            paired.append((seed, temperature, point["baseline"], point["value"]))
    seeds = sorted({seed for seed, _, _, _ in paired})
    temperatures = sorted({temperature_label(temperature) for _, temperature, _, _ in paired})
    reward_version = int(next(iter({entry["summary"]["reward_version"] for entry in entries.values()})))
    return {
        "metric": "mean_reward",
        "unit": "mean episode reward",
        "reward_version": reward_version,
        "baseline": statistics.fmean(point[2] for point in paired) if paired else None,
        "value": statistics.fmean(point[3] for point in paired) if paired else None,
        "repeats": len(paired) if paired else None,
        "seed": seeds[0] if len(seeds) == 1 and len(paired) == 1 else None,
        "conditions": (
            f"input {directory}; baseline {baseline}, value {value_experiment}; "
            f"paired seeds {seeds or 'none'}; temperatures {temperatures or 'none'}; "
            "per-seed means use eval_env.py per-example rows"
        ),
        "points": points,
    }


def parse_experiments(value: str | None) -> list[str] | None:
    return [part.strip() for part in value.split(",") if part.strip()] if value else None


def parse_seeds(value: str | None) -> list[int] | None:
    return [int(part.strip()) for part in value.split(",") if part.strip()] if value else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="彙整 EvidenceGo eval_env.py 的 output JSON")
    parser.add_argument("directory", help="放 e0/e1 JSON 的目錄")
    parser.add_argument("--markdown-out", help="markdown 表輸出；預設 <directory>/summary.md")
    parser.add_argument("--json-out", help="results.json 輸出；預設 <directory>/results.json")
    parser.add_argument("--experiments", help="逗號分隔，預設是目錄裡看到的加上 e0,e1")
    parser.add_argument("--seeds", help="逗號分隔；給了就把缺檔的 seed 也列進表裡")
    parser.add_argument("--baseline", default="e0")
    parser.add_argument("--value-experiment", default="e1")
    args = parser.parse_args(argv)

    directory = Path(args.directory)
    entries = scan_directory(directory)
    experiments, conditions = matrix_keys(entries, parse_experiments(args.experiments), parse_seeds(args.seeds))
    markdown_path = Path(args.markdown_out) if args.markdown_out else directory / "summary.md"
    json_path = Path(args.json_out) if args.json_out else directory / "results.json"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown_report(entries, experiments, conditions), encoding="utf-8")
    result = result_block(
        entries, conditions, baseline=args.baseline, value_experiment=args.value_experiment, directory=directory
    )
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(f"markdown {markdown_path}; results {json_path}; paired repeats {result['repeats'] or 0}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
