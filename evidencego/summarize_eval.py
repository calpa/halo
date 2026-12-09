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
REQUIRED_MAIN_SEEDS = (20261209, 20261210, 20261211)
FAILED_ROW_REWARD = 0.5  # R=0 對應 Halo 總獎勵 0.5 + 1.5R
DEFAULT_MAX_FAILED_ROWS = 30


def is_scored_sample(sample: dict[str, Any]) -> bool:
    """有分數的 sample：不是 generation error，而且真的帶 reward。"""
    return GENERATION_ERROR_KEY not in sample and sample.get("reward") is not None


def explicit_sample_reward_version(row: dict[str, Any], sample: dict[str, Any]) -> int | None:
    """實際寫出的版本：軌跡的 evidencego info、sample、row 或 stats；沒寫回 None。"""
    trajectory = sample.get("trajectory") or {}
    info = trajectory.get("info") or {}
    evidencego = info.get("evidencego") or {}
    stats = sample.get("stats") or {}
    if "reward_version" in evidencego:
        return int(evidencego["reward_version"])
    if "reward_version" in sample:
        return int(sample["reward_version"])
    if "reward_version" in row:
        return int(row["reward_version"])
    if "reward_version" in stats:
        return int(stats["reward_version"])
    return None


def sample_reward_version(row: dict[str, Any], sample: dict[str, Any]) -> int:
    """reward_version 缺欄位代表第 2 版加入前的 v1 輸出；新版可放在軌跡的 evidencego info、row、sample 或 stats。"""
    version = explicit_sample_reward_version(row, sample)
    return version if version is not None else 1


def row_reward_versions(rows: list[dict[str, Any]]) -> dict[int, int]:
    """只數有分數的 sample；生產失敗的佔位只有列上明寫版本時才計入。"""
    counts: dict[int, int] = {}
    for row in rows:
        for sample in row["samples"]:
            version = (
                sample_reward_version(row, sample)
                if is_scored_sample(sample)
                else explicit_sample_reward_version(row, sample)
            )
            if version is not None:
                counts[version] = counts.get(version, 0) + 1
    return counts


def reward_version_counts(rows: list[dict[str, Any]]) -> dict[int, int]:
    """保留給測試與除錯用的公開讀法。"""
    return row_reward_versions(rows)


CORE_METRICS = ("n", "scored_n", "failed_n", "mean_reward", "success@1", "invalid", "generation_errors")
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


def scored_samples(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [sample for sample in row["samples"] if is_scored_sample(sample)]


def effective_reward(sample: dict[str, Any]) -> float:
    return float(sample["reward"]) if is_scored_sample(sample) else FAILED_ROW_REWARD


def effective_success(sample: dict[str, Any]) -> bool:
    return bool(sample["success"]) if is_scored_sample(sample) else False


def failed_row_ids(rows: list[dict[str, Any]]) -> list[str]:
    return sorted(str(row["id"]) for row in rows if not scored_samples(row))


def scored_mean_by_row(rows: list[dict[str, Any]]) -> dict[str, float]:
    """每一列 id 對到它有分數 sample 的平均 reward；id 缺漏或重複就不能做配對。"""
    scores: dict[str, float] = {}
    seen: set[str] = set()
    for row in rows:
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("eval row is missing a nonempty string id")
        if row_id in seen:
            raise ValueError(f"duplicate eval row id: {row_id}")
        seen.add(row_id)
        samples = scored_samples(row)
        if samples:
            scores[row_id] = statistics.fmean(sample["reward"] for sample in samples)
    return scores


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    """照 eval_runner.summarize 的口径彙整一個 output JSON，並把有分數與生產失敗的列數寫出來。"""
    if not rows:
        raise ValueError("eval result JSON has zero rows")
    versions = row_reward_versions(rows)
    if len(versions) > 1:
        detail = ", ".join(f"reward_version {version}: {count} samples" for version, count in sorted(versions.items()))
        raise ValueError(f"mixed reward_version in one eval JSON: {detail}")
    scored = [scored_samples(row) for row in rows]
    graded = [samples for samples in scored if samples]
    num_samples = max(len(row["samples"]) for row in rows)
    out: dict[str, float] = {
        "n": float(len(rows)),
        "scored_n": float(len(graded)),
        "failed_n": float(len(rows) - len(graded)),
        "reward_version": float(next(iter(versions))) if versions else None,
        "mean_reward": statistics.fmean(
            statistics.fmean(effective_reward(sample) for sample in row["samples"]) for row in rows
        ),
        "success@1": statistics.fmean(float(effective_success(row["samples"][0])) for row in rows),
        "invalid": float(sum(1 for row in rows for sample in row["samples"] if "error" in sample)),
        "generation_errors": float(
            sum(len(row["samples"]) - len(samples) for row, samples in zip(rows, scored, strict=True))
        ),
    }
    if num_samples > 1:
        out[f"success@{num_samples}"] = statistics.fmean(
            float(any(effective_success(sample) for sample in row["samples"])) for row in rows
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


def canonical_temperature(temperature: str | None) -> str:
    """溫度按實際值 canonicalize；檔名省略代表主表的 0.7，跟顯式 -t0.7 相同。"""
    if temperature is None:
        return "0.7"
    try:
        return format(float(temperature), ".15g")
    except ValueError:
        return temperature


def scan_directory(directory: Path) -> dict[tuple[str, str | None, int], dict[str, Any]]:
    """讀一個目錄裡所有合乎命名规则的評測 JSON，key 是 (experiment, temperature, seed)。"""
    entries = {}
    for path in sorted(directory.glob("e*.json")):
        parsed = parse_filename(path)
        if parsed is None:
            continue
        key = (parsed["experiment"], canonical_temperature(parsed["temperature"]), parsed["seed"])
        if key in entries:
            raise ValueError(
                f"duplicate effective temperature {key[1]} for {key[0]} seed {key[2]}: "
                f"{entries[key]['path'].name} and {path.name}"
            )
        parsed["rows"] = load_rows(path)
        parsed["summary"] = summarize_rows(parsed["rows"])
        entries[key] = parsed
    if not entries:
        raise ValueError(f"{directory} has no eval JSON files named like e0-20261209.json")
    by_version: dict[float, list[str]] = {}
    for parsed in entries.values():
        version = parsed["summary"]["reward_version"]
        if version is not None:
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
            temperatures = ["0.7"]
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
    if name in {"n", "scored_n", "failed_n", "invalid", "generation_errors"}:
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
    return "0.7" if temperature is None else temperature


def pair_comparison(base_rows: list[dict[str, Any]] | None, value_rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    """用列 id 對齊 baseline 與 value；平均只用兩邊都有分數的共同列。"""
    base_scores = scored_mean_by_row(base_rows) if base_rows is not None else {}
    value_scores = scored_mean_by_row(value_rows) if value_rows is not None else {}
    common_ids = sorted(set(base_scores) & set(value_scores))
    return {
        "common_ids": common_ids,
        "common_n": len(common_ids),
        "baseline_excluded_ids": sorted(set(base_scores) - set(common_ids)),
        "value_excluded_ids": sorted(set(value_scores) - set(common_ids)),
        "baseline_scored_ids": sorted(base_scores),
        "value_scored_ids": sorted(value_scores),
        "baseline_mean_reward": mean_or_nan([base_scores[row_id] for row_id in common_ids]),
        "value_mean_reward": mean_or_nan([value_scores[row_id] for row_id in common_ids]),
    }


def markdown_ids(ids: list[str]) -> str:
    return "無" if not ids else ",".join(ids)


def markdown_report(
    entries: dict[tuple[str, str | None, int], dict[str, Any]],
    experiments: list[str],
    conditions: list[tuple[str | None, int]],
    *,
    baseline: str = "e0",
    value_experiment: str = "e1",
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
                version = entry["summary"]["reward_version"]
                version_cell = "不明" if version is None else str(int(version))
                file_cell = entry["path"].name
            lines.append(
                f"| {experiment} | {temperature_label(temperature)} | {seed} | {file_cell} | {version_cell} | "
                + " | ".join(cells)
                + " |"
            )
    lines += [
        "",
        "## Rows by family",
        "",
        "| experiment | temperature | seed | family | n | scored_n | failed_n | mean_reward | success@1 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for temperature, seed in conditions:
        for experiment in experiments:
            entry = entries.get((experiment, temperature, seed))
            if entry is None:
                continue
            families: dict[str, list[dict[str, Any]]] = {}
            for row in entry["rows"]:
                families.setdefault(str(row.get("group")), []).append(row)
            for family in sorted(families):
                summary = summarize_rows(families[family])
                lines.append(
                    f"| {experiment} | {temperature_label(temperature)} | {seed} | {family} | "
                    f"{int(summary['n'])} | {int(summary['scored_n'])} | {int(summary['failed_n'])} | "
                    f"{format_metric(summary['mean_reward'], 'mean_reward')} | {format_metric(summary['success@1'], 'success@1')} |"
                )
    lines += [
        "",
        "## Generation failed rows by arm",
        "",
        "| experiment | temperature | seed | failed_n | failed_ids |",
        "|---|---|---:|---:|---|",
    ]
    for temperature, seed in conditions:
        for experiment in experiments:
            entry = entries.get((experiment, temperature, seed))
            if entry is None:
                continue
            ids = failed_row_ids(entry["rows"])
            lines.append(
                f"| {experiment} | {temperature_label(temperature)} | {seed} | {len(ids)} | {markdown_ids(ids)} |"
            )
    lines += [
        "",
        "## Diagnostics: baseline/value comparison on common scored rows (not official numbers)",
        "",
        "| temperature | seed | common_n | baseline_excluded_n | baseline_excluded_ids | value_excluded_n | value_excluded_ids | baseline mean_reward | value mean_reward |",
        "|---|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for temperature, seed in conditions:
        base = entries.get((baseline, temperature, seed))
        value = entries.get((value_experiment, temperature, seed))
        if base is None and value is None:
            continue
        comparison = pair_comparison(
            base["rows"] if base is not None else None,
            value["rows"] if value is not None else None,
        )
        lines.append(
            f"| {temperature_label(temperature)} | {seed} | {comparison['common_n']} | "
            f"{len(comparison['baseline_excluded_ids'])} | {markdown_ids(comparison['baseline_excluded_ids'])} | "
            f"{len(comparison['value_excluded_ids'])} | {markdown_ids(comparison['value_excluded_ids'])} | "
            f"{format_metric(comparison['baseline_mean_reward'], 'mean_reward')} | "
            f"{format_metric(comparison['value_mean_reward'], 'mean_reward')} |"
        )
    lines += [
        "",
        "## Cross-seed mean and sample standard deviation",
        "",
        "| experiment | temperature | metric | mean | sample stdev | seed count | scored_n by seed | failed_n by seed |",
        "|---|---|---|---:|---:|---:|---|---|",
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
            scored_counts = ",".join(
                str(int(entries[(experiment, temperature, seed)]["summary"]["scored_n"])) for seed in seeds
            )
            failed_counts = ",".join(
                str(int(entries[(experiment, temperature, seed)]["summary"]["failed_n"])) for seed in seeds
            )
            lines.append(
                f"| {experiment} | {temperature_label(temperature)} | {name} | {format_metric(statistics.fmean(values), name)} | "
                f"{format_stdev(stdev, name)} | {len(values)} | {scored_counts} | {failed_counts} |"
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
    role: str = "main",
    max_failed_rows: int = DEFAULT_MAX_FAILED_ROWS,
) -> dict[str, Any]:
    """正式數字把生產失敗列記 R=0；共同列配對只放 diagnostics。"""
    temperatures = {temperature for temperature, _ in conditions}
    if len(temperatures) > 1:
        raise ValueError(
            "result_block accepts one temperature at a time; main and reference results must not be merged"
        )
    temperature = next(iter(temperatures), None)
    eval_seeds = list(REQUIRED_MAIN_SEEDS) if role == "main" else sorted({seed for _, seed in conditions})
    missing: list[str] = []
    points: list[dict[str, Any]] = []
    diagnostic_points: list[dict[str, Any]] = []
    paired: list[tuple[int, float, float]] = []
    side_entries = []

    for seed in eval_seeds:
        base = entries.get((baseline, temperature, seed))
        value = entries.get((value_experiment, temperature, seed))
        side_entries.extend(entry for entry in (base, value) if entry is not None)
        if base is None:
            missing.append(f"missing {baseline} seed {seed} at temperature {temperature_label(temperature)}")
        if value is None:
            missing.append(f"missing {value_experiment} seed {seed} at temperature {temperature_label(temperature)}")
        if base is None and value is None:
            continue

        base_failed = failed_row_ids(base["rows"]) if base is not None else []
        value_failed = failed_row_ids(value["rows"]) if value is not None else []
        for arm, entry, ids in ((baseline, base, base_failed), (value_experiment, value, value_failed)):
            if entry is not None and len(ids) > max_failed_rows:
                missing.append(
                    f"seed {seed}: {arm} has {len(ids)} generation failed rows, over limit {max_failed_rows}"
                )
        comparison = pair_comparison(
            base["rows"] if base is not None else None, value["rows"] if value is not None else None
        )
        points.append(
            {
                "label": f"temperature {temperature_label(temperature)}, seed {seed}",
                "baseline_mean_reward": json_number(base["summary"]["mean_reward"]) if base is not None else None,
                "value_mean_reward": json_number(value["summary"]["mean_reward"]) if value is not None else None,
                "baseline_failed_n": len(base_failed),
                "baseline_failed_ids": base_failed,
                "value_failed_n": len(value_failed),
                "value_failed_ids": value_failed,
            }
        )
        diagnostic_points.append(
            {
                "label": f"temperature {temperature_label(temperature)}, seed {seed}",
                "baseline_mean_reward_on_common": json_number(comparison["baseline_mean_reward"]),
                "value_mean_reward_on_common": json_number(comparison["value_mean_reward"]),
                "common_n": comparison["common_n"],
                "baseline_excluded_n": len(comparison["baseline_excluded_ids"]),
                "baseline_excluded_ids": comparison["baseline_excluded_ids"],
                "value_excluded_n": len(comparison["value_excluded_ids"]),
                "value_excluded_ids": comparison["value_excluded_ids"],
            }
        )
        if base is not None and value is not None:
            paired.append((seed, base["summary"]["mean_reward"], value["summary"]["mean_reward"]))

    if not eval_seeds:
        missing.append(f"no evaluation seeds at temperature {temperature_label(temperature)}")
    versions = {
        int(entry["summary"]["reward_version"])
        for entry in side_entries
        if entry["summary"]["reward_version"] is not None
    }
    unknown_version_files = sorted(
        entry["path"].name for entry in side_entries if entry["summary"]["reward_version"] is None
    )
    if unknown_version_files:
        missing.append(f"missing reward_version in {', '.join(unknown_version_files)}")
    if not side_entries:
        missing.append("no baseline/value eval files for this result")
    elif not versions and not unknown_version_files:
        missing.append("no scored samples carry a reward_version")
    elif versions != {2}:
        detail = ", ".join(str(version) for version in sorted(versions)) or "none"
        missing.append(f"reward_version must be exactly 2 on both sides; saw {detail}")

    complete = not missing and len(paired) == len(eval_seeds)
    seeds = sorted(seed for seed, _, _ in paired)
    block: dict[str, Any] = {
        "role": role,
        "status": "complete" if complete else "incomplete",
        "temperature": temperature_label(temperature),
        "metric": "mean_reward",
        "unit": "mean episode reward",
        "reward_version": 2
        if versions == {2} and not unknown_version_files
        else (sorted(versions)[0] if len(versions) == 1 else None),
        "repeats": len(paired),
        "seed": seeds[0] if len(seeds) == 1 and len(paired) == 1 else None,
        "conditions": (
            f"input {directory}; baseline {baseline}, value {value_experiment}; "
            f"temperature {temperature_label(temperature)}; eval seeds {eval_seeds or 'none'}; "
            f"generation failed rows count as reward {FAILED_ROW_REWARD}; max failed rows {max_failed_rows}"
        ),
        "points": points,
        "diagnostics": {"common_scored_row_points": diagnostic_points},
    }
    if missing:
        block["missing"] = missing
    if complete:
        block["baseline"] = statistics.fmean(point[1] for point in paired)
        block["value"] = statistics.fmean(point[2] for point in paired)
    return block


def result_document(
    entries: dict[tuple[str, str | None, int], dict[str, Any]],
    conditions: list[tuple[str | None, int]],
    *,
    baseline: str,
    value_experiment: str,
    directory: Path,
    max_failed_rows: int = DEFAULT_MAX_FAILED_ROWS,
) -> dict[str, Any]:
    """主表固定是溫度 0.7 的三個 seed；其他溫度各自是 reference，不跟主表平均。"""
    main_conditions = [(temperature, seed) for temperature, seed in conditions if temperature == "0.7"]
    if not main_conditions:
        main_conditions = [("0.7", seed) for seed in REQUIRED_MAIN_SEEDS]
    main = result_block(
        entries,
        main_conditions,
        baseline=baseline,
        value_experiment=value_experiment,
        directory=directory,
        role="main",
        max_failed_rows=max_failed_rows,
    )
    references = []
    for temperature in sorted({temperature for temperature, _ in conditions if temperature != "0.7"}):
        reference_conditions = [(item, seed) for item, seed in conditions if item == temperature]
        references.append(
            result_block(
                entries,
                reference_conditions,
                baseline=baseline,
                value_experiment=value_experiment,
                directory=directory,
                role="reference",
                max_failed_rows=max_failed_rows,
            )
        )
    return {**main, "references": references}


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
    parser.add_argument("--max-failed-rows", type=int, default=DEFAULT_MAX_FAILED_ROWS)
    parser.add_argument("--expect-rows", type=int, default=None)
    args = parser.parse_args(argv)

    directory = Path(args.directory)
    entries = scan_directory(directory)
    if args.expect_rows is not None:
        wrong = {
            entry["path"].name: len(entry["rows"])
            for entry in entries.values()
            if len(entry["rows"]) != args.expect_rows
        }
        if wrong:
            detail = ", ".join(f"{name}: {count} rows" for name, count in sorted(wrong.items()))
            raise ValueError(f"expected {args.expect_rows} rows in every eval file; saw {detail}")
    experiments, conditions = matrix_keys(entries, parse_experiments(args.experiments), parse_seeds(args.seeds))
    markdown_path = Path(args.markdown_out) if args.markdown_out else directory / "summary.md"
    json_path = Path(args.json_out) if args.json_out else directory / "results.json"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        markdown_report(
            entries,
            experiments,
            conditions,
            baseline=args.baseline,
            value_experiment=args.value_experiment,
        ),
        encoding="utf-8",
    )
    result = result_document(
        entries,
        conditions,
        baseline=args.baseline,
        value_experiment=args.value_experiment,
        directory=directory,
        max_failed_rows=args.max_failed_rows,
    )
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"markdown {markdown_path}; results {json_path}; main status {result['status']}; paired repeats {result['repeats']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
