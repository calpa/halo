"""eval output 彙整：檔名、Halo 口径的指標、缺檔與 results.json。"""

import json
import math

import pytest

from evidencego import summarize_eval


def sample(reward, success, *, generations=2, tool_calls=1, completion_tokens=10, reward_version=None):
    return {
        "reward": reward,
        **({"reward_version": reward_version} if reward_version is not None else {}),
        "success": success,
        "stats": {
            "generations": generations,
            "tool_calls": tool_calls,
            "completion_tokens": completion_tokens,
            "length_capped": False,
            "empty_turns": 0,
        },
    }


def write_rows(path, reward, success, reward_version=None):
    rows = [{"group": "normal", "id": "row-1", "samples": [sample(reward, success, reward_version=reward_version)]}]
    path.write_text(json.dumps(rows), encoding="utf-8")


def test_parse_filename_with_and_without_temperature(tmp_path):
    plain = summarize_eval.parse_filename(tmp_path / "e0-20261209.json")
    warm = summarize_eval.parse_filename(tmp_path / "e1-t0.2-20261210.json")
    assert plain["experiment"] == "e0" and plain["temperature"] is None and plain["seed"] == 20261209
    assert warm["experiment"] == "e1" and warm["temperature"] == "0.2" and warm["seed"] == 20261210
    assert summarize_eval.parse_filename(tmp_path / "notes.json") is None


def test_summarize_rows_excludes_generation_error_like_eval_runner():
    rows = [
        {"group": "normal", "id": "a", "samples": [sample(0.5, True)]},
        {
            "group": "normal",
            "id": "b",
            "samples": [{"reward": None, "success": None, "stats": {}, "generation_error": "timeout"}],
        },
    ]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["n"] == 2
    assert summary["mean_reward"] == 0.5
    assert summary["success@1"] == 1.0
    assert summary["generation_errors"] == 1
    assert summary["invalid"] == 0


def test_summarize_rows_requires_rows():
    with pytest.raises(ValueError, match="zero rows"):
        summarize_eval.summarize_rows([])


def test_main_writes_missing_cells_cross_seed_stats_and_result_json(tmp_path):
    write_rows(tmp_path / "e0-20261209.json", 0.2, False)
    write_rows(tmp_path / "e1-20261209.json", 0.4, True)
    write_rows(tmp_path / "e0-20261210.json", 0.4, True)
    markdown = tmp_path / "out.md"
    result = tmp_path / "out.json"
    assert summarize_eval.main([str(tmp_path), "--markdown-out", str(markdown), "--json-out", str(result)]) == 0

    text = markdown.read_text(encoding="utf-8")
    assert "| e1 | default | 20261210 | 缺 |" in text
    assert "| e0 | default | mean_reward | 0.300 | 0.141 | 2 |" in text
    assert "| e0 | default | 20261209 | e0-20261209.json | 1 |" in text
    assert "| e1 | default | mean_reward | 0.400 | NaN | 1 |" in text

    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["metric"] == "mean_reward"
    assert data["reward_version"] == 1
    assert data["baseline"] == 0.2
    assert data["value"] == 0.4
    assert data["repeats"] == 1
    assert data["seed"] == 20261209
    assert data["points"] == [
        {"label": "seed 20261209", "baseline": 0.2, "value": 0.4},
        {"label": "seed 20261210", "baseline": 0.4, "value": None},
    ]


def test_load_rows_rejects_wrong_shape(tmp_path):
    path = tmp_path / "e0-20261209.json"
    path.write_text(json.dumps({"mean_reward": 0.1}), encoding="utf-8")
    with pytest.raises(ValueError, match="output_path JSON"):
        summarize_eval.scan_directory(tmp_path)


def test_success_at_k_is_aggregated():
    rows = [
        {
            "group": "normal",
            "id": "a",
            "samples": [sample(0.0, False), sample(1.0, True)],
        }
    ]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["success@1"] == 0.0
    assert summary["success@2"] == 1.0
    assert math.isclose(summary["mean_reward"], 0.5)


def test_scan_directory_rejects_mixed_reward_versions_and_names_files(tmp_path):
    write_rows(tmp_path / "e0-20261209.json", 0.2, False, reward_version=1)
    write_rows(tmp_path / "e1-20261209.json", 0.4, True, reward_version=2)
    with pytest.raises(ValueError, match="e0-20261209.json.*e1-20261209.json"):
        summarize_eval.scan_directory(tmp_path)


def test_summarize_rows_rejects_mixed_reward_versions_inside_one_file():
    rows = [
        {"group": "normal", "id": "a", "samples": [sample(0.2, False, reward_version=1)]},
        {"group": "normal", "id": "b", "samples": [sample(0.4, True, reward_version=2)]},
    ]
    with pytest.raises(ValueError, match="reward_version 1: 1 samples.*reward_version 2: 1 samples"):
        summarize_eval.summarize_rows(rows)


def test_single_explicit_reward_version_is_carried(tmp_path):
    write_rows(tmp_path / "e0-20261209.json", 0.2, False, reward_version=2)
    write_rows(tmp_path / "e1-20261209.json", 0.4, True, reward_version=2)
    markdown = tmp_path / "out.md"
    result = tmp_path / "out.json"
    assert summarize_eval.main([str(tmp_path), "--markdown-out", str(markdown), "--json-out", str(result)]) == 0
    assert "| e0 | default | 20261209 | e0-20261209.json | 2 |" in markdown.read_text(encoding="utf-8")
    assert json.loads(result.read_text(encoding="utf-8"))["reward_version"] == 2
