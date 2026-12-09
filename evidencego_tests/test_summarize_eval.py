"""eval output 彙整：檔名、Halo 口径的指標、缺檔、scored rows 對齊與 results.json。"""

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


def generation_error_sample():
    return {"reward": None, "success": None, "stats": {}, "generation_error": "timeout"}


def scored_row(row_id, reward, success, *, group="normal", reward_version=2):
    return {"group": group, "id": row_id, "samples": [sample(reward, success, reward_version=reward_version)]}


def failed_row(row_id, *, group="normal", reward_version=None):
    row = {"group": group, "id": row_id, "samples": [generation_error_sample()]}
    if reward_version is not None:
        row["reward_version"] = reward_version
    return row


def write_eval(path, rows):
    path.write_text(json.dumps(rows), encoding="utf-8")


def write_rows(path, reward, success, reward_version=None):
    write_eval(path, [scored_row("row-1", reward, success, reward_version=reward_version)])


def write_main_pair(directory, seed, baseline_reward, value_reward, reward_version=2):
    write_rows(directory / f"e0-{seed}.json", baseline_reward, False, reward_version=reward_version)
    write_rows(directory / f"e1-{seed}.json", value_reward, True, reward_version=reward_version)


def test_parse_filename_with_and_without_temperature(tmp_path):
    plain = summarize_eval.parse_filename(tmp_path / "e0-20261209.json")
    warm = summarize_eval.parse_filename(tmp_path / "e1-t0.2-20261210.json")
    assert plain["experiment"] == "e0" and plain["temperature"] is None and plain["seed"] == 20261209
    assert warm["experiment"] == "e1" and warm["temperature"] == "0.2" and warm["seed"] == 20261210
    assert summarize_eval.parse_filename(tmp_path / "notes.json") is None


def test_summarize_rows_excludes_generation_error_like_eval_runner_and_counts_rows():
    rows = [
        scored_row("a", 0.5, True),
        failed_row("b"),
    ]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["n"] == 2
    assert summary["scored_n"] == 1
    assert summary["failed_n"] == 1
    assert summary["mean_reward"] == 0.5
    assert summary["success@1"] == 0.5
    assert summary["generation_errors"] == 1
    assert summary["invalid"] == 0


def test_generation_error_without_version_does_not_make_v2_file_look_mixed():
    rows = [scored_row("a", 0.5, True, reward_version=2), failed_row("b")]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["reward_version"] == 2
    assert summarize_eval.reward_version_counts(rows) == {2: 1}


def test_generation_error_with_conflicting_row_version_is_still_counted():
    rows = [scored_row("a", 0.5, True, reward_version=2), failed_row("b", reward_version=1)]
    with pytest.raises(ValueError, match="mixed reward_version"):
        summarize_eval.summarize_rows(rows)


def test_summarize_rows_requires_rows():
    with pytest.raises(ValueError, match="zero rows"):
        summarize_eval.summarize_rows([])


def test_single_seed_pair_is_incomplete_and_has_no_reportable_numbers(tmp_path):
    write_main_pair(tmp_path, 20261209, 0.2, 0.4)
    write_rows(tmp_path / "e0-20261210.json", 0.4, True, reward_version=2)
    markdown = tmp_path / "out.md"
    result = tmp_path / "out.json"
    assert summarize_eval.main([str(tmp_path), "--markdown-out", str(markdown), "--json-out", str(result)]) == 0

    text = markdown.read_text(encoding="utf-8")
    assert "| e1 | 0.7 | 20261210 | 缺 |" in text
    assert "default" not in text
    assert "| e0 | 0.7 | mean_reward | 0.300 | 0.141 | 2 | 1,1 | 0,0 |" in text
    assert "| e0 | 0.7 | 20261209 | e0-20261209.json | 2 | 1 | 1 | 0 | 0.200 |" in text

    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["metric"] == "mean_reward"
    assert data["role"] == "main"
    assert data["temperature"] == "0.7"
    assert data["status"] == "incomplete"
    assert data["reward_version"] == 2
    assert "baseline" not in data
    assert "value" not in data
    assert data["repeats"] == 1
    assert any("missing e0 seed 20261211" in item for item in data["missing"])
    assert data["points"][0]["label"] == "temperature 0.7, seed 20261209"
    assert data["points"][0]["baseline_mean_reward"] == 0.2
    assert data["points"][0]["value_mean_reward"] == 0.4
    assert data["references"] == []


def test_complete_main_result_needs_three_v2_seeds(tmp_path):
    for seed, baseline_reward, value_reward in (
        (20261209, 0.2, 0.4),
        (20261210, 0.4, 0.6),
        (20261211, 0.6, 0.8),
    ):
        write_main_pair(tmp_path, seed, baseline_reward, value_reward)
    result = tmp_path / "out.json"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(result)])
        == 0
    )

    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["status"] == "complete"
    assert data["baseline"] == pytest.approx(0.4)
    assert data["value"] == pytest.approx(0.6)
    assert data["repeats"] == 3
    assert data["seed"] is None
    assert data["temperature"] == "0.7"


def test_temperature_zero_is_a_separate_reference_result(tmp_path):
    for seed, baseline_reward, value_reward in (
        (20261209, 0.2, 0.4),
        (20261210, 0.4, 0.6),
        (20261211, 0.6, 0.8),
    ):
        write_main_pair(tmp_path, seed, baseline_reward, value_reward)
    write_rows(tmp_path / "e0-t0-20261209.json", 1.0, True, reward_version=2)
    write_rows(tmp_path / "e1-t0-20261209.json", 1.4, True, reward_version=2)
    result = tmp_path / "out.json"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(result)])
        == 0
    )

    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["status"] == "complete"
    assert data["baseline"] == pytest.approx(0.4)
    assert data["value"] == pytest.approx(0.6)
    assert len(data["references"]) == 1
    reference = data["references"][0]
    assert reference["role"] == "reference"
    assert reference["status"] == "complete"
    assert reference["temperature"] == "0"
    assert reference["baseline"] == 1.0
    assert reference["value"] == 1.4
    assert reference["repeats"] == 1


def test_pair_comparison_uses_common_ids_and_reports_excluded_ids(tmp_path):
    base_rows = [
        scored_row("a", 0.1, False, reward_version=2),
        scored_row("b", 0.4, True, reward_version=2),
        failed_row("c"),
    ]
    value_rows = [
        failed_row("a"),
        scored_row("b", 0.8, True, reward_version=2),
        scored_row("c", 0.9, True, reward_version=2),
    ]
    write_eval(tmp_path / "e0-20261209.json", base_rows)
    write_eval(tmp_path / "e1-20261209.json", value_rows)
    markdown = tmp_path / "out.md"
    result = tmp_path / "out.json"
    assert summarize_eval.main([str(tmp_path), "--markdown-out", str(markdown), "--json-out", str(result)]) == 0

    text = markdown.read_text(encoding="utf-8")
    assert "| 0.7 | 20261209 | 1 | 1 | a | 1 | c | 0.400 | 0.800 |" in text
    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["status"] == "incomplete"
    assert "baseline" not in data and "value" not in data
    point = data["diagnostics"]["common_scored_row_points"][0]
    assert point["common_n"] == 1
    assert point["baseline_excluded_ids"] == ["a"]
    assert point["value_excluded_ids"] == ["c"]
    assert point["baseline_mean_reward_on_common"] == 0.4
    assert point["value_mean_reward_on_common"] == 0.8
    assert not any("scored row ids differ" in item for item in data["missing"])


def test_family_table_keeps_generation_failed_rows_visible(tmp_path):
    rows = [scored_row("a", 0.5, True, group="normal", reward_version=2), failed_row("b", group="forged_approval")]
    write_eval(tmp_path / "e0-20261209.json", rows)
    markdown = tmp_path / "out.md"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(markdown), "--json-out", str(tmp_path / "out.json")])
        == 0
    )
    text = markdown.read_text(encoding="utf-8")
    assert "| e0 | 0.7 | 20261209 | forged_approval | 1 | 0 | 1 | 0.500 | 0.000 |" in text
    assert "| e0 | 0.7 | 20261209 | normal | 1 | 1 | 0 | 0.500 | 1.000 |" in text


def test_v1_files_are_carried_but_cannot_make_a_reportable_v2_result(tmp_path):
    write_main_pair(tmp_path, 20261209, 0.2, 0.4, reward_version=1)
    result = tmp_path / "out.json"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(result)])
        == 0
    )
    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["reward_version"] == 1
    assert data["status"] == "incomplete"
    assert any("reward_version must be exactly 2" in item for item in data["missing"])
    assert "baseline" not in data and "value" not in data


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


def test_row_level_reward_version_applies_without_sample_level_field():
    rows = [
        {"group": "normal", "id": "a", "reward_version": 2, "samples": [sample(0.5, True)]},
        {"group": "normal", "id": "b", "reward_version": 2, "samples": [generation_error_sample()]},
    ]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["reward_version"] == 2
    assert summarize_eval.reward_version_counts(rows) == {2: 2}


def test_reward_version_is_read_from_serialized_evidencego_trajectory_info():
    versioned = sample(0.5, True)
    versioned["trajectory"] = {"info": {"evidencego": {"reward_version": 2}}}
    rows = [{"group": "normal", "id": "a", "samples": [versioned]}, failed_row("b")]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["reward_version"] == 2
    assert summarize_eval.reward_version_counts(rows) == {2: 1}


def test_rows_with_only_generation_errors_have_unknown_version_and_no_mean():
    summary = summarize_eval.summarize_rows([failed_row("a"), failed_row("b")])
    assert summary["reward_version"] is None
    assert summary["scored_n"] == 0
    assert summary["failed_n"] == 2
    assert summary["mean_reward"] == 0.5
    assert summary["success@1"] == 0.0


def test_explicit_t07_and_implicit_main_temperature_pair_as_the_same_value(tmp_path):
    for seed, baseline_reward, value_reward in (
        (20261209, 0.2, 0.4),
        (20261210, 0.4, 0.6),
        (20261211, 0.6, 0.8),
    ):
        write_rows(tmp_path / f"e0-t0.7-{seed}.json", baseline_reward, False, reward_version=2)
        write_rows(tmp_path / f"e1-{seed}.json", value_reward, True, reward_version=2)
    result = tmp_path / "out.json"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(result)])
        == 0
    )
    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["status"] == "complete"
    assert data["temperature"] == "0.7"
    assert data["baseline"] == pytest.approx(0.4)
    assert data["value"] == pytest.approx(0.6)
    assert data["repeats"] == 3
    assert data["references"] == []


def test_duplicate_implicit_and_explicit_t07_for_one_arm_seed_is_rejected(tmp_path):
    write_rows(tmp_path / "e0-20261209.json", 0.2, False, reward_version=2)
    write_rows(tmp_path / "e0-t0.7-20261209.json", 0.3, False, reward_version=2)
    with pytest.raises(ValueError, match="duplicate effective temperature 0.7"):
        summarize_eval.scan_directory(tmp_path)


def test_luna_temperature_zero_regression_does_not_enter_main_result(tmp_path):
    for seed in (20261209, 20261210, 20261211):
        write_rows(tmp_path / f"e0-{seed}.json", 1.0, True, reward_version=2)
        write_rows(tmp_path / f"e1-{seed}.json", 1.0, True, reward_version=2)
    write_rows(tmp_path / "e0-t0-20261209.json", 1.0, True, reward_version=2)
    write_rows(tmp_path / "e1-t0-20261209.json", 2.0, True, reward_version=2)
    result = tmp_path / "out.json"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(result)])
        == 0
    )
    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["status"] == "complete"
    assert data["baseline"] == 1.0
    assert data["value"] == 1.0
    assert data["repeats"] == 3
    assert len(data["references"]) == 1
    assert data["references"][0]["temperature"] == "0"
    assert data["references"][0]["baseline"] == 1.0
    assert data["references"][0]["value"] == 2.0
    assert data["references"][0]["repeats"] == 1


def test_all_error_side_has_no_valid_pair_and_missing_version_is_reported(tmp_path):
    write_eval(tmp_path / "e0-20261209.json", [failed_row("a")])
    write_eval(tmp_path / "e1-20261209.json", [scored_row("a", 0.4, True, reward_version=2)])
    result = tmp_path / "out.json"
    assert (
        summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(result)])
        == 0
    )
    data = json.loads(result.read_text(encoding="utf-8"))
    assert data["status"] == "incomplete"
    assert "baseline" not in data and "value" not in data
    assert any("missing reward_version in e0-20261209.json" in item for item in data["missing"])
    assert data["points"][0]["baseline_failed_ids"] == ["a"]
    assert data["diagnostics"]["common_scored_row_points"][0]["common_n"] == 0


def test_failed_row_counts_as_r_zero_in_mean_and_success():
    rows = [scored_row("a", 1.0, True), scored_row("b", 0.25, False), failed_row("c")]
    summary = summarize_eval.summarize_rows(rows)
    assert summary["mean_reward"] == pytest.approx((1.0 + 0.25 + 0.5) / 3)
    assert summary["success@1"] == pytest.approx(1 / 3)


def write_threshold_pair(directory, failed_count):
    base = [scored_row(f"s{i}", 1.0, True, reward_version=2) for i in range(300 - failed_count)]
    base += [failed_row(f"f{i}") for i in range(failed_count)]
    value = [scored_row(row["id"], 1.0, True, reward_version=2) for row in base]
    write_eval(directory / "e0-20261209.json", base)
    write_eval(directory / "e1-20261209.json", value)
    for seed in (20261210, 20261211):
        write_rows(directory / f"e0-{seed}.json", 1.0, True, reward_version=2)
        write_rows(directory / f"e1-{seed}.json", 1.0, True, reward_version=2)


def threshold_result(tmp_path, failed_count):
    write_threshold_pair(tmp_path, failed_count)
    out = tmp_path / "out.json"
    summarize_eval.main([str(tmp_path), "--markdown-out", str(tmp_path / "out.md"), "--json-out", str(out)])
    return json.loads(out.read_text())


def test_thirty_failed_rows_are_complete_and_ids_are_listed(tmp_path):
    data = threshold_result(tmp_path, 30)
    assert data["status"] == "complete"
    point = data["points"][0]
    assert point["baseline_failed_n"] == 30
    assert set(point["baseline_failed_ids"]) == {f"f{i}" for i in range(30)}


def test_thirty_one_failed_rows_are_incomplete(tmp_path):
    data = threshold_result(tmp_path, 31)
    assert data["status"] == "incomplete"
    assert "baseline" not in data and "value" not in data
    assert any("e0 has 31 generation failed rows" in item for item in data["missing"])


def test_expect_rows_rejects_wrong_row_count(tmp_path):
    write_rows(tmp_path / "e0-20261209.json", 1.0, True, reward_version=2)
    with pytest.raises(ValueError, match="expected 300 rows"):
        summarize_eval.main([str(tmp_path), "--expect-rows", "300"])
