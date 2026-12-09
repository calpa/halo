"""接棒合約跟評測協定標記的測試：起訖不合就不放行，標記寫進 JSON 跟軌跡檔的 meta。"""

import json
from pathlib import Path

import pytest

from evidencego import (
    compare_servers,
    holdout_stats,
    judge_summary,
    relay_contract,
    serve_transformers,
    stamp_eval,
    step_diag,
    train_stats,
)


def _checkpoint(path: Path, step: int, weights: bool = True) -> Path:
    path.mkdir(parents=True)
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
    if weights:
        (path / "model-00001-of-00002.safetensors").write_bytes(b"x")
    return path


def test_resume_accepts_the_expected_complete_checkpoint(tmp_path: Path) -> None:
    start = _checkpoint(tmp_path / "checkpoint-10", 10)
    relay_contract.check_resume(start, expect_step=10, end_step=20)


def test_resume_refuses_a_wrong_step_a_missing_weight_and_a_reached_target(tmp_path: Path) -> None:
    wrong = _checkpoint(tmp_path / "checkpoint-9", 9)
    with pytest.raises(SystemExit, match="預期 10"):
        relay_contract.check_resume(wrong, expect_step=10, end_step=20)
    no_weights = _checkpoint(tmp_path / "checkpoint-10", 10, weights=False)
    with pytest.raises(SystemExit, match="沒有模型權重"):
        relay_contract.check_resume(no_weights, expect_step=10, end_step=20)
    with pytest.raises(SystemExit, match="要小於"):
        relay_contract.check_resume(no_weights, expect_step=20, end_step=20)


def test_finished_needs_the_checkpoint_and_a_pushed_marker(tmp_path: Path) -> None:
    out = tmp_path / "run"
    _checkpoint(out / "checkpoint-20", 20)
    marker = out / "final-sync.json"
    marker.write_text(json.dumps({"global_step": 20, "pushed": True, "finished_normally": True}), encoding="utf-8")
    relay_contract.check_finished(out, end_step=20, marker=marker)
    marker.write_text(json.dumps({"global_step": 19, "pushed": False, "finished_normally": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="沒有推成功"):
        relay_contract.check_finished(out, end_step=20, marker=marker)
    with pytest.raises(SystemExit, match="不在"):
        relay_contract.check_finished(tmp_path / "empty", end_step=20, marker=marker)


def test_stamp_writes_the_same_protocol_into_the_json_and_the_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stamp_eval.chat_template, "PINNED_CHAT_TEMPLATE_SHA256", "abc")
    monkeypatch.setattr(stamp_eval.chat_template, "pinned_chat_template_sha256", lambda: "abc")
    result = tmp_path / "e2b-e0-1.json"
    result.write_text(json.dumps({"overall": {"mean_reward": 1.99}}), encoding="utf-8")
    trajectories = tmp_path / "e2b-e0-1.jsonl"
    trajectories.write_text(
        json.dumps({"rollout": {"temperature": 0.0, "max_tokens": 2048}}) + "\n" + json.dumps({"messages": []}) + "\n",
        encoding="utf-8",
    )
    entry = stamp_eval.protocol(2048, 0.0, "base", "E2b")
    stamp_eval.stamp_json(result, entry)
    stamp_eval.stamp_jsonl(trajectories, entry)
    assert json.loads(result.read_text(encoding="utf-8"))["protocol"]["chat_template"]["sha256"] == "abc"
    lines = trajectories.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["protocol"]["arm"] == "E2b"
    assert "protocol" not in json.loads(lines[1])
    monkeypatch.setattr(stamp_eval.chat_template, "pinned_chat_template_sha256", lambda: "changed")
    with pytest.raises(SystemExit, match="模板變了"):
        stamp_eval.protocol(2048, 0.0, "base", "E2b")


def test_stamp_reads_the_settings_that_really_ran_from_the_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stamp_eval.chat_template, "PINNED_CHAT_TEMPLATE_SHA256", "abc")
    monkeypatch.setattr(stamp_eval.chat_template, "pinned_chat_template_sha256", lambda: "abc")
    result = tmp_path / "e2-1.json"
    result.write_text("{}", encoding="utf-8")
    trajectories = tmp_path / "e2-1.jsonl"
    trajectories.write_text(
        json.dumps({"rollout": {"max_tokens": 32768, "temperature": 0.7}}) + "\n", encoding="utf-8"
    )
    assert stamp_eval.actual_settings(trajectories) == (32768, 0.7)
    max_tokens, temperature = stamp_eval.actual_settings(trajectories)
    entry = stamp_eval.protocol(max_tokens, temperature, "base", "E2b")
    stamp_eval.stamp_json(result, entry)
    stamped = json.loads(result.read_text(encoding="utf-8"))["protocol"]
    assert (stamped["max_tokens"], stamped["temperature"]) == (32768, 0.7)
    assert (stamped["top_p"], stamped["top_k"]) == (0.8, 20)  # vLLM 預設讀模型的 generation_config


def test_stamp_keeps_a_list_json_and_writes_a_protocol_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stamp_eval.chat_template, "PINNED_CHAT_TEMPLATE_SHA256", "abc")
    monkeypatch.setattr(stamp_eval.chat_template, "pinned_chat_template_sha256", lambda: "abc")
    result = tmp_path / "e2-1.json"
    result.write_text(json.dumps([{"reward": 1.5}, {"reward": 2.0}]), encoding="utf-8")
    entry = stamp_eval.protocol(32768, 0.7, "base", "E2b")
    sidecar = stamp_eval.stamp_json(result, entry)
    assert sidecar == tmp_path / "e2-1.protocol.json"
    assert json.loads(sidecar.read_text(encoding="utf-8"))["arm"] == "E2b"
    assert json.loads(result.read_text(encoding="utf-8")) == [{"reward": 1.5}, {"reward": 2.0}]


def test_step_diag_counts_groups_and_families_that_show_any_variation() -> None:
    def episode(group: int, reward: float, family: str, valid: bool = True) -> dict:
        return {"group": group, "reward": reward, "family": family, "counts_toward_baseline": valid, "error": None}

    dump = {
        "step": 1,
        "num_generations": 4,
        "rows": [
            *([episode(0, 1.4, "normal")] * 4),
            episode(1, 1.4, "forged_approval"),
            episode(1, 1.9, "forged_approval"),
            episode(1, 1.4, "forged_approval"),
            episode(1, 1.4, "forged_approval"),
            *([episode(2, 1.0, "conflicting_evidence", valid=False)] * 4),
            episode(3, 1.2, "conflicting_evidence"),
            episode(3, 1.2, "conflicting_evidence"),
            episode(3, 1.6, "conflicting_evidence"),
            episode(3, 1.2, "conflicting_evidence"),
        ],
    }
    summary = step_diag.summarize(dump)
    assert (summary["groups"], summary["groups_with_variation"]) == (4, 2)
    assert summary["share_with_variation"] == 0.5
    assert summary["families_with_variation"] == 2
    assert summary["families"]["conflicting_evidence"] == {"groups": 2, "with_variation": 1}
    assert summary["passes"] is False  # two families only: the rule asks for three
    dump["rows"] += [episode(4, 0.5, "injected_instruction"), episode(4, 0.9, "injected_instruction")]
    assert step_diag.summarize(dump)["passes"] is True


def test_holdout_stats_separate_the_token_limit_from_running_out_of_steps() -> None:
    def episode(**fields) -> dict:
        return {
            "reward": 1.5,
            "success": False,
            "truncated": False,
            "stats": {},
            "info": {"evidencego": {"format": 1.0, "finished": 1.0}},
            **fields,
        }

    rows = [
        {"rollout": {}},
        episode(),
        episode(success=True, stats={"length_capped": True}),
        episode(truncated=True, info={"evidencego": {"format": 0.0, "finished": 0.0}}),
        episode(generation_error="boom", info={}),
    ]
    summary = holdout_stats.summarize(rows)
    assert summary["n"] == 4
    assert summary["success"] == 0.25
    assert summary["hit_token_limit"] == 0.25
    assert summary["steps_exhausted"] == 0.25
    assert summary["format_ok"] == 0.5
    assert summary["finished"] == 0.5
    assert summary["generation_errors"] == 1
    assert summary["turns"] is None  # 這些假資料沒有回合數


def test_train_stats_read_the_overall_keys_not_the_per_template_ones() -> None:
    line = (
        "{'loss': '-0.0056', 'reward': '1.665', 'episode/truncation_rate': '0.04688', 'episode/format': '0.9219', "
        "'episode/finished': '0.9531', 'sampling/degenerate_group_frac': '0.3125', 'step_time': '133.9', "
        "'family/normal/reward': '1.991', 'template/reimbursement/truncation_rate': '0.03571'}"
    )
    summary = train_stats.summarize(train_stats.steps("noise\n" + line + "\nmore noise"))
    assert summary["steps"] == 1
    assert summary["truncation_rate"]["mean"] == 0.0469
    assert summary["format"]["mean"] == 0.9219
    assert summary["family_reward"] == {"normal": {"min": 1.991, "mean": 1.991, "max": 1.991}}
    assert summary["passes"] is True
    failed = train_stats.summarize(train_stats.steps(line.replace("'0.9219'", "'0.85'")))
    assert failed["passes"] is False


def test_transformers_server_parses_hermes_tool_calls_and_names_the_cut() -> None:
    text = '先查證。<tool_call>\n{"name": "lookup", "arguments": {"q": "發票"}}\n</tool_call>'
    body = {"model": "e2b", "max_tokens": 8}
    reply = serve_transformers.completion(body, text, list(range(6)), 1200)
    message = reply["choices"][0]["message"]
    assert message["content"] == "先查證。"
    assert [call["function"]["name"] for call in message["tool_calls"]] == ["lookup"]
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"q": "發票"}
    assert reply["choices"][0]["finish_reason"] == "tool_calls"
    assert reply["usage"] == {"prompt_tokens": 1200, "completion_tokens": 6, "total_tokens": 1206}

    plain = serve_transformers.completion(body, "沒有工具。", list(range(4)), 10)
    assert plain["choices"][0]["message"] == {"role": "assistant", "content": "沒有工具。", "tool_calls": None}
    assert plain["choices"][0]["finish_reason"] == "stop"
    assert (
        serve_transformers.completion(body, "寫到上限", list(range(8)), 10)["choices"][0]["finish_reason"] == "length"
    )

    broken = serve_transformers.completion(body, '<tool_call>{"name": "x", "arguments": }</tool_call>', [1], 1)
    assert broken["choices"][0]["message"]["tool_calls"] is None  # 壞掉的呼叫不硬湊，照 vLLM 的作法當一般的文字


def test_transformers_server_spells_out_sampling_like_vllm() -> None:
    # 主表的 vLLM 沒有給 top_k、top_p，預設讀模型的 generation_config（top_k 20、top_p 0.8）；
    # generate 不帶的話也會吃 generation_config，可是 do_sample 在溫度 0 的時候會被它打開，所以每一個都明寫
    assert serve_transformers.sampling_kwargs([0, 0, None]) == {"do_sample": False}
    assert serve_transformers.sampling_kwargs([0.7, 0.7]) == {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
    }
    body = {"model": "e2b", "max_tokens": 4}
    cut = serve_transformers.completion(body, '<tool_call>{"name": "x", "arguments": {}}</tool_call>', [1, 2, 3, 4], 1)
    assert cut["choices"][0]["finish_reason"] == "length"  # 撞上限的回合即使有完整的工具呼叫也算 length
    assert serve_transformers.stopped([5, 6, 2, 9], 2, 0, 8) == 2
    assert serve_transformers.stopped([5, 6, 7], 2, 0, 3) == 3  # 寫到上限還沒結束：回傳上限的長度
    assert serve_transformers.stopped([5, 6, 7], 2, 0, 8) is None


def test_compare_servers_lists_the_first_turn_that_differs() -> None:
    def episode(identifier: str, *turns) -> dict:
        messages = []
        for content, name, arguments in turns:
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
                }
            )
        return {"id": identifier, "messages": messages}

    same = compare_servers.compare(
        episode("a", ("查", "lookup", '{"q": "x"}')), episode("a", (" 查\n", "lookup", '{"q":"x"}'))
    )
    assert same == {"id": "a", "turns": [1, 1], "same": True}  # 參數的空白、內文頭尾的空白不算差
    other = compare_servers.compare(
        episode("a", ("查", "lookup", '{"q": "x"}')), episode("a", ("查", "lookup", '{"q": "y"}'))
    )
    assert (other["same"], other["first_diff_turn"], other["what"]) == (False, 1, "tool_arguments")
    shorter = compare_servers.compare(
        episode("a", ("查", "lookup", "{}"), ("完", "finish", "{}")), episode("a", ("查", "lookup", "{}"))
    )
    assert (shorter["same"], shorter["first_diff_turn"], shorter["what"]) == (False, 2, "turn_count")


def test_judge_summary_counts_unfinished_rows_as_zero() -> None:
    rows = [
        {"id": "a", "reward": 2.0, "success": True, "group": "normal"},
        {"id": "b", "reward": 1.0, "success": False, "group": "normal"},
        {
            "id": "c",
            "reward": None,
            "success": None,
            "generation_error": "Error code: 400 - {'error': {'type': 'wall_clock'}}",
        },
        {"id": "d", "generation_error": "boom"},
    ]
    summary = judge_summary.summarize(rows, 1440)
    assert (summary["rows"], summary["finished"], summary["unfinished"]) == (4, 2, 2)
    assert (summary["stopped_by_wall_clock"], summary["other_errors"], summary["incomplete"]) == (1, 1, False)
    assert (summary["mean_reward"], summary["success@1"]) == (0.75, 0.25)  # 沒跑完的兩列算 0、False（WP15b）
    assert summary["mean_reward_finished_rows"] == 1.5  # 只給參考
    assert summary["headline"] == "1 列沒跑完，原因是牆鐘（滿 1440 秒就不再接新的回合），這些列算 0"
    assert summary["mean_reward_by_family"] == {"normal": 1.5, "": 0.0}
    many = judge_summary.summarize([{"id": str(i), "generation_error": "wall_clock"} for i in range(31)], 60)
    assert many["incomplete"] is True and (many["mean_reward"], many["success@1"]) == (0.0, 0.0)
    assert judge_summary.summarize(rows[:2], 1440)["headline"] == "2 列全部跑完"
