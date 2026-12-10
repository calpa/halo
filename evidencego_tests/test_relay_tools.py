"""接棒合約跟評測協定標記的測試：起訖不合就不放行，標記寫進 JSON 跟軌跡檔的 meta。"""

import contextlib
import http.server
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import threading
import time
import types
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

REPO = Path(__file__).resolve().parents[1]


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
    assert stamp_eval.actual_settings(trajectories) == (32768, 0.7, None)  # meta 沒有取樣的參數
    max_tokens, temperature, sampling = stamp_eval.actual_settings(trajectories)
    entry = stamp_eval.protocol(max_tokens, temperature, "base", "E2b", sampling)
    stamp_eval.stamp_json(result, entry)
    stamped = json.loads(result.read_text(encoding="utf-8"))["protocol"]
    assert (stamped["max_tokens"], stamped["temperature"]) == (32768, 0.7)
    assert "sampling" not in stamped  # 不寫死任何取樣的數：meta 沒有就不寫


def test_stamp_writes_the_sampling_parameters_halo_really_sent(tmp_path: Path) -> None:
    trajectories = tmp_path / "e0-1.jsonl"
    trajectories.write_text(
        json.dumps(
            {
                "rollout": {
                    "max_tokens": 2048,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": -1,
                    "min_p": 0.0,
                    "repetition_penalty": 1.0,
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    max_tokens, temperature, sampling = stamp_eval.actual_settings(trajectories)
    assert sampling == {"top_p": 0.95, "top_k": "off", "min_p": 0.0, "repetition_penalty": 1.0}  # top_k -1 是關掉
    assert stamp_eval.protocol(max_tokens, temperature, "base", "E0", sampling)["temperature"] == 0.7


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


def test_transformers_server_parses_tool_calls_exactly_like_vllm_hermes() -> None:
    parse = serve_transformers.parse_assistant
    two = (
        '<tool_call>\n{"name": "lookup", "arguments": {"q": "x"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "approval", "arguments": {"id": 7}}\n</tool_call>'
    )
    first = {"type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}
    second = {"type": "function", "function": {"name": "approval", "arguments": '{"id": 7}'}}
    # 1. 多個呼叫
    assert parse(two) == (None, [first, second])
    # 2. 夾前後文字：內文只取第一個 <tool_call> 之前的字，後面的不算
    assert parse("先查。" + two + "之後的話") == ("先查。", [first, second])
    # 3. 合法之後接一個壞的：整則原文當內文、零個呼叫（缺 name 或 arguments 也一樣）
    bad = '先查。<tool_call>\n{"name": "lookup", "arguments": {}}\n</tool_call><tool_call>\n{"name": "x", "arguments": }\n</tool_call>'
    assert parse(bad) == (bad, [])
    missing = '<tool_call>\n{"name": "lookup"}\n</tool_call>'
    assert parse(missing) == (missing, [])
    # 4. JSON 完整、缺收尾標籤（截斷的時候）：算
    unclosed = "查。<tool_call>\n" + '{"name": "lookup", "arguments": {"q": "y"}}'
    assert parse(unclosed) == (
        "查。",
        [{"type": "function", "function": {"name": "lookup", "arguments": '{"q": "y"}'}}],
    )
    # 沒有 <tool_call>：整段是內文
    assert parse("只是文字") == ("只是文字", [])
    assert parse("") == ("", [])


def test_transformers_server_names_a_cut_turn_length_even_with_a_complete_call() -> None:
    text = '<tool_call>\n{"name": "finish", "arguments": {"summary": "好"}}\n</tool_call>'
    body = {"model": "e0", "max_tokens": 4}
    assert serve_transformers.completion(body, text, [1, 2, 3, 4], 10)["choices"][0]["finish_reason"] == "length"
    whole = serve_transformers.completion(body, text, [1, 2], 10)
    message = whole["choices"][0]["message"]
    assert whole["choices"][0]["finish_reason"] == "tool_calls"
    assert message["tool_calls"][0]["function"] == {
        "name": "finish",
        "arguments": '{"summary": "好"}',
    }  # 參數是 JSON 字串
    assert message["tool_calls"][0]["id"].startswith("call_")
    assert whole["usage"] == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    assert serve_transformers.stopped([5, 6, 2, 9], (2, 0), 8) == 2  # 碰到結束的 token
    assert serve_transformers.stopped([5, 6, 7], (2, 0), 3) == 3  # 寫到上限還沒結束
    assert serve_transformers.stopped([5, 6, 7], (2, 0), 8) is None
    assert (
        serve_transformers.stopped([5, 6, 7, 2], (2,), 3) == 3
    )  # 結束的 token 落在上限以後才看到：回上限，不超過 max_tokens
    assert serve_transformers.END_TOKENS == (151645, 151643)


def test_transformers_server_takes_sampling_parameters_from_the_request_like_vllm() -> None:
    # Halo 的評測每個請求自己送 temperature、top_p 0.95、top_k -1、min_p 0.0、repetition_penalty 1.0
    sampled = {"temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
    assert serve_transformers.sampling_kwargs([sampled, sampled]) == {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 0,  # transformers 的 top_k 0 是關掉
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    assert serve_transformers.sampling_kwargs([{"temperature": 0, "top_p": 0.95}, {"temperature": 0.0}]) == {
        "do_sample": False
    }
    # 沒帶的不傳：讓 transformers 讀模型的 generation_config（跟 vLLM 的 fallback 一樣）
    assert serve_transformers.sampling_kwargs([{"temperature": 1.0}]) == {"do_sample": True, "temperature": 1.0}


def test_transformers_server_scales_how_many_rows_generate_at_once_with_the_gpu_memory() -> None:
    per_token = 2 * 36 * 8 * 128 * 2  # K 跟 V、36 層、8 個 KV 的頭、128、bf16
    assert serve_transformers.row_budget(85_900_000_000, per_token) == 39  # 80 GB 的卡
    assert serve_transformers.row_budget(151_800_000_000, per_token) == 69  # H200
    assert serve_transformers.row_budget(1_000_000_000, per_token) == 1  # 再小也留一列


def _episode(identifier: str, *turns: tuple[str, str, str], **fields) -> dict:
    messages = [
        {"role": "assistant", "content": content, "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}
        for content, name, arguments in turns
    ]
    return {
        "id": identifier,
        "index": 0,
        "messages": messages,
        "reward": 2.0,
        "success": True,
        "truncated": False,
        "stats": {"tool_calls": len(turns)},
        **fields,
    }


def test_compare_servers_reports_the_turns_and_the_whole_episode_per_row() -> None:
    same = compare_servers.compare(
        _episode("a", ("查", "lookup", '{"q": "x"}')), _episode("a", (" 查\n", "lookup", '{"q":"x"}'))
    )
    assert (same["same"], same["turns_same"], same["outcome_same"]) == (True, True, True)  # 參數跟內文頭尾的空白不算差
    other = compare_servers.compare(
        _episode("a", ("查", "lookup", '{"q": "x"}')), _episode("a", ("查", "lookup", '{"q": "y"}'))
    )
    assert (other["same"], other["first_diff_turn"], other["what"]) == (False, 1, "tool_arguments")
    shorter = compare_servers.compare(
        _episode("a", ("查", "lookup", "{}"), ("完", "finish", "{}")), _episode("a", ("查", "lookup", "{}"))
    )
    assert (shorter["same"], shorter["first_diff_turn"], shorter["what"]) == (False, 2, "turn_count")
    capped = compare_servers.compare(
        _episode("a", ("查", "lookup", "{}")),
        _episode(
            "a", ("查", "lookup", "{}"), stats={"tool_calls": 1, "length_capped": True}, success=False, reward=1.5
        ),
    )
    assert (capped["turns_same"], capped["outcome_same"], capped["what"]) == (
        True,
        False,
        "outcome:reward,success,length_capped",
    )
    assert compare_servers.ordered_ids({"b": {"id": "b", "index": 2}, "a": {"id": "a", "index": 1}}, 10) == ["a", "b"]


def test_judge_summary_counts_unfinished_and_missing_rows_as_zero() -> None:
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
    summary = judge_summary.summarize(rows, 1440, expected_rows=6)
    assert (summary["rows_planned"], summary["rows"], summary["rows_missing"]) == (6, 4, 2)
    assert (summary["finished"], summary["stopped_by_wall_clock"], summary["other_errors"], summary["incomplete"]) == (
        2,
        1,
        1,
        False,
    )
    assert summary["mean_reward"] == round(5 / 6, 4)  # (2 + 1 + 四列各 0.5) 除以計畫的 6 列（WP15b）
    assert summary["success@1"] == round(1 / 6, 4)
    assert summary["mean_reward_finished_rows"] == 1.5  # 只給參考
    assert summary["mean_reward_by_family"] == {"normal": 1.5, "": 0.5}
    assert summary["unfinished_by_cause"] == {"wall_clock": 1, "boom": 1}  # 照實際的原因計數
    assert judge_summary._cause("Request timed out. APITimeoutError: x") == "APITimeoutError"
    assert summary["headline"] == (
        "1 列沒跑完，原因是牆鐘（滿 1440 秒就不再生）、1 列沒跑完，原因是 boom、"
        "2 列沒有紀錄（計畫 6 列，檔案裡只有 4 列），這些列照 WP15b 算（獎勵 0.5、成功 False）"
    )
    assert summary["failed_row_reward"] == 0.5 and "WP15b" in summary["basis"]
    many = judge_summary.summarize([{"id": str(i), "generation_error": "wall_clock"} for i in range(31)], 60)
    assert many["incomplete"] is True and (many["mean_reward"], many["success@1"]) == (0.5, 0.0)
    assert judge_summary.summarize(rows[:2], 1440)["headline"] == "2 列全部跑完"


def test_transformers_server_refuses_a_name_that_is_not_a_string_like_hermes() -> None:
    # vLLM 把 name 交給有型別的 FunctionCall（name 是 str）：None、數字、list、bool 都驗不過，走例外分支；空字串可以
    for bad in ("5", "null", "[1]", "true", "{}"):
        text = f'<tool_call>{{"name": {bad}, "arguments": {{}}}}</tool_call>'
        assert serve_transformers.parse_assistant(text) == (text, []), bad
    empty = '<tool_call>{"name": "", "arguments": {}}</tool_call>'
    assert serve_transformers.parse_assistant(empty) == (
        None,
        [{"type": "function", "function": {"name": "", "arguments": "{}"}}],
    )


def test_transformers_server_only_batches_requests_with_the_same_sampling() -> None:
    greedy = serve_transformers.sampling_key({"temperature": 0})
    assert greedy == serve_transformers.sampling_key({"temperature": 0.0}) == serve_transformers.sampling_key({})
    sampled = serve_transformers.sampling_key({"temperature": 0.7, "top_p": 0.95, "top_k": -1})
    assert sampled != greedy and sampled == serve_transformers.sampling_key(
        {"temperature": 0.7, "top_p": 0.95, "top_k": 0}
    )
    pending = serve_transformers.Pending()
    hot = {"body": {"temperature": 0.7, "top_p": 0.95, "top_k": -1}, "reply": None}
    cold = {"body": {"temperature": 0}, "reply": None}
    pending.put(hot)
    pending.put(cold)
    pending.put(hot)
    assert (
        pending.take(sampled, timeout=0) is hot and pending.take(sampled, timeout=0) is hot
    )  # 溫度 0 的那個留給下一批
    assert pending.take(timeout=0) is cold and pending.take(timeout=0) is None


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _engine_without_a_model(clock: _Clock, stop_after: float | None) -> serve_transformers.Engine:
    engine = object.__new__(serve_transformers.Engine)  # 不跑 __init__：不載模型
    serve_transformers.Deadline.__init__(engine, stop_after, clock)
    engine.alive = True
    engine.torch = None  # advance() 開頭只讀這一個；生是假的
    engine.slots = 2
    engine.batch = 4
    engine.wait_s = 0
    engine.pending = serve_transformers.Pending()
    engine.waiters = set()
    engine.lock = threading.Lock()
    engine.live = []
    engine.note_memory = lambda: "（測試不量記憶體）"
    return engine


def _batch(count: int) -> serve_transformers.Batch:
    items = [{"body": {"temperature": 0, "max_tokens": 32}, "reply": queue.Queue(maxsize=1)} for _ in range(count)]
    return serve_transformers.Batch(items, None, None, [10] * count)


def _statuses(group: serve_transformers.Batch) -> list[int]:
    return [item["reply"].get_nowait()[0] for item in group.items]


def test_transformers_server_never_answers_200_for_a_segment_that_comes_back_after_the_deadline() -> None:
    clock = _Clock(59.0)
    engine = _engine_without_a_model(clock, stop_after=1.0)  # 60 秒到期
    engine.generate = lambda group, **inputs: (setattr(clock, "now", 61.0), object())[1]  # 59 秒開始生、61 秒回來
    group = _batch(2)
    engine.advance(group)
    assert _statuses(group) == [400, 400] and group.waiting == []


class _Rows:
    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    def __getitem__(self, item) -> "_Rows":
        return _Rows([row[item[1].start or 0 :] for row in self.rows])

    def tolist(self) -> list[list[int]]:
        return self.rows


def test_transformers_server_checks_the_deadline_again_after_building_the_response() -> None:
    # Sol 的審查：到期的那一段如果 decode（或組回應）跨過期限，1808a838 還是回 200。回應組好以後才查，過期就回 400
    clock = _Clock(59.9)
    engine = _engine_without_a_model(clock, stop_after=1.0)  # 60.9 秒到期
    engine.torch = types.SimpleNamespace(cat=lambda parts, dim: None, ones_like=lambda fresh, dtype: None)
    engine.generate = lambda group, **inputs: types.SimpleNamespace(
        sequences=_Rows([[9, 9, 9, 9, 1, 2, 3, 151645]]), past_key_values=None
    )  # 59.9 秒生回來、還沒過期；提示 4 個 token 之後是新的 4 個，最後一個是結束的 token
    engine.tokenizer = types.SimpleNamespace(  # decode 走到一半就到期
        decode=lambda kept, skip_special_tokens: (setattr(clock, "now", 61.0), "好的")[1], pad_token_id=0
    )
    group = serve_transformers.Batch(  # ids 要有 shape（提示 4 個 token），mask 要有 dtype
        [{"body": {"temperature": 0, "max_tokens": 32}, "reply": queue.Queue(maxsize=1)}],
        types.SimpleNamespace(shape=[1, 4]),
        types.SimpleNamespace(dtype=None),
        [4],
    )
    engine.advance(group)
    assert _statuses(group) == [400] and group.waiting == []
    # handle 回傳以前也查：排隊的請求在到期的那一刻才等到 200，改回 400
    late = _engine_without_a_model(clock, stop_after=1.0)

    def answer_at_the_deadline() -> None:
        while not late.waiters:  # 等它登記
            time.sleep(0.01)
        clock.now = 62.5
        for reply in list(late.waiters):
            reply.put((200, {"ok": True}))

    threading.Thread(target=answer_at_the_deadline, daemon=True).start()
    assert late.handle({"messages": []}) == late.wall_clock_error()


def test_transformers_server_does_not_start_the_second_slot_once_the_deadline_passes() -> None:
    clock = _Clock(59.5)
    engine = _engine_without_a_model(clock, stop_after=1.0)
    generated: list[int] = []

    def generate(group: serve_transformers.Batch, **inputs) -> object:
        generated.append(len(group.items))
        clock.now = 61.0
        return object()

    engine.generate = generate
    late = _batch(3)
    engine.pending.put(late.items[0])  # 還在排隊的
    first, second = _batch(2), _batch(2)
    active = [first, second]
    engine.tick(active)
    assert generated == [2]  # 第一個 slot 生了、回來已經過期；第二個 slot 沒有開始生
    assert _statuses(first) == [400, 400] and _statuses(second) == [400, 400]
    assert late.items[0]["reply"].get_nowait()[0] == 400 and not active


def test_transformers_server_fails_fast_when_the_worker_dies_and_bounds_the_handler_wait_by_the_wall_clock() -> None:
    dying = _engine_without_a_model(_Clock(0.0), stop_after=None)
    waiting = queue.Queue(maxsize=1)
    dying.waiters.add(waiting)

    def explode(active: list) -> None:
        raise RuntimeError("cuda out of memory")

    dying.tick = explode  # worker 第一輪就死
    worker = threading.Thread(target=dying.work, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert dying.alive is False and waiting.get_nowait()[0] == 503  # 還在等的立刻收到 503，不等自己的 600 秒
    assert dying.handle({"messages": []})[0] == 503

    real = _engine_without_a_model(time.monotonic, stop_after=0.2)
    started = time.monotonic()
    status, payload = real.handle(
        {"timeout": 600, "messages": []}
    )  # 佇列裡沒有人會生：等到的上限是剩餘的牆鐘（0.2 秒）
    assert (status, payload["error"]["type"]) == (400, "wall_clock") and time.monotonic() - started < 2
    assert real.handle({"messages": []})[0] == 400  # 已經到期：新的請求直接回 400


def test_the_forwarder_renames_the_model_and_answers_models_with_our_name() -> None:
    # 主辦的端點服務的模型名稱不一定等於我們這邊的名字（可能是本機路徑或別名）
    sent: list[tuple[str, object]] = []
    forwarder = serve_transformers.Forwarder(
        "http://the-organizer:8000/", name="E0", stop_after=None, workers=1, served_name="/models/qwen3-4b"
    )
    forwarder._send = lambda path, payload: (sent.append((path, payload)) or (200, {"object": "list", "data": []}))  # type: ignore[method-assign]
    body = {"model": "E0", "temperature": 0, "messages": [{"role": "user", "content": "查"}]}
    assert forwarder.handle(body)[0] == 200
    assert sent[-1] == ("/v1/chat/completions", {**body, "model": "/models/qwen3-4b"})
    assert body["model"] == "E0"  # 原本的請求不動
    status, listed = forwarder.models()
    assert status == 200 and [item["id"] for item in listed["data"]] == ["E0"]  # 評測認的是我們這邊的名字
    late = serve_transformers.Forwarder("http://the-organizer:8000", "E0", stop_after=0, workers=1, served_name="x")
    assert late.handle(body) == late.wall_clock_error() and late.models()[0] == 400  # 到期一律 400
    forwarder.pool.shutdown()
    late.pool.shutdown()


def test_transformers_server_rejects_bad_sampling_parameters_without_touching_the_worker() -> None:
    # 取樣參數不合法（例如 top_p 是字串）：只回這一筆 400，不排進去、不讓 worker 死
    engine = _engine_without_a_model(_Clock(0.0), stop_after=None)
    status, payload = engine.handle({"temperature": 0.7, "top_p": "0.95", "messages": []})
    assert (status, payload["error"]["type"]) == (400, "invalid_request") and "top_p" in payload["error"]["message"]
    assert len(engine.pending) == 0 and not engine.waiters
    fine = {"temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0, "messages": []}
    assert serve_transformers.sampling_problem(fine) is None
    for broken in (
        {"temperature": True},
        {"top_p": 1.5},
        {"top_k": 1.5},
        {"max_tokens": "many"},
        {"messages": "x"},
        {"repetition_penalty": 0},
    ):
        assert serve_transformers.sampling_problem({**fine, **broken}) is not None, broken
    assert engine.handle({"timeout": "soon", "messages": []})[0] == 400
    forward = serve_transformers.Forwarder("http://upstream", "E0", stop_after=None, workers=1)
    assert forward.handle({"top_k": 1.5, "messages": []})[0] == 400  # 轉送的模式也一樣
    forward.pool.shutdown()


def test_transformers_server_rejects_values_it_cannot_convert_and_never_lets_one_kill_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sol 的審查：top_k 給 10 的 400 次方過得了 1808a838 的驗證，換算成 float 時丟例外，worker 跟著死、大家變 503
    fine = {"temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0, "messages": []}
    for broken in (
        {"top_k": 10**400},
        {"temperature": 10**400},
        {"temperature": float("nan")},
        {"top_p": float("inf")},
        {"repetition_penalty": float("nan")},
        {"temperature": 1001},
        {"top_k": -2},
        {"max_tokens": float("inf")},
        {"max_tokens": float("nan")},
        {"max_tokens": 1.9},
        {"max_tokens": True},
        {"max_tokens": False},
        {"max_tokens": "2"},
    ):
        assert serve_transformers.sampling_problem({**fine, **broken}) is not None, broken
    # max_tokens 原本的值是整數就好（2048.0 可以）；給 0 或 0.0 仍然是「沒給」（跟以前一樣）
    assert serve_transformers.sampling_problem({**fine, "max_tokens": 2048.0}) is None
    assert serve_transformers.sampling_problem({**fine, "max_tokens": 0}) is None
    assert serve_transformers.sampling_problem({**fine, "max_tokens": 0.0}) is None
    assert serve_transformers.cap_of({"max_tokens": 2048.0}) == 2048
    assert serve_transformers.cap_of({"max_tokens": 0}) == 512
    # 換算本身不丟例外：換算不了的當作沒帶，數值夾在上下限裡（HTTP 那一層已經擋掉，這裡是不讓 worker 死的最後一道）
    assert serve_transformers.sampling_kwargs([{**fine, "temperature": 10**400}]) == {"do_sample": False}
    assert serve_transformers.sampling_kwargs([{**fine, "top_k": 10**400, "top_p": 3}]) == {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 1.0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    engine = _engine_without_a_model(_Clock(0.0), stop_after=None)
    status, payload = engine.handle({**fine, "top_k": 10**400})
    assert (status, payload["error"]["type"]) == (400, "invalid_request") and len(engine.pending) == 0
    for bad_timeout in ({"timeout": float("nan")}, {"timeout": float("inf")}, {"timeout": -5}, {"timeout": 10**400}):
        assert engine.handle({"messages": [], **bad_timeout})[0] == 400, bad_timeout
    # 萬一有換算會丟例外的請求已經在佇列裡：只回它 400，別的照常，worker 不死
    original = serve_transformers.sampling_key

    def raising(body: dict) -> tuple:
        if body.get("top_k") == 10**400:
            raise OverflowError("int too large to convert to float")
        return original(body)

    monkeypatch.setattr(serve_transformers, "sampling_key", raising)
    poison = {"body": {**fine, "top_k": 10**400}, "reply": queue.Queue(maxsize=1)}
    good = {"body": dict(fine), "reply": queue.Queue(maxsize=1)}
    engine.pending.put(poison)
    engine.pending.put(good)
    assert engine.pending.take(original(fine), timeout=0) is good  # 挑同批的時候跳過它，不丟例外
    engine.tick([])  # 輪到它開頭的那一批：只回它 400
    assert poison["reply"].get_nowait()[0] == 400 and len(engine.pending) == 0


def test_the_forwarder_turns_upstream_failures_into_structured_502s_and_never_sends_after_the_deadline() -> None:
    nobody = serve_transformers.Forwarder(
        "http://127.0.0.1:9", "E0", stop_after=None, workers=1, served_name="s"
    )  # 沒有人在那個埠聽
    status, payload = nobody.handle({"messages": [], "timeout": 5})
    assert (status, payload["error"]["type"]) == (502, "upstream")
    assert nobody.models()[:1] == (502,) and nobody.models()[1]["error"]["type"] == "upstream"
    nobody.pool.shutdown()

    broken = serve_transformers.Forwarder("http://upstream", "E0", stop_after=None, workers=1)
    broken._send = lambda path, payload: (200, "not json")  # type: ignore[method-assign]
    assert broken.handle({"messages": []})[0] == 502
    expiring = serve_transformers.Forwarder("http://upstream", "E0", stop_after=0, workers=1)
    assert expiring.handle({"messages": []}) == expiring.wall_clock_error()
    assert expiring._send("/v1/chat/completions", {}) == (0, None)  # 排到它的時候已經到期：不送出去
    late = serve_transformers.Forwarder("http://upstream", "E0", stop_after=None, workers=1)
    late._send = lambda path, payload: (0, None)  # type: ignore[method-assign]
    assert late.handle({"messages": []}) == late.wall_clock_error()  # 送出去以前到期：回 400，不是 502
    for forwarder in (broken, expiring, late):
        forwarder.pool.shutdown()


def _stub_upstream() -> http.server.ThreadingHTTPServer:
    """假的主辦端點：/v1/models 回 404；/never 收了請求以後一直不回；POST 的回應每 0.05 秒只送一個 byte。"""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *unused) -> None:
            pass

        def trickle(self, body: bytes, status: int) -> None:  # 回應的本文每 0.05 秒只送一個 byte
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                for byte in body:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass  # 我們這邊到期走了

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/slow-error":  # 錯誤的本文慢慢送（全部送完要 3.6 秒）
                self.trickle(b'{"error": "not found slowly"}' * 2, status=404)
            elif self.path == "/truncated-error":  # 錯誤的本文被截斷：Content-Length 說 100 個 bytes，只送 10 個就關
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"0123456789")
                self.wfile.flush()
                self.close_connection = True
            elif self.path == "/garbage":  # 不是 HTTP 的回應：狀態列壞掉
                self.wfile.write(b"not-http\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                time.sleep(5)  # 一直不回

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = b'{"choices": [{"message": {"content": "slow"}}]}' * 2
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                for byte in body:  # 每 0.05 秒一個 byte：全部送完要 3.5 秒
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass  # 我們這邊到期走了

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_the_forwarder_is_bounded_by_the_absolute_wall_clock_and_keeps_the_upstream_status() -> None:
    # Sol 的審查：max(1.0, 剩餘) 會超過不到一秒的預算；socket 的逾時只管單一次讀，慢吞吞的上游拖得過牆鐘；
    # /v1/models 的錯被改寫成 502
    server = _stub_upstream()
    upstream = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        rushed = serve_transformers.Forwarder(upstream, "E0", stop_after=0.3, workers=2)
        started = time.monotonic()
        assert rushed._send("/never", None) == (0, None)  # 0.3 秒到期：等到期就回，不是墊到 1 秒
        assert 0.25 < time.monotonic() - started < 0.9
        trickled = serve_transformers.Forwarder(upstream, "E0", stop_after=1.0, workers=2)
        started = time.monotonic()
        assert trickled.handle({"messages": []}) == trickled.wall_clock_error()  # 回應收到一半就到期
        assert time.monotonic() - started < 2.5  # 全部收完要 3.5 秒
        missing = serve_transformers.Forwarder(upstream, "E0", stop_after=None, workers=1)
        assert missing.models()[0] == 404  # 上游的 HTTP 狀態原樣回，不改寫成 502
        slow_error = serve_transformers.Forwarder(upstream, "E0", stop_after=1.0, workers=1)
        started = time.monotonic()
        assert slow_error._send("/slow-error", None) == (0, None)  # 到期就回牆鐘的 400，不回過期以後的 404
        assert time.monotonic() - started < 2.5
        truncated = serve_transformers.Forwarder(upstream, "E0", stop_after=None, workers=1)
        answered = truncated._send(
            "/truncated-error", None
        )  # 錯誤的本文被截斷：不丟例外，上游的狀態照樣回（沙盒負責人的審查）
        assert answered[0] == 404 and answered[1]["error"]["type"] == "upstream"
        garbage = truncated._send("/garbage", None)  # 不是 HTTP 的回應：結構化的 502，不是例外
        assert garbage[0] == 502 and garbage[1]["error"]["type"] == "upstream"
        for forwarder in (rushed, trickled, missing, slow_error, truncated):
            forwarder.pool.shutdown()
    finally:
        server.shutdown()
        server.server_close()


_FAKE_SERVER = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]


def value(flag):
    return args[args.index(flag) + 1] if flag in args else None


name, limits = value("--name"), value("--limits-file")
if limits:
    limits_json = {"gpu_total_gib": 80.0, "gpu": "fake", "attention": "sdpa", "rows_total": 7, "batch": 4, "slots": 2}
    if not __import__("os").environ.get("FAKE_SERVER_NO_REVISION"):
        # 真的伺服器多寫這兩個；讀不到 revision 的時候沒有
        limits_json.update(model=name, revision="0123456789abcdef0123456789abcdef01234567")
    open(limits, "w").write(json.dumps(limits_json) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *unused):
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": name}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


HTTPServer(("127.0.0.1", int(value("--port"))), Handler).serve_forever()
"""

_FAKE_EVAL = r"""#!/usr/bin/env bash
# 假的 eval_e0_e1.sh：記下參數，寫出評測會寫的軌跡檔（兩列寫完、一列被牆鐘停下來）
out=""; seed=""; temperature="0"; arm=""; prefix=""; all_args="$*"
while [ $# -gt 0 ]; do
  case "$1" in --out) out="$2"; shift ;; --seeds) seed="$2"; shift ;; --temperature) temperature="$2"; shift ;; --arm) arm="$2"; shift ;; --prefix) prefix="$2"; shift ;; esac
  shift
done
printf '%s\n' "$all_args" > "$out/eval-args.txt"
if [ "${FAKE_EVAL_HANG:-}" = 1 ]; then   # 像卡住的評測：兩個會聽 TERM 的子行程、一個把 TERM 擋掉的，自己卡在 wait（試硬殺那一條）
  sleep 60 & sleep 60 &
  (trap "" TERM; while :; do sleep 1; done) &   # 不理 TERM 的那一個：少了 KILL 那一步，它會留下來
  jobs -p > "$out/hung-pids.txt"
  wait
fi
# 檔名照真的 eval_e0_e1.sh：前綴從 --prefix，不然從 --arm（E2b → e2），都沒有就是 e0；溫度帶在名字裡（-t0、-t0.7）
[ -n "$prefix" ] || prefix="e$([ -n "$arm" ] && echo "${arm:1:1}" || echo 0)"
stem="$out/$prefix-t$temperature-$seed"
printf '%s\n' '{"rollout": {"max_tokens": 2048, "temperature": '"$temperature"', "top_p": 0.95, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}}' \
  '{"id": "a", "group": "normal", "reward": 2.0, "success": true}' \
  '{"id": "b", "group": "normal", "reward": 1.0, "success": false}' \
  '{"id": "c", "group": "normal", "reward": null, "success": null, "generation_error": "Error code: 400 - {'"'"'error'"'"': {'"'"'type'"'"': '"'"'wall_clock'"'"'}}"}' > "$stem.jsonl"
echo '[{"reward": 1.5}]' > "$stem.json"
echo "fake eval: $stem"
"""

_SHIM = r"""#!/usr/bin/env bash
# 假的 python：自己生模式換成假的伺服器（不載模型）；轉送模式跟其他的都交給真的 python3（含 -m evidencego.judge_summary）
if [ "$1" = "-m" ] && [ "$2" = "evidencego.serve_transformers" ] && [[ " $* " != *" --forward "* ]]; then
  shift 2
  exec python3 "$FAKE_SERVER_PY" "$@"
fi
exec python3 "$@"
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _dry_env(tmp_path: Path, name: str, **environment: str) -> tuple[Path, dict[str, str]]:
    """準備一份只有需要的檔的副本（repo 的根目錄）跟環境變數：假的伺服器、假的評測、假的 halo，不需要 GPU。"""
    root = tmp_path / name
    shutil.copytree(REPO / "evidencego", root / "evidencego", ignore=shutil.ignore_patterns("__pycache__"))
    for relative in (
        "halo/__init__.py",
        "halo/environments/rollouts/eval_runner.py",
        "halo/environments/rollouts/episode_loop.py",
        "halo/entrypoints/eval_contract.py",
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("# 假的\n", encoding="utf-8")
    (root / "evidencego" / "eval_e0_e1.sh").write_text(_FAKE_EVAL, encoding="utf-8")
    fake_server = tmp_path / f"{name}-fake-server.py"
    fake_server.write_text(_FAKE_SERVER, encoding="utf-8")
    shim = tmp_path / name / "-bin" / "python"  # 不放進 root：root 是 repo 的根目錄
    shim.parent.mkdir()
    shim.write_text(_SHIM, encoding="utf-8")
    shim.chmod(0o755)
    port = _free_port()
    environment = {
        "EVAL_OUT": str(tmp_path / f"{name}-out"),
        "EVAL_ROWS": "3",
        "EVAL_BUDGET_S": "120",
        "EVAL_PORT": str(port),
        **environment,
    }
    env = {
        **os.environ,
        "PATH": f"{shim.parent}{os.pathsep}{os.environ.get('PATH', '')}",
        "FAKE_SERVER_PY": str(fake_server),
        **environment,
    }
    if env.get("EVAL_OUT") == "":  # EVAL_OUT="" 表示這一輪故意不給（評審跑的是不帶環境變數的指令）
        del env["EVAL_OUT"]
    return root, env


def _dry_run(tmp_path: Path, name: str, **environment: str) -> subprocess.CompletedProcess[str]:
    """跑一次 eval_in_hopper.sh，跑到它自己結束。"""
    root, env = _dry_env(tmp_path, name, **environment)
    return subprocess.run(
        ["bash", "evidencego/eval_in_hopper.sh"], cwd=root, env=env, capture_output=True, text=True, timeout=120
    )


def _eval_args(tmp_path: Path, name: str) -> list[str]:
    (arguments,) = list((tmp_path / f"{name}-out").glob("run-*/eval-args.txt"))
    return arguments.read_text(encoding="utf-8").split()


def test_eval_in_hopper_runs_end_to_end_in_its_default_mode(tmp_path: Path) -> None:
    # 評審跑的就是這一條。cd3025d9fd 起 BASE 只在轉送那個分支裡設，這一條以「BASE: unbound variable」中止，乾跑才抓得到
    done = _dry_run(tmp_path, "default")
    assert done.returncode == 0, done.stdout + done.stderr
    # 給評審看的第一行：量的是哪一個模型、載到的 revision、溫度
    assert done.stdout.splitlines()[0].startswith(
        "量的是 模型 Qwen/Qwen3-4B-Instruct-2507（revision 0123456789abcdef0123456789abcdef01234567）、"
        "溫度 0（貪心，沒有取樣的種子）：1 列沒跑完，原因是牆鐘"
    )
    assert '"mean_reward": 1.1667' in done.stdout  # (2 + 1 + 0.5) 除以 3：沒跑完的列照 WP15b 算 0.5
    arguments = _eval_args(tmp_path, "default")
    assert arguments[arguments.index("--max-workers") + 1] == "7"  # 照伺服器的 limits.json
    assert arguments[arguments.index("--temperature") + 1] == "0" and "--seed" not in arguments
    assert arguments[arguments.index("--vllm") + 1].startswith("http://127.0.0.1:")
    assert arguments[arguments.index("--num-examples") + 1] == "3"
    assert (
        "halo 載自" in done.stdout and "評測吃得到 --seed" in done.stdout
    )  # 摘要印出 halo 載自哪裡、評測吃不吃 --seed


def test_eval_in_hopper_forwards_to_the_organizers_endpoint_with_the_seed_protocol(tmp_path: Path) -> None:
    upstream_port = _free_port()

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *unused) -> None:
            pass

        def do_GET(self) -> None:  # 主辦的端點只認得它自己的模型名
            body = json.dumps({"object": "list", "data": [{"id": "/models/qwen"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.HTTPServer(("127.0.0.1", upstream_port), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        done = _dry_run(
            tmp_path, "forward", EVAL_BASE_URL=f"http://127.0.0.1:{upstream_port}", EVAL_MODEL="E0", EVAL_SEED="7"
        )
    finally:
        server.shutdown()
    assert done.returncode == 0, done.stdout + done.stderr
    # 轉送：這邊沒有載模型，寫上游認得的名稱
    assert done.stdout.splitlines()[0].startswith(
        f"量的是 模型 E0（經我們的轉送到 http://127.0.0.1:{upstream_port}，這邊沒有載模型）、seed 7、溫度 0.7："
        "1 列沒跑完，原因是牆鐘"
    )
    arguments = _eval_args(tmp_path, "forward")
    assert arguments[arguments.index("--max-workers") + 1] == "32"  # 轉送那條的預設，不是空的
    assert (
        arguments[arguments.index("--temperature") + 1] == "0.7" and arguments[arguments.index("--seeds") + 1] == "7"
    )
    (log,) = list((tmp_path / "forward-out").glob("run-*/run.log"))
    assert "轉送：上游連得上" in log.read_text(encoding="utf-8")  # 兩種模式都先等伺服器就緒才放評測進去


def test_eval_in_hopper_names_the_measured_model_on_the_first_line_and_in_run_log(tmp_path: Path) -> None:
    # 評審那一輪要從 stdout 的第一行就看得出量的是哪一個模型（指令帶的名稱或路徑、伺服器載到的 revision）、
    # seed 跟溫度。沒給 seed 的那一輪是貪心，沒有取樣的種子（SEED 只是檔名的一部分），不能印一個像取樣種子的 seed。
    revision = "0123456789abcdef0123456789abcdef01234567"
    named = f"量的是 模型 org/measured（revision {revision}）、"
    sampled = _dry_run(tmp_path, "measured", EVAL_MODEL="org/measured", EVAL_SEED="20261209")
    assert sampled.returncode == 0, sampled.stdout + sampled.stderr
    first, second, *_ = sampled.stdout.splitlines()
    # 給評審看的那一句（幾列沒跑完、為什麼）接在後面，還在同一行
    assert first.startswith(named + "seed 20261209、溫度 0.7：1 列沒跑完，原因是牆鐘")
    assert second.startswith('{"headline"')  # 總結的 JSON 從第二行開始，跟以前一樣
    (log,) = list((tmp_path / "measured-out").glob("run-*/run.log"))
    assert "[judge] 量的是 模型 org/measured（revision " + revision + "）、seed 20261209、溫度 0.7" in (
        log.read_text(encoding="utf-8")
    )
    greedy = _dry_run(tmp_path, "greedy", EVAL_MODEL="org/measured")
    assert greedy.returncode == 0, greedy.stdout + greedy.stderr
    greedy_first = greedy.stdout.splitlines()[0]
    assert greedy_first.startswith(named + "溫度 0（貪心，沒有取樣的種子）：1 列沒跑完")
    assert "seed" not in greedy_first.split("：")[0]  # 貪心那一輪不寫 seed
    plain = _dry_run(tmp_path, "no-revision", EVAL_MODEL="/models/e2b", FAKE_SERVER_NO_REVISION="1")
    assert plain.returncode == 0, plain.stdout + plain.stderr
    assert plain.stdout.splitlines()[0].startswith(
        "量的是 模型 /models/e2b（沒有 revision：本機路徑，或伺服器沒有寫）、溫度 0（貪心，沒有取樣的種子）：1 列沒跑完"
    )


def test_eval_in_hopper_passes_the_arm_unless_the_base_model_is_given_by_name(tmp_path: Path) -> None:
    # 提交的 run.command 跟評審跑的 eval_command 都沒有帶 arm。以前預設 E0，別的權重一啟動就被 eval_e0_e1.sh 擋下
    # （退出 2：「--model 不是原始模型，一定要給 --arm」）：匿名跑的那兩支就是這樣死的。現在沒給就照模型。
    base = "Qwen/Qwen3-4B-Instruct-2507"

    def arm_of(name: str) -> list[str]:
        arguments = _eval_args(tmp_path, name)
        return [arguments[arguments.index("--arm") + 1]] if "--arm" in arguments else []

    by_name = _dry_run(tmp_path, "by-name", EVAL_MODEL=base)
    assert by_name.returncode == 0, by_name.stdout + by_name.stderr
    assert arm_of("by-name") == []  # 維持不帶：跟以前 E0 那些輪一樣
    submitted = _dry_run(tmp_path, "submitted", EVAL_MODEL="calpaliu/evidencego-e2b-qwen3-4b")
    assert submitted.returncode == 0, submitted.stdout + submitted.stderr
    assert arm_of("submitted") == ["E2b"]
    cached = _dry_run(
        tmp_path, "cached", EVAL_MODEL="/cache/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/abc123"
    )
    assert cached.returncode == 0, cached.stdout + cached.stderr
    assert arm_of("cached") == ["E0"]  # 原始模型給路徑：要帶 --arm E0 才過得了那道守衛
    explicit = _dry_run(tmp_path, "explicit", EVAL_MODEL=base, EVAL_ARM="E1")
    assert explicit.returncode == 0, explicit.stdout + explicit.stderr
    assert arm_of("explicit") == ["E1"]  # 明給的優先


def test_loaded_revision_reads_the_commit_from_the_cache_and_is_none_for_a_local_path(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")  # 函式從 huggingface_hub 的常數拿快取的位置
    # transformers 5.24 的 config 不記 commit（沒有 _commit_hash）：revision 從快取的 snapshots/<commit>/config.json 讀
    cache = tmp_path / "cache"
    commit = "0123456789abcdef0123456789abcdef01234567"
    snapshot = cache / "models--org--name" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (cache / "models--org--name" / "refs").mkdir(parents=True)
    (cache / "models--org--name" / "refs" / "main").write_text(commit, encoding="utf-8")
    assert serve_transformers.loaded_revision("org/name", cache_dir=str(cache)) == commit
    assert serve_transformers.loaded_revision("org/never-cached", cache_dir=str(cache)) is None  # 快取裡沒有這個 repo
    assert serve_transformers.loaded_revision(str(tmp_path), cache_dir=str(cache)) is None  # 本機路徑沒有 revision


def test_eval_in_hopper_writes_outside_the_repo_when_eval_out_is_not_set(tmp_path: Path) -> None:
    # 評審跑的是不帶環境變數的指令：輸出只能落在 EVAL_OUT 或系統暫存，不會長在 repo 裡（沙盒負責人，bus 1077）
    done = _dry_run(tmp_path, "no-out", EVAL_OUT="", TMPDIR=str(tmp_path / "tmp"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (tmp_path / "no-out" / "eval-output").exists()  # repo 的副本裡沒有長出 eval-output
    (run,) = list((tmp_path / "tmp" / "evidencego-judge").glob("run-*"))  # 落在系統暫存底下
    log = (run / "run.log").read_text(encoding="utf-8")
    assert "系統暫存" in log and "repo 底下" not in log
    assert (run / "summary.txt").is_file() and str(run) in done.stdout  # 摘要的最後一行告訴評審輸出在哪裡


def test_eval_in_hopper_refuses_output_locations_that_resolve_inside_the_repo(tmp_path: Path) -> None:
    # Sol 的審查：EVAL_OUT 指到 repo 裡（例如 .）、或 TMPDIR 在 repo 裡時，輸出還是會落在 repo。候選路徑先解析，在 repo 裡的不收
    root = tmp_path / "inside-out"  # repo 的副本（_dry_run 會在這裡放一份 evidencego/）
    done = _dry_run(tmp_path, "inside-out", EVAL_OUT=str(root / "eval-output"), TMPDIR=str(tmp_path / "tmp"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "EVAL_OUT 指定的" in done.stderr and "在 repo 裡，不收" in done.stderr
    assert not (root / "eval-output").exists()  # 剛建立的空目錄收回去了
    assert list((tmp_path / "tmp" / "evidencego-judge").glob("run-*"))  # 退到系統暫存
    both = _dry_run(tmp_path, "both-inside", EVAL_OUT=".", TMPDIR=str(tmp_path / "both-inside" / "tmp"))
    assert both.returncode == 1 and "兩個都不能用" in both.stderr  # 兩個都在 repo 裡：寧可退出 1


def _is_running(pid: int) -> bool:
    """這個 pid 還在跑嗎：看 ps 的狀態，殭屍（Z）算已經走了；沒有 ps 的時候退回 os.kill(pid, 0)。"""
    try:
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    return bool(state) and not state.startswith("Z")


def _kill_leftovers(pids: list[int]) -> None:
    """測試失敗的時候順手把評測底下的子行程殺掉，不留會無限迴圈的行程。"""
    for pid in pids:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


def test_eval_in_hopper_hard_kills_a_hung_eval_together_with_its_children(tmp_path: Path) -> None:
    # 外層的上限過了評測還沒停：整個 process group 先 TERM、寬限以後 KILL，退出碼 124 走「評測自己沒跑完」那一條。
    # 1808a838 這一條的 wait 沒有擋：set -e 之下被殺的評測回 143，腳本直接跳出，評審看不到 run.log 的尾巴（Sol 的審查）
    started = time.monotonic()
    done = _dry_run(tmp_path, "hung", FAKE_EVAL_HANG="1", EVAL_HARD_AFTER_S="3", EVAL_TERM_GRACE_S="1")
    elapsed = time.monotonic() - started
    (pids,) = list((tmp_path / "hung-out").glob("run-*/hung-pids.txt"))
    children = [int(pid) for pid in pids.read_text(encoding="utf-8").split()]
    try:
        assert done.returncode == 1, done.stdout + done.stderr
        assert "退出碼 124" in done.stdout and "run.log 的最後 30 行" in done.stdout
        assert elapsed < 30  # 3 秒的上限加 1 秒的寬限，加上啟動跟輪詢的零頭；不是等到 120 秒的牆鐘
        assert (
            len(children) == 3
        )  # 兩個會聽 TERM 的 sleep、一個把 TERM 擋掉的：少了 KILL 那一步，後者會留下來（Sol 的審查）
        assert not any(_is_running(pid) for pid in children)  # 評測底下的子行程一起走了
    finally:
        _kill_leftovers(children)


def test_eval_in_hopper_kills_the_eval_group_when_it_is_terminated_from_outside(tmp_path: Path) -> None:
    # Sol 的審查：腳本在評測還在跑的時候被外面的訊號結束，cleanup 以前只殺伺服器，評測那一組會留下來
    root, env = _dry_env(tmp_path, "signalled", FAKE_EVAL_HANG="1")
    script = subprocess.Popen(
        ["bash", "evidencego/eval_in_hopper.sh"],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out = tmp_path / "signalled-out"
    deadline = time.monotonic() + 20
    while not list(out.glob("run-*/hung-pids.txt")) and time.monotonic() < deadline:
        time.sleep(0.1)
    try:
        time.sleep(0.3)  # 等檔案寫完
        (pids,) = list(out.glob("run-*/hung-pids.txt"))  # 評測卡住了，它的子行程都在
        children = [int(pid) for pid in pids.read_text(encoding="utf-8").split()]
        assert len(children) == 3
        script.send_signal(signal.SIGTERM)
        assert script.wait(timeout=20) in (143, -15)  # 照樣是被 TERM 結束的，退出碼沒有被蓋掉
        script.communicate(timeout=10)
        time.sleep(0.5)
        assert not any(_is_running(pid) for pid in children)  # 評測那一組（含不理 TERM 的）跟著走了
    finally:
        for found in out.glob("run-*/hung-pids.txt"):
            _kill_leftovers([int(pid) for pid in found.read_text(encoding="utf-8").split()])
        if script.poll() is None:
            script.kill()
        script.communicate(timeout=10)
