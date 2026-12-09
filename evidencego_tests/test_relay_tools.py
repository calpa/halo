"""接棒合約跟評測協定標記的測試：起訖不合就不放行，標記寫進 JSON 跟軌跡檔的 meta。"""

import json
import queue
import threading
import time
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
