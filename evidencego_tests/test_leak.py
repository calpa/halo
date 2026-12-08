"""answer 絕不能進到模型看得到的訊息裡（規格第 9 節 (a)）。

對每一局找出所有模型看得到的文字（任務、第一個觀察、每一次工具的結果、SFT 的訓練文字、存下來的軌跡），
找 answer 裡 world、truth、rubric 的特徵字串：找到就紅燈。
"""

import json
import random
from typing import Any

from evidencego import baselines, scenario
from evidencego.baselines import BASELINES
from evidencego.env import EvidenceGoEnvironment
from evidencego.expert_to_sft import sft_rows
from evidencego.halo_stub import serialize_trajectory
from evidencego.scenario import FAMILIES


def sample(pool, count):
    return [row for family in FAMILIES for row in [item for item in pool if item["family"] == family][:count]]


def strings(obj: Any) -> str:
    if isinstance(obj, str):
        return obj + "\n"
    if isinstance(obj, dict):
        return "".join(strings(value) for value in obj.values())
    if isinstance(obj, list):
        return "".join(strings(value) for value in obj)
    return ""


def visible(run):
    return strings([run["prompt"], run["start"], *[turn["observation"] for turn in run["turns"]]])


def assert_no_leak(text, row, markers):
    assert row["answer"] not in text
    for marker in markers:
        assert f'"{marker}"' not in text, marker
    _, truth, rubric = scenario.load_answer(row)
    assert json.dumps(truth, ensure_ascii=False) not in text and json.dumps(rubric, ensure_ascii=False) not in text


def test_markers_are_the_hidden_keys(pool):
    markers = scenario.hidden_markers(sample(pool, 1)[0]["answer"])
    assert {"truth", "rubric", "world", "required_checks"} <= set(markers)
    assert not {"entity", "field", "amount", "value", "source"} & set(markers)  # 工具觀察本來就有的鍵不算


def test_observations_never_carry_the_answer(pool):
    for row in sample(pool, 8):
        markers = scenario.hidden_markers(row["answer"])
        for name in BASELINES:
            assert_no_leak(visible(baselines.run_baseline(name, row, 0)), row, markers)


def test_saved_trajectory_has_no_answer(pool):
    instance = EvidenceGoEnvironment()
    for row in sample(pool, 4):
        markers = scenario.hidden_markers(row["answer"])
        for name in BASELINES:
            run = baselines.play_with_env(instance, row, baselines.plan(name, row, random.Random(1)))
            saved = serialize_trajectory(run["trajectory"])
            assert_no_leak(strings(saved), row, markers)
            assert (
                "_evidencego" not in saved["info"] and "context" not in saved["info"]
            )  # Halo 存軌跡時本來就會拿掉 context


def test_sft_text_never_carries_the_answer(pool):
    rows = [row for row in pool if row["split"] == "train"][:40] + [row for row in pool if row["split"] == "test"][:40]
    sft, stats = sft_rows(rows, seed=0)
    assert stats["unfinished"] == 0 and stats["rows_out"] == len(rows)
    by_id = {row["id"]: row for row in rows}
    for row in sft:
        source = by_id[row["id"]]
        assert_no_leak(
            json.dumps(row["prompt"], ensure_ascii=False), source, scenario.hidden_markers(source["answer"])
        )
