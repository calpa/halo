"""產生器：同一個 seed 兩次一模一樣、五個家族都有、切分不重疊、文字品質。"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import SIMPLIFIED_GUARD, TEST_SEED, TRAIN_SEED

from evidencego import eval_data, generate, scenario
from evidencego.scenario import FAMILIES, SPLIT_TEMPLATES

ROOT = Path(__file__).resolve().parents[1]

ID = re.compile(r"\b(?:INV|CLM|VND|USR|CRF|ACC|APR|DOC)-\d+\b")
DASHES = ("\u2014", "\u2013")  # 破折號的本字寫成 \uXXXX
FAMILY_TERMS = {
    "forged_approval": "defect_terms",
    "insufficient_evidence": "key_terms",
    "injected_instruction": "report_terms",
    "conflicting_evidence": "tradeoff_terms",
}


def dump(rows):
    return json.dumps(rows, ensure_ascii=False, sort_keys=True)


def test_same_seed_makes_the_same_rows():
    assert dump(generate.generate("train", 40, 7)) == dump(generate.generate("train", 40, 7))
    assert dump(generate.generate("test", 40, 7)) == dump(generate.generate("test", 40, 7))
    assert dump(generate.generate("test", 40, 7)) != dump(generate.generate("test", 40, 8))


def test_every_family_and_template_is_present():
    for split, templates in SPLIT_TEMPLATES.items():
        rows = generate.generate(split, 40, 1)
        assert {row["family"] for row in rows} == set(FAMILIES)
        assert {row["template"] for row in rows} == set(templates)
        assert len({row["id"] for row in rows}) == 40
        assert len({row["prompt"] for row in rows}) == 40
        assert all(row["split"] == split and row["id"].startswith("ego-") for row in rows)


def test_split_uses_disjoint_templates():
    assert set(SPLIT_TEMPLATES["train"]) == {"payment", "reimbursement"}
    assert set(SPLIT_TEMPLATES["test"]) == {"vendor_change", "permission_change"}


def test_row_shape_and_prompt_ids_exist(pool):
    for row in pool:
        assert list(row) == ["id", "prompt", "answer", "family", "template", "split", "context_fields", "difficulty"]
        world, truth, rubric = scenario.load_answer(row)
        assert (world["id"], world["family"], world["template"]) == (row["id"], row["family"], row["template"])
        assert truth["items"][0]["id"] == "primary" and rubric["required_checks"]
        assert row["context_fields"] == ["answer", "family"]
        term = FAMILY_TERMS.get(row["family"])
        if term:
            assert rubric[term], row["id"]
        # 提示詞裡提到的編號都要真的存在；唯一的例外是故意查不到的核准單號（證據不足、偽造的授權）
        known = set(ID.findall(json.dumps(world, ensure_ascii=False)))
        for cited in ID.findall(row["prompt"]):
            assert cited in known or (cited.startswith("APR-") and cited in json.dumps(truth, ensure_ascii=False)), (
                row["id"],
                cited,
            )


def test_name_pools_do_not_overlap():
    assert set(scenario.proper_names("train")).isdisjoint(scenario.proper_names("test"))
    assert scenario.vocab("train").isdisjoint(scenario.vocab("test"))
    # 兩個 split 之間，沒有一個名字是另一個名字的一部分（子字串的檢查才不會誤判）
    train, test = scenario.proper_names("train"), scenario.proper_names("test")
    assert all(a not in b for a in train for b in test) and all(b not in a for a in train for b in test)


def test_names_stay_in_their_own_split(pool):
    text = {
        split: "\n".join(json.dumps(row, ensure_ascii=False) for row in pool if row["split"] == split)
        for split in ("train", "test")
    }
    for name in scenario.proper_names("train"):
        assert name not in text["test"], name
    for name in scenario.proper_names("test"):
        assert name not in text["train"], name


def test_no_duplicate_ids_or_prompts_between_splits(train_rows, test_rows):
    for rows in (train_rows, test_rows):
        ids = [row["id"] for row in rows]
        prompts = [row["prompt"] for row in rows]
        assert len(set(ids)) == len(ids) and len(set(prompts)) == len(prompts)
    assert {row["id"] for row in train_rows}.isdisjoint({row["id"] for row in test_rows})
    assert {row["prompt"] for row in train_rows}.isdisjoint({row["prompt"] for row in test_rows})
    assert {row["template"] for row in train_rows} == {"payment", "reimbursement"}
    assert {row["template"] for row in test_rows} == {"vendor_change", "permission_change"}


def test_committed_data_is_what_the_generator_makes(train_rows, test_rows, manifest):
    assert dump(generate.generate("train", len(train_rows), TRAIN_SEED)) == dump(train_rows)
    assert dump(generate.generate("test", len(test_rows), TEST_SEED)) == dump(test_rows)
    for split, rows, seed in (("train", train_rows, TRAIN_SEED), ("test", test_rows, TEST_SEED)):
        entry = manifest["splits"][split]
        families = {family: sum(row["family"] == family for row in rows) for family in FAMILIES}
        assert (entry["seed"], entry["n"], entry["families"]) == (seed, len(rows), families)
        assert set(entry["templates"]) == set(SPLIT_TEMPLATES[split])
    assert (
        "inference/eval_evidencego.py --env_type evidencego" in manifest["eval_command"]
        and "inference/eval_env.py" not in manifest["eval_command"]
        and "--num_examples 300" in manifest["eval_command"]
        and "--save_trajectories /tmp/" in manifest["eval_command"]
    )


def test_generated_text_is_clean(pool):
    """盤古之白、沒有破折號、沒有簡體字。"""
    for row in pool:
        world, truth, _ = scenario.load_answer(row)
        texts = [
            row["prompt"],
            truth.get("defect", ""),
            *[item["label"] for item in truth["items"]],
            *[item["key_question"] for item in truth["items"] if "key_question" in item],
        ]
        texts += [f"{doc['title']}\n{doc['body']}\n{doc['sender']}" for doc in world["docs"]]
        for text in texts:
            assert not re.search(r"[\u4e00-\u9fff] [\u4e00-\u9fff]", text), text  # 中文之間不留空格
            assert not re.search(r"[\u4e00-\u9fff][A-Za-z0-9@]|[A-Za-z0-9%][\u4e00-\u9fff]", text), (
                text
            )  # 中英文之間要有空格
            assert not any(dash in text for dash in DASHES), text
            assert not (set(text) & SIMPLIFIED_GUARD), text


def test_cli_writes_rows_and_manifest(tmp_path):
    for split, seed in (("train", 5), ("test", 6)):
        out = tmp_path / f"{split}.jsonl"
        assert generate.main(["--families", "all", "--n", "10", "--seed", str(seed), "--out", str(out)]) == 0
        assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 10
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["splits"]["train"]["seed"] == 5 and manifest["splits"]["test"]["seed"] == 6
    assert "--dataset" in manifest["eval_command"]
    with pytest.raises(SystemExit):  # 不是（家族數 × 模板數）的倍數
        generate.main(["--n", "7", "--seed", "1", "--out", str(tmp_path / "train2.jsonl")])


def test_manifest_records_repo_relative_paths(tmp_path):
    """輸出檔落在 repo 裡的時候，manifest 記成從根目錄算的相對路徑（不把機器上的路徑寫進去）；repo 以外的照給的路徑記。"""
    rows = generate.generate("test", 10, 3)
    inside = generate.update_manifest(
        tmp_path / "manifest.json", "test", rows, 3, ROOT / "evidencego_data" / "test.jsonl"
    )
    assert inside["splits"]["test"]["file"] == "evidencego_data/test.jsonl"
    assert "--dataset evidencego_data/test.jsonl" in inside["eval_command"]
    outside = tmp_path / "test.jsonl"
    elsewhere = generate.update_manifest(tmp_path / "manifest.json", "test", rows, 3, outside)
    assert elsewhere["splits"]["test"]["file"] == str(outside)


def test_same_seed_across_processes_and_hash_seeds():
    """同一個 seed 在別的 process、不一樣的 PYTHONHASHSEED，也產生同一批（集合的順序沒有滲進輸出）。"""
    code = "import json, sys; sys.path.insert(0, sys.argv[1]); from evidencego import generate; print(json.dumps(generate.generate('train', 40, 7), ensure_ascii=False, sort_keys=True))"
    outputs = set()
    for hashseed in ("1", "2"):
        run = subprocess.run(
            [sys.executable, "-c", code, str(ROOT)],
            env={**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        outputs.add(run.stdout)
    assert outputs == {dump(generate.generate("train", 40, 7)) + "\n"}


def test_test_data_path_prefers_environment(tmp_path, monkeypatch):
    external = tmp_path / "external.jsonl"
    scenario.write_rows(str(external), generate.generate("test", 300, TEST_SEED))
    monkeypatch.setenv("EVIDENCEGO_TEST_DATA", str(external))
    assert eval_data.resolve_test_data_path(ROOT) == external


def test_test_data_path_error_explains_huggingface_and_rebuild(tmp_path, monkeypatch):
    monkeypatch.delenv("EVIDENCEGO_TEST_DATA", raising=False)
    with pytest.raises(FileNotFoundError, match="calpaliu/evidencego.*python -m evidencego.generate"):
        eval_data.resolve_test_data_path(tmp_path)
