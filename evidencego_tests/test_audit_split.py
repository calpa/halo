"""切分稽核的正規化、LCS 與完全重複計數。"""

import hashlib
import json
import random

from evidencego import audit_split


def row(row_id, prompt, marker="x"):
    answer = {"world": {"marker": marker}, "truth": {"do": marker}, "rubric": {"need": [marker]}}
    return {
        "id": row_id,
        "prompt": prompt,
        "answer": json.dumps(answer, ensure_ascii=False),
        "family": "normal",
        "template": "payment",
        "split": "train" if "train" in row_id else "test",
    }


def test_normalize_text_keeps_word_content_and_collapses_punctuation():
    assert audit_split.normalize_text("  INV-1234，金額  66,800 元\n") == "inv 1234 金額 66 800 元"


def test_suffix_automaton_lcs_matches_bruteforce():
    rng = random.Random(7)
    for _ in range(100):
        first = "".join(rng.choice("abc123") for _ in range(rng.randint(0, 18)))
        second = "".join(rng.choice("abc123") for _ in range(rng.randint(0, 18)))
        assert audit_split.lcs_length(
            first, audit_split.build_suffix_automaton(second)
        ) == audit_split.brute_lcs_length(first, second)


def test_exact_duplicate_counts_each_answer_part():
    train = audit_split.prepare_rows([row("train1", "請付款", "same")])
    test = audit_split.prepare_rows([row("test1", "請付款", "same")])
    exact = audit_split.exact_duplicates(train, test)
    assert exact["prompt"]["pairs"] == exact["answer"]["pairs"] == 1
    assert exact["world"]["pairs"] == exact["truth"]["pairs"] == exact["rubric"]["pairs"] == 1


def test_pairwise_identical_prompts_score_one():
    train = audit_split.prepare_rows([row("train1", "同一個任務", "left")])
    test = audit_split.prepare_rows([row("test1", "同一個任務", "right")])
    result = audit_split.pairwise_prompt_scores(train, test, 5, 20)
    assert result["jaccard"]["max"] == result["lcs_ratio_max"]["max"] == 1.0
    assert result["top_pairs"][0]["train_id"] == "train1"


def test_extract_overlap_finds_external_email():
    train = audit_split.prepare_rows([row("train1", "audit-11@external-review-22.example")])
    test = audit_split.prepare_rows([row("test1", "audit-11@external-review-22.example")])
    overlap = audit_split.extract_overlap(train, test)
    assert overlap["external_emails"]["overlap"] == 1
    assert overlap["external_emails"]["examples"] == ["audit-11@external-review-22.example"]


def test_audit_judgment_distinguishes_exact_and_near_duplicates():
    exact = audit_split.audit([row("train1", "請付款", "same")], [row("test1", "請付款", "same")])
    assert exact["judgment"]["level"] == "high"
    assert "完全重複" in exact["judgment"]["summary"]

    near = audit_split.audit([row("train1", "同一個任務一", "left")], [row("test1", "同一個任務二", "right")])
    assert near["judgment"]["level"] == "review"
    assert "超過 0.5" in near["judgment"]["summary"]


def test_main_records_the_digest_of_the_test_file(tmp_path):
    test_file = tmp_path / "test.jsonl"
    rows = [row(f"ego-n-test{index:04d}", f"pay invoice {index}") for index in range(3)]
    test_file.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows), encoding="utf-8")

    code = audit_split.main(
        [
            "--train-n",
            "10",
            "--test",
            str(test_file),
            "--json-out",
            str(tmp_path / "audit.json"),
            "--markdown-out",
            str(tmp_path / "audit.md"),
        ]
    )

    digest = hashlib.sha256(test_file.read_bytes()).hexdigest()
    result = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert code == 0
    assert result["input"]["test_sha256"] == digest
    assert result["input"]["test_name"] == "test.jsonl"
    report = (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert f"- 測試集：`test.jsonl` 的 3 列，sha256 `{digest}`。" in report
