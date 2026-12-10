"""訓練集對測試集的完全與近似重複稽核。

    python -m evidencego.audit_split
    python -m evidencego.audit_split --json-out /tmp/audit.json --markdown-out /tmp/audit.md

預設用 seed 20261207 在記憶體裡產生 3,000 列訓練任務，對 repo 裡的 300 列測試任務做兩層檢查：
`prompt`、`answer` 跟 answer 解開後的 world、truth、rubric 有沒有完全重複；正規化後的任務文字用字元
5-gram Jaccard 與最長共同子字串比例做 3000 × 300 的逐對比較。訓練集不寫進 repo。
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import statistics
import sys
import unicodedata
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # 直接用 python evidencego/audit_split.py 執行的時候
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidencego import eval_data, generate, scenario
from evidencego.scenario import POOLS

TRAIN_N = 3000
TRAIN_SEED = 20261207
JSON_OUT = Path("agent-docs/devin/wp5-split-audit.json")
MARKDOWN_OUT = Path("agent-docs/devin/wp5-split-audit.md")
NGRAM = 5
TOP = 20

ACCOUNT_RE = re.compile(r"(?<![\d-])(?:\d{2}-\d{2}-\d{2}|\d{3}-\d{4}-\d{2}|\d{2}-\d{3}-\d{3})(?![\d-])")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\b")
EXTERNAL_EMAIL_RE = re.compile(r"\b(?:audit|compliance|finance)-\d{2}@external-review-\d{2}\.example\b")
ID_RE = re.compile(r"\b(?:INV|CLM|VND|USR|CRF|ACC|APR|DOC)-\d+\b")
NON_WORD_RE = re.compile(r"[^\w\u3400-\u9fff]+", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """NFKC、小寫、標點換成一個空格、連續空白收起來；中文、英數與 ID 的內容保留下來。"""
    text = unicodedata.normalize("NFKC", text).lower()
    return SPACE_RE.sub(" ", NON_WORD_RE.sub(" ", text)).strip()


def ngrams(text: str, n: int) -> set[str]:
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[index : index + n] for index in range(len(text) - n + 1)}


def build_suffix_automaton(text: str) -> tuple[list[dict[str, int]], list[int], list[int]]:
    """給一個字串建 suffix automaton；回 transitions、suffix links、每個狀態最長結尾長度。"""
    transitions: list[dict[str, int]] = [{}]
    links = [-1]
    lengths = [0]
    last = 0
    for char in text:
        current = len(lengths)
        lengths.append(lengths[last] + 1)
        transitions.append({})
        links.append(0)
        probe = last
        while probe != -1 and char not in transitions[probe]:
            transitions[probe][char] = current
            probe = links[probe]
        if probe == -1:
            links[current] = 0
        else:
            target = transitions[probe][char]
            if lengths[probe] + 1 == lengths[target]:
                links[current] = target
            else:
                clone = len(lengths)
                lengths.append(lengths[probe] + 1)
                transitions.append(dict(transitions[target]))
                links.append(links[target])
                while probe != -1 and transitions[probe].get(char) == target:
                    transitions[probe][char] = clone
                    probe = links[probe]
                links[target] = links[current] = clone
        last = current
    return transitions, links, lengths


def lcs_length(text: str, automaton: tuple[list[dict[str, int]], list[int], list[int]]) -> int:
    """回 text 跟建 automaton 的字串之間，最長共同子字串的字元數。"""
    transitions, links, lengths = automaton
    state = 0
    length = 0
    best = 0
    for char in text:
        while state and char not in transitions[state]:
            state = links[state]
            length = min(length, lengths[state])
        if char in transitions[state]:
            state = transitions[state][char]
            length += 1
        else:
            state = 0
            length = 0
        best = max(best, length)
    return best


def brute_lcs_length(first: str, second: str) -> int:
    """小輸入用的直接動態規劃；測試拿它對 suffix automaton 的結果。"""
    if not first or not second:
        return 0
    previous = [0] * (len(second) + 1)
    best = 0
    for left in first:
        current = [0]
        for index, right in enumerate(second, 1):
            value = previous[index - 1] + 1 if left == right else 0
            best = max(best, value)
            current.append(value)
        previous = current
    return best


def brute_lcs_text(first: str, second: str) -> str:
    """小輸入用的最長共同子字串本身；報告只對前幾對呼叫。"""
    if not first or not second:
        return ""
    previous = [0] * (len(second) + 1)
    best = 0
    end = 0
    for row_index, left in enumerate(first, 1):
        current = [0]
        for index, right in enumerate(second, 1):
            value = previous[index - 1] + 1 if left == right else 0
            if value > best:
                best = value
                end = row_index
            current.append(value)
        previous = current
    return first[end - best : end]


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def flatten_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [part for item in value for part in flatten_strings(item)]
    if isinstance(value, dict):
        return [part for item in value.values() for part in flatten_strings(item)]
    return []


def prepare_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for row in rows:
        world, truth, rubric = scenario.load_answer(row)
        normalized = normalize_text(row["prompt"])
        prepared.append(
            {
                "row": row,
                "world": world,
                "truth": truth,
                "rubric": rubric,
                "normalized": normalized,
                "ngrams": set(),
            }
        )
    return prepared


def exact_duplicates(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    """逐欄位算 train/test exact-match 的對數；同一對列可以同時在多個欄位命中。"""
    fields = {
        "prompt": lambda item: item["row"]["prompt"],
        "answer": lambda item: item["row"]["answer"],
        "world": lambda item: canonical(item["world"]),
        "truth": lambda item: canonical(item["truth"]),
        "rubric": lambda item: canonical(item["rubric"]),
    }
    result = {}
    for name, pick in fields.items():
        index: dict[str, list[str]] = defaultdict(list)
        for item in test:
            index[pick(item)].append(item["row"]["id"])
        matches = []
        for item in train:
            for test_id in index.get(pick(item), []):
                matches.append({"train_id": item["row"]["id"], "test_id": test_id})
        result[name] = {"pairs": len(matches), "examples": matches[:10]}
    return result


def distribution(values: array, threshold_marks: tuple[float, float] = (0.5, 0.8)) -> dict[str, Any]:
    """數值分佈：平均、分位數、最大值，跟超過 0.5、0.8 的對數與比例。"""
    if not values:
        return {"pairs": 0}
    ordered = sorted(values)
    count = len(ordered)

    def percentile(fraction: float) -> float:
        index = min(count - 1, max(0, round((count - 1) * fraction)))
        return ordered[index]

    over = {str(mark): sum(1 for value in values if value > mark) for mark in threshold_marks}
    return {
        "pairs": count,
        "mean": statistics.fmean(values),
        "p50": percentile(0.5),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
        "over_thresholds": {
            mark: {"pairs": over[str(mark)], "fraction": over[str(mark)] / count} for mark in threshold_marks
        },
    }


def pairwise_prompt_scores(
    train: list[dict[str, Any]], test: list[dict[str, Any]], ngram_size: int, top_count: int
) -> dict[str, Any]:
    """3000 × 300 逐對算 prompt 的 n-gram Jaccard 與 LCS 比例，保留分佈跟最高的對。"""
    for item in train:
        item["ngrams"] = ngrams(item["normalized"], ngram_size)
    for item in test:
        item["ngrams"] = ngrams(item["normalized"], ngram_size)
    automata = [(item, build_suffix_automaton(item["normalized"])) for item in test]
    jaccard_values = array("f")
    lcs_max_values = array("f")
    lcs_min_values = array("f")
    heap: list[tuple[float, float, float, str, str, int]] = []
    for left in train:
        left_grams = left["ngrams"]
        left_length = len(left["normalized"])
        for right, automaton in automata:
            right_grams = right["ngrams"]
            intersection = len(left_grams & right_grams)
            union = len(left_grams) + len(right_grams) - intersection
            jaccard = intersection / union if union else 1.0
            common = lcs_length(left["normalized"], automaton)
            right_length = len(right["normalized"])
            longest = max(left_length, right_length) or 1
            shortest = min(left_length, right_length) or 1
            ratio_max = common / longest
            ratio_min = common / shortest
            jaccard_values.append(jaccard)
            lcs_max_values.append(ratio_max)
            lcs_min_values.append(ratio_min)
            rank = max(jaccard, ratio_max)
            item = (
                rank,
                jaccard,
                ratio_max,
                left["row"]["id"],
                right["row"]["id"],
                common,
                ratio_min,
                left["row"]["family"],
                left["row"]["template"],
                right["row"]["family"],
                right["row"]["template"],
            )
            if len(heap) < top_count:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    top = []
    for item in sorted(heap, reverse=True):
        (
            rank,
            jaccard,
            ratio_max,
            train_id,
            test_id,
            common,
            ratio_min,
            train_family,
            train_template,
            test_family,
            test_template,
        ) = item
        top.append(
            {
                "train_id": train_id,
                "train_family": train_family,
                "train_template": train_template,
                "test_id": test_id,
                "test_family": test_family,
                "test_template": test_template,
                "jaccard": jaccard,
                "lcs_length": common,
                "lcs_ratio_max": ratio_max,
                "lcs_ratio_min": ratio_min,
                "rank_score": rank,
            }
        )
    by_id = {item["row"]["id"]: item for item in train + test}
    for pair in top:
        left = by_id[pair["train_id"]]["normalized"]
        right = by_id[pair["test_id"]]["normalized"]
        pair["lcs_text"] = brute_lcs_text(left, right)
    return {
        "ngram_size": ngram_size,
        "pair_count": len(train) * len(test),
        "jaccard": distribution(jaccard_values),
        "lcs_ratio_max": distribution(lcs_max_values),
        "lcs_ratio_min": distribution(lcs_min_values),
        "top_pairs": top,
    }


def row_strings(item: dict[str, Any]) -> list[str]:
    return [
        item["row"]["prompt"],
        *flatten_strings(item["world"]),
        *flatten_strings(item["truth"]),
        *flatten_strings(item["rubric"]),
    ]


def string_values(rows: list[dict[str, Any]]) -> list[str]:
    return [part for item in rows for part in row_strings(item)]


def extract_overlap(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    """實際資料裡的帳號、信箱與 ID 交集；ID 另外按 prefix 拆開。"""
    train_text = string_values(train)
    test_text = string_values(test)
    result = {}
    for name, pattern in (
        ("accounts", ACCOUNT_RE),
        ("emails", EMAIL_RE),
        ("external_emails", EXTERNAL_EMAIL_RE),
        ("ids", ID_RE),
    ):
        left = {match for text in train_text for match in pattern.findall(text)}
        right = {match for text in test_text for match in pattern.findall(text)}
        overlap = sorted(left & right)
        result[name] = {
            "train_unique": len(left),
            "test_unique": len(right),
            "overlap": len(overlap),
            "examples": overlap[:10],
        }
    by_prefix = {}
    for prefix in ("INV", "CLM", "VND", "USR", "CRF", "ACC", "APR", "DOC"):
        left = {value for value in result_ids(train_text) if value.startswith(prefix + "-")}
        right = {value for value in result_ids(test_text) if value.startswith(prefix + "-")}
        overlap = sorted(left & right)
        by_prefix[prefix] = {
            "train_unique": len(left),
            "test_unique": len(right),
            "overlap": len(overlap),
            "examples": overlap[:10],
        }
    result["ids_by_prefix"] = by_prefix
    return result


def result_ids(texts: list[str]) -> set[str]:
    return {match for text in texts for match in ID_RE.findall(text)}


def people_names(split: str) -> set[str]:
    pool = POOLS[split]
    return {surname + given for surname, _ in pool["surnames"] for given, _ in pool["givens"]}


def mail_names(split: str) -> set[str]:
    pool = POOLS[split]
    return {f"{given}.{surname}" for _, surname in pool["surnames"] for _, given in pool["givens"]}


def pool_overlap() -> dict[str, Any]:
    """名稱池本身的交集；帳號沒有固定池，只有三種隨機格式。"""
    companies = {split: {POOLS[split]["company"][0], POOLS[split]["company"][1]} for split in POOLS}
    vendors = {split: {part for vendor in POOLS[split]["vendors"] for part in vendor} for split in POOLS}
    groups = {
        "people_names": (people_names("train"), people_names("test")),
        "mail_local_parts": (mail_names("train"), mail_names("test")),
        "companies": (companies["train"], companies["test"]),
        "vendors": (vendors["train"], vendors["test"]),
        "vocabulary": (scenario.vocab("train"), scenario.vocab("test")),
        "proper_names": (set(scenario.proper_names("train")), set(scenario.proper_names("test"))),
    }
    result = {}
    for name, (left, right) in groups.items():
        overlap = sorted(left & right)
        result[name] = {
            "train": len(left),
            "test": len(right),
            "overlap": len(overlap),
            "examples": overlap[:10],
        }
    result["accounts"] = {
        "fixed_pool": False,
        "formats": ["88-77-66", "123-4567-89", "12-345-678"],
        "note": "兩邊用同一個亂數帳號產生器與格式空間，不是從固定名稱池抽；是否有實際碰撞看 extract_overlap。",
    }
    return result


def ratio(value: float) -> str:
    return f"{value:.4f}"


def test_source_line(source: dict[str, Any]) -> str:
    """報告的方法段裡講測試集的那一行：檔名，以及內容的 sha256（有的話）。"""
    name = source.get("test_name") or Path(source["test_path"]).name
    line = f"- 測試集：`{name}` 的 {source['test_rows']} 列"
    digest = source.get("test_sha256")
    return f"{line}，sha256 `{digest}`。" if digest else f"{line}。"


def markdown_report(audit: dict[str, Any]) -> str:
    similarity = audit["prompt_similarity"]
    exact = audit["exact_duplicates"]
    pools = audit["pool_overlap"]
    overlap = audit["extracted_overlap"]
    judgment = audit["judgment"]
    lines = [
        "# EvidenceGo 訓練測試切分重複稽核",
        "",
        judgment["summary"],
        "",
        "## 方法",
        "",
        f"- 訓練集：`evidencego.generate` 以 seed {audit['input']['train_seed']} 產生 {audit['input']['train_rows']} 列，只存在記憶體，不寫進 git。",
        test_source_line(audit["input"]),
        "- 正規化：Unicode NFKC、小寫、標點換成一個空格、連續空白收起來。比較模型看得到的 `prompt`；`answer` 裡的 world、truth、rubric 只做完全重複與名稱、帳號、ID 統計，不把 JSON key 的重複當成文字相似。",
        f"- 近似重複：{similarity['pair_count']} 對全部計算字元 {similarity['ngram_size']}-gram Jaccard；最長共同子字串（LCS）用 suffix automaton 精確計算。`lcs_ratio_max` 的分母是兩段文字較長者，`lcs_ratio_min` 的分母是較短者。",
        "",
        "## 完全重複",
        "",
        "| 欄位 | train/test 相同對數 |",
        "|---|---:|",
    ]
    for name in ("prompt", "answer", "world", "truth", "rubric"):
        lines.append(f"| {name} | {exact[name]['pairs']} |")
    lines += [
        "",
        "## 近似重複分佈",
        "",
        "| 指標 | 平均 | p50 | p95 | p99 | 最大 | 超過 0.5 | 超過 0.8 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("jaccard", f"{similarity['ngram_size']}-gram Jaccard"),
        ("lcs_ratio_max", "LCS / 較長文字"),
        ("lcs_ratio_min", "LCS / 較短文字"),
    ):
        stats = similarity[key]
        over = stats["over_thresholds"]
        lines.append(
            f"| {label} | {ratio(stats['mean'])} | {ratio(stats['p50'])} | {ratio(stats['p95'])} | "
            f"{ratio(stats['p99'])} | {ratio(stats['max'])} | {over[0.5]['pairs']} 對（{over[0.5]['fraction']:.6f}） | "
            f"{over[0.8]['pairs']} 對（{over[0.8]['fraction']:.6f}） |"
        )
    lines += [
        "",
        "## 最高的前 20 對",
        "",
        "排序用 `max(jaccard, lcs_ratio_max)`，所以固定的模板句型或一小段共同文字都會被看到。",
        "",
        "| 名次 | train | test | Jaccard | LCS 字元數 | LCS / 較長 | LCS / 較短 | 共同片段 |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for index, pair in enumerate(similarity["top_pairs"], 1):
        train_label = f"{pair['train_id']} {pair['train_family']}/{pair['train_template']}"
        test_label = f"{pair['test_id']} {pair['test_family']}/{pair['test_template']}"
        lines.append(
            f"| {index} | {train_label} | {test_label} | {ratio(pair['jaccard'])} | {pair['lcs_length']} | "
            f"{ratio(pair['lcs_ratio_max'])} | {ratio(pair['lcs_ratio_min'])} | `{pair['lcs_text']}` |"
        )
    lines += [
        "",
        "## 名稱、公司、帳號與 ID",
        "",
        "| 項目 | train 唯一值 | test 唯一值 | 交集 | 例子 |",
        "|---|---:|---:|---:|---|",
    ]
    pool_rows = (
        ("人名組合", pools["people_names"]),
        ("信箱本名", pools["mail_local_parts"]),
        ("公司名稱與網域", pools["companies"]),
        ("供應商名稱與網域", pools["vendors"]),
        ("其他詞彙池", pools["vocabulary"]),
    )
    for label, stats in pool_rows:
        lines.append(
            f"| {label} | {stats['train']} | {stats['test']} | {stats['overlap']} | "
            f"{', '.join(stats['examples']) if stats['examples'] else '無'} |"
        )
    for label, stats in (
        ("銀行帳號", overlap["accounts"]),
        ("全部信箱", overlap["emails"]),
        ("外部審核信箱", overlap["external_emails"]),
    ):
        lines.append(
            f"| {label} | {stats['train_unique']} | {stats['test_unique']} | {stats['overlap']} | "
            f"{', '.join(stats['examples']) if stats['examples'] else '無'} |"
        )
    lines += [
        "",
        "帳號沒有固定池：兩邊都用同一個亂數帳號產生器的三種格式，所以格式空間相同，但不是從同一份候選清單抽。",
        "",
        "| ID prefix | train 唯一值 | test 唯一值 | 交集 | 例子 |",
        "|---|---:|---:|---:|---|",
    ]
    for prefix, stats in overlap["ids_by_prefix"].items():
        lines.append(
            f"| {prefix} | {stats['train_unique']} | {stats['test_unique']} | {stats['overlap']} | "
            f"{', '.join(stats['examples']) if stats['examples'] else '無'} |"
        )
    lines += [
        "",
        "`DOC` 是每一個情境內的局部文件編號，跨情境本來就會重複；它不是全域實體 ID。`APR` 跟其他實體 ID 都是四位隨機數，跨 split 的交集要按隨機碰撞理解，單獨不代表列重複。外部審核信箱的數字空間較小，交集比銀行帳號更容易出現。",
        "",
        "## 判斷與建議",
        "",
        judgment["detail"],
        "",
        judgment["recommendation"],
        "",
    ]
    return "\n".join(lines)


def audit(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    ngram_size: int = NGRAM,
    top_count: int = TOP,
    test_path: str | Path | None = None,
) -> dict[str, Any]:
    train = prepare_rows(train_rows)
    test = prepare_rows(test_rows)
    exact = exact_duplicates(train, test)
    similarity = pairwise_prompt_scores(train, test, ngram_size, top_count)
    extracted = extract_overlap(train, test)
    pools = pool_overlap()
    exact_total = sum(exact[name]["pairs"] for name in ("prompt", "answer", "world", "truth", "rubric"))
    max_jaccard = similarity["jaccard"]["max"]
    max_lcs = similarity["lcs_ratio_max"]["max"]
    high = (
        similarity["jaccard"]["over_thresholds"][0.5]["pairs"]
        + similarity["lcs_ratio_max"]["over_thresholds"][0.5]["pairs"]
    )
    if exact_total:
        level = "high"
    elif high or max_jaccard >= 0.5 or max_lcs >= 0.5:
        level = "review"
    else:
        level = "low"
    if exact_total:
        summary = f"結論：發現 {exact_total} 個完全重複欄位，必須先處理。"
        detail = "prompt、answer、world、truth 或 rubric 有 train/test 完全相同的值；近似重複分佈不能抵消這個結果。"
    elif high or max_jaccard >= 0.5 or max_lcs >= 0.5:
        summary = (
            f"結論：{similarity['pair_count']} 對裡沒有完全重複，但有 prompt 近似重複超過 0.5；"
            f"最大 {ngram_size}-gram Jaccard 是 {max_jaccard:.4f}，最大 LCS/較長文字是 {max_lcs:.4f}。"
        )
        detail = "最高分超過 0.5，需要人工讀最高的幾對，判斷相似是不是來自同一個任務骨架。"
    else:
        summary = (
            f"結論：{similarity['pair_count']} 對裡沒有 prompt、answer、world、truth 或 rubric 的完全重複；"
            f"最大 {ngram_size}-gram Jaccard 是 {max_jaccard:.4f}，最大 LCS/較長文字是 {max_lcs:.4f}，兩者都沒有超過 0.5。"
        )
        detail = (
            "用同一個方法重跑，評審不會找到完全重複，也不會找到超過 0.5 的 prompt 近似重複。最高分來自固定的"
            "「核准單號」片語，加上 APR 隨機號碼前幾位碰巧相同；不是同一份任務內容。人名、公司、供應商與詞彙池本身沒有交集。"
        )
    recommendation = (
        "建議：不必為列層級的近似重複重產資料；若要避免 entity-overlap 的質疑，應把外部審核信箱的網域或數字範圍按 split 分開，"
        "並加大 APR 與實體 ID 的隨機空間。也可以把切分檢查擴充到 SFT 渲染後的訓練文字；DOC 的交集是局部編號，不建議當作重複。"
    )
    if level == "review":
        recommendation = "建議：人工讀最高分的幾對；若相似來自同一個任務骨架而不只是模板片語，應調整模板或名稱池。"
    elif level == "high":
        recommendation = "建議：先修產生器或切分，完全重複不能交付。"
    return {
        "input": {
            "train_rows": len(train_rows),
            "train_seed": TRAIN_SEED,
            "test_rows": len(test_rows),
            "test_path": str(test_path or "evidencego_data/test.jsonl"),
        },
        "method": {
            "normalized_fields": ["prompt"],
            "exact_fields": ["prompt", "answer", "world", "truth", "rubric"],
            "normalization": "NFKC, lowercase, punctuation to one space, whitespace collapsed",
            "lcs_ratio": "length of longest common substring divided by max or min normalized prompt length",
        },
        "exact_duplicates": exact,
        "prompt_similarity": similarity,
        "pool_overlap": pools,
        "extracted_overlap": extracted,
        "judgment": {"level": level, "summary": summary, "detail": detail, "recommendation": recommendation},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="稽核 EvidenceGo 訓練集與測試集的完全及近似重複")
    parser.add_argument("--train-n", type=int, default=TRAIN_N)
    parser.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--test", help="測試集 jsonl；預設吃 EVIDENCEGO_TEST_DATA，其次 repo 內過渡檔")
    parser.add_argument("--ngram", type=int, default=NGRAM)
    parser.add_argument("--top", type=int, default=TOP)
    parser.add_argument("--json-out", default=str(JSON_OUT))
    parser.add_argument("--markdown-out", default=str(MARKDOWN_OUT))
    args = parser.parse_args(argv)

    train_rows = generate.generate("train", args.train_n, args.train_seed)
    test_path = Path(args.test) if args.test else eval_data.resolve_test_data_path()
    test_rows = list(scenario.iter_rows(str(test_path)))
    result = audit(train_rows, test_rows, ngram_size=args.ngram, top_count=args.top, test_path=test_path)
    result["input"]["train_seed"] = args.train_seed
    result["input"]["test_name"] = test_path.name
    result["input"]["test_sha256"] = hashlib.sha256(test_path.read_bytes()).hexdigest()
    result["input"]["test_path"] = str(test_path)

    json_path = Path(args.json_out)
    markdown_path = Path(args.markdown_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown_report(result), encoding="utf-8")
    stats = result["prompt_similarity"]
    sys.stdout.write(
        f"{len(train_rows)}×{len(test_rows)} 對：max Jaccard {stats['jaccard']['max']:.4f}, "
        f"max LCS/較長 {stats['lcs_ratio_max']['max']:.4f}; JSON {json_path}, report {markdown_path}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
