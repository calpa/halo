"""產生 GRPO 訓練時留出來的 5%，給訓練中途的驗證用；測試集留到最後的正式評測。

切法跟 Halo 一樣：``halo.data.sources.loading.split_train_test`` 對訓練集做
``train_test_split(test_size=0.05)``，seed 固定是 42。這裡只依賴 ``datasets`` 套件，沒有 torch 的機器也跑得動；
``--check-halo`` 會在載得動 Halo 的地方（映像檔裡）跟 Halo 自己的切法對一次，不一致就退出碼 1。

    python -m evidencego.make_val_split --train evidencego_data/train.jsonl --out evidencego_data/val.jsonl [--check-halo]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter

TEST_SIZE = 0.05
SEED = 42
# 2026-12-09 的訓練集（seed 20261207、3000 列）切出來的 150 列。固定這一份：E1 的起點跟每一棒結束的驗證都用它，
# 數字才比得了。同一份也放在 bucket 的 itsuki-e3/val-5pct-seed42-a454bd11.jsonl。
EXPECTED_SHA256 = "a454bd11924f15b664c3e242ccddabc01014511db0cff6665804cb8be6948530"


def make_val_split(train: str) -> list[dict]:
    from datasets import load_dataset  # noqa: PLC0415  # 用到才載入，沒有 torch 的機器也跑得動

    dataset = load_dataset("json", data_files=train, split="train")
    return list(dataset.train_test_split(test_size=TEST_SIZE, seed=SEED)["test"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", default="evidencego_data/train.jsonl")
    parser.add_argument("--out", default="evidencego_data/val.jsonl")
    parser.add_argument("--check-halo", action="store_true", help="跟 Halo 自己的切法對一次")
    parser.add_argument("--allow-other-digest", action="store_true", help="訓練集換了的時候用：不核對固定的 sha256")
    args = parser.parse_args()

    rows = make_val_split(args.train)
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    with open(args.out, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    families = dict(Counter(row["family"] for row in rows))
    sys.stdout.write(f"[val] {len(rows)} 列寫到 {args.out}，sha256 {digest[:16]}，各家族 {families}\n")

    if digest != EXPECTED_SHA256 and not args.allow_other_digest:
        sys.stderr.write(f"[val] sha256 {digest} 不是固定的那一份（{EXPECTED_SHA256}），換了訓練集嗎？\n")
        return 1
    if args.check_halo:
        from halo.data.sources.loading import (  # noqa: PLC0415  # Halo 要 torch，只在映像檔裡載得動
            load_dataset_split,
            split_train_test,
        )

        # jsonl 載進來是只有 train 的 DatasetDict，跟 Halo 的 GRPO 腳本一樣先取 train 再切
        halo_dataset = load_dataset_split(args.train, split="train")
        halo_rows = split_train_test(halo_dataset, TEST_SIZE)["test"]
        same = [row["id"] for row in halo_rows] == [row["id"] for row in rows]
        sys.stdout.write(f"[val] 跟 Halo 的切法一致：{same}\n")
        if not same:
            sys.stderr.write("[val] 留出集跟 Halo 的切法不一致，不要用它來驗證\n")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
