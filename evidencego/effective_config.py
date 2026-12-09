#!/usr/bin/env python
"""trainer 真正會吃到的設定：yaml 加上 CLI 的覆蓋，用 Halo 的解析器載入以後印成 JSON。

    python -m evidencego.effective_config evidencego/configs/grpo-hf-jobs-e3.yaml --max_steps=10 … --print key …

在 job 裡跑（Halo 的套件只在映像檔裡裝得起來）。grpo_hf_job.sh 在等 server 以前先跑它：腳本核模型名、列 checkpoint
用的都是這一份，不是只有 yaml。會讓這支 wrapper 的檢查失準的覆蓋直接拒絕：
dataset、test_size（這支 wrapper 只支援固定的資料跟切法）、model_name_or_path（KL 的參照，每一棒都要是同一個 E2）、
output_dir。步數、存檔間隔、接棒的 checkpoint 由腳本給（--end-step、--resume-from），也不能從 `--` 以後的參數覆蓋。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import json
import sys

PROTECTED = ("dataset", "test_size", "model_name_or_path", "output_dir")
SHOW = (
    "model_name_or_path",
    "model_name",
    "dataset",
    "test_size",
    "output_dir",
    "max_steps",
    "save_steps",
    "save_total_limit",
    "save_only_model",
    "resume_from_checkpoint",
    "rollout_max_tokens",
    "rollout_temperature",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "learning_rate",
    "beta",
    "entropy_coef",
    "max_grad_norm",
    "use_chunked_grpo_logprobs",
    "packed_microbatch_tokens",
    "environment_type",
    "environment_kwargs",
    "chat_template",
    "rollout_chat_template_kwargs",
)


def main() -> None:
    # 不用 argparse：位置參數裡會有 --key=value 的覆蓋，argparse 會把它們當成自己的選項。
    argv = sys.argv[1:]
    only: list[str] = []
    rest: list[str] = []
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--print" and index + 1 < len(argv):
            only.append(argv[index + 1])
            index += 2
        elif item.startswith("--print="):
            only.append(item.split("=", 1)[1])
            index += 1
        else:
            rest.append(item)
            index += 1
    if not rest:
        raise SystemExit("用法：python -m evidencego.effective_config <yaml> [--key=value …] [--print key …]")
    # 跟 scripts/training/grpo/environmental.py 的 import 一模一樣
    from trl import GRPOConfig  # noqa: PLC0415

    from halo.configs.grpo_environmental import (  # noqa: PLC0415
        AsyncRolloutConfig,
        EnvironmentalGRPOScriptArguments,
        EnvironmentConfig,
    )
    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415

    # 這個映像檔的 HfArgumentParser 只吃一個參數：一整組 dataclass（halo/entrypoints/script.py 也這樣呼叫）
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            GRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    overrides = [item for item in rest[1:] if item.startswith("--")]
    bad = sorted({item[2:].split("=", 1)[0] for item in overrides} & set(PROTECTED))
    if bad:
        raise SystemExit(
            f"[config] 這些鍵不能從 CLI 覆蓋：{bad}（資料、模型、輸出目錄、接棒的 checkpoint 都由腳本統一給）"
        )
    values = parser.load_values(rest)
    keys = only or SHOW
    print(
        "[config] " + json.dumps({key: values.get(key) for key in keys}, ensure_ascii=False, default=str), flush=True
    )


if __name__ == "__main__":
    sys.exit(main())
