#!/usr/bin/env python
"""接棒的起訖合約：訓練以前核對起點，訓練以後核對終點。兩個都過，外部評測才有資格跑。

    python -m evidencego.relay_contract --resume-from DIR --expect-step 5 --end-step 10   # 訓練以前
    python -m evidencego.relay_contract --output-dir DIR --end-step 10 --marker final-sync.json   # 訓練以後

起點：DIR 裡的 trainer_state.json 的 global_step 要等於預期、而且小於這一棒的終點，模型權重要在。
終點：checkpoint-<N> 完整（trainer_state.json 的 global_step 是 N、模型權重在），最後一步的權重已經推給 server
（標記檔 pushed 是 true、步數是 N）。任何一件不對就退出 1，並且印出原因。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WEIGHT_GLOBS = ("*.safetensors", "pytorch_model*.bin", "adapter_model.safetensors")


def state_of(directory: Path) -> dict:
    path = directory / "trainer_state.json"
    if not path.is_file():
        raise SystemExit(f"[contract] {path} 不在，這不是一個完整的 checkpoint")
    return json.loads(path.read_text(encoding="utf-8"))


def has_weights(directory: Path) -> bool:
    return any(any(directory.rglob(pattern)) for pattern in WEIGHT_GLOBS)


def check_resume(resume_from: Path, expect_step: int, end_step: int) -> None:
    if not resume_from.is_dir():
        raise SystemExit(f"[contract] --resume-from 的目錄不在：{resume_from}")
    if expect_step >= end_step:
        raise SystemExit(f"[contract] 起點 {expect_step} 要小於這一棒的終點 {end_step}")
    state = state_of(resume_from)
    step = int(state.get("global_step", -1))
    if step != expect_step:
        raise SystemExit(f"[contract] {resume_from} 的 global_step 是 {step}，預期 {expect_step}")
    if not has_weights(resume_from):
        raise SystemExit(f"[contract] {resume_from} 裡沒有模型權重")
    print(f"[contract] 起點 {resume_from}：global_step {step}，上一棒驗過的 checkpoint", flush=True)


def check_finished(output_dir: Path, end_step: int, marker: Path) -> None:
    checkpoint = output_dir / f"checkpoint-{end_step}"
    problems = []
    if not checkpoint.is_dir():
        problems.append(f"{checkpoint} 不在")
    else:
        step = (
            int(state_of(checkpoint).get("global_step", -1)) if (checkpoint / "trainer_state.json").is_file() else -1
        )
        if step != end_step:
            problems.append(f"{checkpoint} 的 global_step 是 {step}")
        if not has_weights(checkpoint):
            problems.append(f"{checkpoint} 裡沒有模型權重")
    if not marker.is_file():
        problems.append(f"{marker} 不在：最後一步的權重沒有推給 server 的紀錄")
    else:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if (
            not payload.get("pushed")
            or not payload.get("finished_normally")
            or int(payload.get("global_step", -1)) != end_step
        ):
            problems.append(f"最後一步的權重沒有推成功：{payload}")
    if problems:
        raise SystemExit("[contract] 這一棒沒有完成，不跑外部評測：" + "；".join(problems))
    print(f"[contract] 終點 {checkpoint}：global_step {end_step}，最後一步的權重已經在 server 上", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--resume-from", type=Path)
    ap.add_argument("--expect-step", type=int)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--end-step", type=int, required=True)
    ap.add_argument("--marker", type=Path)
    args = ap.parse_args()
    if args.resume_from is not None:
        if args.expect_step is None:
            raise SystemExit("[contract] --resume-from 要配 --expect-step")
        check_resume(args.resume_from, args.expect_step, args.end_step)
    if args.output_dir is not None:
        if args.marker is None:
            raise SystemExit("[contract] --output-dir 要配 --marker")
        check_finished(args.output_dir, args.end_step, args.marker)


if __name__ == "__main__":
    sys.exit(main())
