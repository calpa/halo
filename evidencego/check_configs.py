"""用 Halo 的載入器把設定檔載一遍：ruamel.yaml 的 YAML(typ="safe")，跟 halo/configs/parser.py 同一套。

Halo 遇到重複的鍵會直接丟 DuplicateKeyError；一般的 yaml 載入器會默默取後面那個值。2026-12-09 E3 的第一棒
就是這樣倒在載入設定的那一步。送出 job 以前在本機跑一次，job 裡也會在開跑以前跑一次。

    python -m evidencego.check_configs evidencego/configs
"""

from __future__ import annotations

import sys
from pathlib import Path

from ruamel.yaml import YAML


def check(directory: Path) -> list[str]:
    problems = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            YAML(typ="safe").load(path.read_text(encoding="utf-8"))
        except Exception as error:  # 載不過就列出來，不一個一個猜例外類型
            problems.append(f"{path}: {type(error).__name__}: {error}")
    return problems


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write(__doc__.strip().splitlines()[-1].strip() + "\n")
        return 2
    directory = Path(sys.argv[1])
    files = sorted(directory.glob("*.yaml"))
    if not files:
        sys.stderr.write(f"[configs] {directory} 裡沒有 yaml\n")
        return 1
    problems = check(directory)
    if problems:
        for problem in problems:
            sys.stderr.write(f"[configs] 載不過：{problem}\n")
        return 1
    sys.stdout.write(f"[configs] {len(files)} 份 yaml 都載得過：{', '.join(p.name for p in files)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
