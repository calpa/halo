"""把評測存的軌跡檔（eval_env.py 的 --save_trajectories）壓成逐列的分數：id、家族、獎勵、成功、有沒有截斷。

驗證跟正式評測比的是同一批列，逐列的配對差比兩個平均相減靈敏，所以每次評測都留一份這個。

    python -m evidencego.row_scores <trajectories.jsonl> <scores.jsonl>
"""

from __future__ import annotations

import json
import sys

FIELDS = ("id", "group", "reward", "success", "truncated", "generation_error")


def write_scores(source: str, destination: str) -> int:
    count = 0
    with open(source, encoding="utf-8") as handle, open(destination, "w", encoding="utf-8") as out:
        for line in handle:
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            row = {key: record.get(key) for key in FIELDS}
            row["family"] = row.pop("group")
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write(__doc__.strip().splitlines()[-1].strip() + "\n")
        return 2
    count = write_scores(sys.argv[1], sys.argv[2])
    sys.stdout.write(f"[scores] {count} 列寫到 {sys.argv[2]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
