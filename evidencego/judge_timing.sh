#!/usr/bin/env bash
# 只計時的排練，給 80 GB 上下的卡用（rtx-pro-6000 96 GB 在規則列的評審硬體裡；a100-large 80 GB 是備援）。
# E0、溫度 0、留出集乘 2 的 300 列，用真的 eval_command（evidencego/eval_in_hopper.sh），牆鐘用提交的預設（22 分鐘）、不覆寫。
# 印出：照顯示記憶體定出來的同時列數、用哪一種 attention、KV 跟 torch 記憶體的尖峰、整支的秒數。
#
#   hf jobs run --flavor rtx-pro-6000 … -v hf://datasets/calpaliu/evidencego-halo-src:/src:ro \
#     -v hf://buckets/calpaliu/halo-runs:/outputs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#   tarball 要用 git archive HEAD 包整個 repo（評審在乾淨的 checkout 上跑的是 checkout 的 halo/ 跟 scripts/，不是映像檔
#   內建的那一份；只換 halo 不換 scripts 會兩邊不合）。解開到 /workspace 蓋過映像檔內建的。
#     bash -c 'tar -xzf /src/halo-private-<sha>.tar.gz -C /workspace && bash /workspace/evidencego/judge_timing.sh'
set -uo pipefail
cd /workspace
export PYTHONPATH=/workspace OPENAI_API_KEY=local
T0=$(date +%s)
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || echo "（這個映像檔沒有 nvidia-smi）"

python -m evidencego.generate --families all --n 3000 --seed 20261210 --split train --out evidencego_data/train.jsonl --no-manifest > /dev/null 2>&1
python -m evidencego.make_val_split --train evidencego_data/train.jsonl --out evidencego_data/val.jsonl --check-halo --allow-other-digest > /dev/null 2>&1
ACTUAL="$(python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()[:16])" evidencego_data/val.jsonl)"
echo "留出集 evidencego_data/val.jsonl 的 sha256 ${ACTUAL}（參考軌跡那一批是 a5648721fdff0ba2）；產生資料用了 $(( $(date +%s) - T0 )) 秒"
python - <<'PY'
import json

rows = [json.loads(line) for line in open("evidencego_data/val.jsonl", encoding="utf-8")]
with open("evidencego_data/val-x2.jsonl", "w", encoding="utf-8") as out:
    for row in rows + [{**row, "id": row["id"] + "-again"} for row in rows]:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"val-x2.jsonl：{len(rows)} 列乘 2")
PY

START=$(date +%s)
EVAL_ROWS=300 EVAL_DATA="$PWD/evidencego_data/val-x2.jsonl" EVAL_OUT="${EVAL_OUT:-/tmp/judge-timing}" \
  bash evidencego/eval_in_hopper.sh > /tmp/timing-stdout.txt 2> /tmp/timing-stderr.txt
RC=$?
echo "=== eval_command：退出碼 ${RC}，用了 $(( $(date +%s) - START )) 秒（含模型下載跟載入）==="
echo "stdout："
cut -c1-700 /tmp/timing-stdout.txt | head -n 8
[ -s /tmp/timing-stderr.txt ] && { echo "stderr 的最後 3 行："; tail -n 3 /tmp/timing-stderr.txt | cut -c1-300; }
RUN="$(ls -td "${EVAL_OUT:-/tmp/judge-timing}"/run-* 2>/dev/null | head -n 1)"
echo "=== run.log 裡的時間跟結果 ==="
grep -E '^\[judge\]|overall:|^ +[a-z_]+: n=|trajectory:' "$RUN/run.log" | cut -c1-360
echo "=== 伺服器：attention、記憶體的尖峰 ==="
grep -E 'attention' "$RUN/server.log" | cut -c1-200
grep '記憶體' "$RUN/server.log" | tail -n 2
echo "JUDGE-TIMING-DONE"
