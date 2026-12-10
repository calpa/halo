#!/usr/bin/env bash
# 評審環境的排練：在 hopper-1.3.0 的映像檔裡（沒有 vLLM），三次都用真的 eval_command（evidencego/eval_in_hopper.sh）。
#   1. 牆鐘的短測：150 秒的牆鐘、留出集 150 列（模型載入跟評測啟動占 95 秒上下，實際生 50 秒左右：一部分寫完、一部分被牆鐘
#      停下來）。確認退出碼 0、stdout 第一行寫明幾列沒跑完、原因是牆鐘。
#   2. 留出集最前面的 10 列、溫度 0，跟 vLLM 同一批列的軌跡逐回合比（工具呼叫、內文、回合數，跟整局的結果）。
#      attention 是 flash_attention_2 跟 sdpa 各跑一次（評審的 node 是哪一種不知道，數值會略有不同）；要求 sdpa 那一次
#      沒選到 sdpa 就退出 1。
#   3. 計時：留出集跑兩遍湊 300 列（第二份的 id 加後綴，只為計時），溫度 0、牆鐘 22 分鐘；事先登記的餘量目標是
#      H200 上 8 分鐘以內、rtx-pro-6000 上 16 分鐘以內，超過就退出 1；300 列要都在、都跑完，缺了或沒跑完也退出 1（這個時間不算數）。
#      第一份的 150 列同時拿來跟 vLLM 的參考比：成功與否逐列相同的占幾成、整體成功率差多少。
# 留出集重新產生以後要核 sha256（跟參考軌跡同一批列才算數）。halo 載自哪裡、三個關鍵檔的 sha256 印在每一輪的 run.log。
#
#   hf jobs run --flavor h200 … -v hf://datasets/calpaliu/evidencego-halo-src:/src:ro \
#     -v hf://buckets/calpaliu/halo-runs:/outputs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#   tarball 要用 git archive HEAD 包整個 repo（評審在乾淨的 checkout 上跑的是 checkout 的 halo/ 跟 scripts/，不是映像檔
#   內建的那一份；只換 halo 不換 scripts 會兩邊不合）。解開到 /workspace 蓋過映像檔內建的。
#     bash -c 'tar -xzf /src/halo-private-<sha>.tar.gz -C /workspace && bash /workspace/evidencego/judge_check.sh'
set -uo pipefail
cd /workspace
export PYTHONPATH=/workspace OPENAI_API_KEY=local
# 提交的模型是 E2b（沙盒負責人，bus 1077）：排練從 bucket 載併好的權重，評審那邊是公開的 repo
export EVAL_MODEL="${EVAL_MODEL:-/outputs/itsuki-e3/e2b-qwen3-4b-merged-20261209}" EVAL_ARM="${EVAL_ARM:-E2b}" EVAL_OUT="${EVAL_OUT:-/tmp/judge-runs}"
# vLLM 對同一批留出集列、溫度 0 的軌跡（evidencego/eval_e0_e1.sh 的輸出）：E2b 的 e2-t0，1.994、0.927
REFERENCE="${REFERENCE:-/outputs/itsuki-e3/e3-start-cap2048/e2-t0-20261209.jsonl}"
VAL_SHA="${VAL_SHA:-a5648721fdff0ba2}"

FAILED=0
T0=$(date +%s)
python -m evidencego.generate --families all --n 3000 --seed 20261210 --split train --out evidencego_data/train.jsonl --no-manifest > /dev/null 2>&1
python -m evidencego.make_val_split --train evidencego_data/train.jsonl --out evidencego_data/val.jsonl --check-halo --allow-other-digest > /dev/null 2>&1
ACTUAL="$(python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()[:16])" evidencego_data/val.jsonl)"
if [ "$ACTUAL" != "$VAL_SHA" ]; then
  echo "留出集的 sha256 是 ${ACTUAL}，不是參考軌跡那一批（${VAL_SHA}）：不跑" >&2
  exit 1
fi
echo "留出集 evidencego_data/val.jsonl 的 sha256 ${ACTUAL}，跟參考軌跡同一批；產生資料用了 $(( $(date +%s) - T0 )) 秒"
# 計時用的 300 列：同一批 150 列跑兩遍，第二份的 id 加後綴
python - <<'PY'
import json

rows = [json.loads(line) for line in open("evidencego_data/val.jsonl", encoding="utf-8")]
with open("evidencego_data/val-x2.jsonl", "w", encoding="utf-8") as out:
    for row in rows + [{**row, "id": row["id"] + "-again"} for row in rows]:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"val-x2.jsonl：{len(rows)} 列乘 2")
PY

run_command () {   # run_command <標籤> <eval_in_hopper.sh 的環境…>
  local label="$1"; shift
  local started; started=$(date +%s)
  local status=0
  env "$@" bash evidencego/eval_in_hopper.sh > "/tmp/$label-stdout.txt" 2> "/tmp/$label-stderr.txt" || status=$?
  LAST_SECONDS=$(( $(date +%s) - started ))
  echo "=== ${label}：退出碼 ${status}，用了 $(( $(date +%s) - started )) 秒（含模型載入）==="
  echo "stdout（第一行是給評審看的）："
  cut -c1-420 "/tmp/$label-stdout.txt" | head -n 6
  if [ -s "/tmp/$label-stderr.txt" ]; then
    echo "stderr 的最後 3 行："
    tail -n 3 "/tmp/$label-stderr.txt" | cut -c1-300
  fi
  local log; log="$(ls -td "$EVAL_OUT"/run-* | head -n 1)/run.log"
  grep -E '^\[judge\]|overall:|^ +[a-z_]+: n=|trajectory:|沒有 --seed' "$log" | cut -c1-330 | tail -n 24
  grep '記憶體' "$(dirname "$log")/server.log" 2>/dev/null | tail -n 1
  python3 - "$(dirname "$log")/server.log" <<'PY'
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read()
spans = [float(x) for x in re.findall(r"一批 \d+ 個，這一段 ([0-9.]+) 秒", text)]
sizes = [int(x) for x in re.findall(r"一批 (\d+) 個", text)]
if spans:
    print(f"server：{len(spans)} 段，生共 {sum(spans):.0f} 秒，平均一段 {sum(spans) / len(spans):.2f} 秒；一批平均 {sum(sizes) / len(sizes):.1f} 個")
PY
  return $status
}

echo "##### 1. 牆鐘的短測（150 秒、留出集 150 列）#####"
WALL_RC=0
run_command wall EVAL_BUDGET_S=150 EVAL_ROWS=150 EVAL_DATA="$PWD/evidencego_data/val.jsonl" || WALL_RC=$?
if [ "$WALL_RC" != 0 ]; then
  echo "JUDGE-WALLCLOCK-FAILED（退出碼 ${WALL_RC}）"; FAILED=1
elif ! head -n 1 /tmp/wall-stdout.txt | grep -q '牆鐘'; then
  echo "JUDGE-WALLCLOCK-FAILED（stdout 第一行沒有寫明牆鐘）：$(head -n 1 /tmp/wall-stdout.txt | cut -c1-200)"; FAILED=1
fi

echo "##### 2. 10 列逐回合比（溫度 0）#####"
run_command ten EVAL_BUDGET_S=600 EVAL_ROWS=10 EVAL_DATA="$PWD/evidencego_data/val.jsonl" EVAL_WORKERS=10 || { echo "JUDGE-TEN-FAILED"; FAILED=1; }
RUN10="$(ls -td "$EVAL_OUT"/run-* | head -n 1)"
# 兩個 10 列比都帶 --allow-differences：湊批跟補位本來就會在平手的地方分岔；真正的關卡是 150 列那個事先登記的標準
python -m evidencego.compare_servers "$REFERENCE" "$RUN10/e2-t0-20261209.jsonl" --limit 10 --allow-differences \
  --json /tmp/T10-compare.json --dump-first /tmp/T10-vllm.txt --dump-second /tmp/T10-transformers.txt > /tmp/T10-compare.txt 2>&1
COMPARE_RC=$?
cut -c1-220 /tmp/T10-compare.txt
[ "$COMPARE_RC" = 0 ] || { echo "JUDGE-COMPARE-FAILED（退出碼 ${COMPARE_RC}）"; FAILED=1; }
echo "##### 2b. 同樣的 10 列，attention 用 sdpa 再比一次（評審的 node 是哪一種不知道）#####"
run_command ten-sdpa EVAL_ATTENTION=sdpa EVAL_BUDGET_S=600 EVAL_ROWS=10 EVAL_DATA="$PWD/evidencego_data/val.jsonl" EVAL_WORKERS=10 || { echo "JUDGE-TEN-SDPA-FAILED"; FAILED=1; }
RUN10B="$(ls -td "$EVAL_OUT"/run-* | head -n 1)"
grep -m1 '伺服器的上限' "$RUN10B/run.log" | cut -c1-240
USED_ATTENTION="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('attention'))" "$RUN10B/limits.json" 2>/dev/null)"
[ "$USED_ATTENTION" = sdpa ] || { echo "JUDGE-ATTENTION-FAILED（要求 sdpa，用到的是 ${USED_ATTENTION:-未知}）"; FAILED=1; }
python -m evidencego.compare_servers "$REFERENCE" "$RUN10B/e2-t0-20261209.jsonl" --limit 10 --allow-differences \
  --json /tmp/T10B-compare.json --dump-first /tmp/T10B-vllm.txt --dump-second /tmp/T10B-transformers.txt > /tmp/T10B-compare.txt 2>&1
COMPARE_RC=$?
cut -c1-220 /tmp/T10B-compare.txt
[ "$COMPARE_RC" = 0 ] || { echo "JUDGE-COMPARE-SDPA-FAILED（退出碼 ${COMPARE_RC}）"; FAILED=1; }

echo "##### 3. 計時：300 列（留出集乘 2）、溫度 0 #####"
run_command timed EVAL_ROWS=300 EVAL_DATA="$PWD/evidencego_data/val-x2.jsonl" || { echo "JUDGE-TIMED-FAILED"; FAILED=1; }
RUN300="$(ls -td "$EVAL_OUT"/run-* | head -n 1)"
# 計時那一輪的 300 列（留出集乘 2）要都在、都跑完：少了或沒跑完的，這個時間不算數（下面那個比較只管第一份的 150 列）
TIMED_ROWS="$(python - "$RUN300/e2-t0-20261209.jsonl" evidencego_data/val-x2.jsonl <<'PY'
import json, sys
from pathlib import Path

sys.path.insert(0, "/workspace")
from evidencego import compare_servers

ran = compare_servers.load(Path(sys.argv[1]))
planned = [json.loads(line)["id"] for line in open(sys.argv[2], encoding="utf-8")]
missing = [key for key in planned if key not in ran]
unfinished = sorted(key for key, row in ran.items() if row.get("generation_error"))
print(json.dumps({
    "planned": len(planned),
    "present": len(planned) - len(missing),
    "missing": missing[:5],
    "unfinished": unfinished[:5],
    "ok": not missing and not unfinished and len(ran) == len(planned),
}, ensure_ascii=False))
PY
)"
echo "計時那一輪的列數：$TIMED_ROWS"
echo "$TIMED_ROWS" | grep -q '"ok": true' || { echo "JUDGE-TIMING-ROWS-FAILED（計時那一輪有缺的或沒跑完的列，這個時間不算數）"; FAILED=1; }
# 事先登記的餘量目標：H200 上 8 分鐘以內、rtx-pro-6000 上 16 分鐘以內（牆鐘 22 分鐘）；別的卡只記錄不斷言
GPU300="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('gpu', ''))" "$RUN300/limits.json" 2>/dev/null)"
TARGET=""
case "$GPU300" in *H200*) TARGET=480 ;; *"RTX PRO 6000"*) TARGET=960 ;; esac
if [ -n "$TARGET" ] && [ "$LAST_SECONDS" -gt "$TARGET" ]; then
  echo "JUDGE-TIMING-TARGET-FAILED（${GPU300}：$LAST_SECONDS 秒，目標 $TARGET 秒以內）"; FAILED=1
elif [ -n "$TARGET" ]; then
  echo "計時的目標有過（${GPU300}：$LAST_SECONDS 秒，目標 $TARGET 秒以內）"
else
  echo "計時：$LAST_SECONDS 秒（${GPU300}，這張卡沒有登記目標）"
fi
REHEARSAL="$(python - "$REFERENCE" "$RUN300/e2-t0-20261209.jsonl" <<'PY'
import json, sys
from pathlib import Path

sys.path.insert(0, "/workspace")
from evidencego import compare_servers

first, second = compare_servers.load(Path(sys.argv[1])), compare_servers.load(Path(sys.argv[2]))
ids = compare_servers.ordered_ids(first, 150)
rows = [compare_servers.compare(first[key], second[key]) for key in ids if key in second]
complete = len(rows) == 150 and not any(row["second"]["generation_error"] for row in rows)  # 缺的列、沒跑完的列都算沒過
rate = lambda side: sum(1 for row in rows if row[side]["success"]) / len(rows)
same_success = sum(1 for row in rows if row["first"]["success"] == row["second"]["success"])
print(json.dumps({
    "rows": len(rows),
    "success_same_share": round(same_success / len(rows), 4),
    "success_vllm": round(rate("first"), 4),
    "success_transformers": round(rate("second"), 4),
    "success_diff": round(rate("second") - rate("first"), 4),
    "mean_reward_vllm": round(sum(row["first"]["reward"] for row in rows) / len(rows), 4),
    "mean_reward_transformers": round(sum(row["second"]["reward"] for row in rows) / len(rows), 4),
    "turns_same": sum(1 for row in rows if row["turns_same"]),
    "preregistered": "成功與否逐列相同的占九成以上、整體成功率差在 0.03 以內",
    "rows_complete": complete,
    "passes": complete and same_success / len(rows) >= 0.9 and abs(rate("second") - rate("first")) <= 0.03,
}, ensure_ascii=False))
PY
)"
echo "$REHEARSAL"
echo "$REHEARSAL" | grep -q '"passes": true' || { echo "JUDGE-REHEARSAL-FAILED（事先登記的標準沒過）"; FAILED=1; }
echo "halo 在映像檔裡的位置跟三個檔的 sha256："
grep -E 'halo 載自|^\[judge\] [0-9a-f]{64}' "$RUN300/run.log" | cut -c1-200
echo "--- 10 列逐回合比的 JSON ---"
tr -d '\n' < /tmp/T10-compare.json | cut -c1-12000
echo
echo "--- vLLM 那一邊每一回合的文字（${REFERENCE}）---"
cat /tmp/T10-vllm.txt 2>/dev/null
echo "--- transformers 這一邊每一回合的文字 ---"
cat /tmp/T10-transformers.txt 2>/dev/null
echo "--- sdpa 那一次的 JSON（每列的 same、first_diff_turn、what）---"
python -c "import json; d=json.load(open('/tmp/T10B-compare.json')); print(json.dumps(d['summary'] if 'summary' in d else {k: d[k] for k in ('compared','same','turns_same','outcome_same','different')}, ensure_ascii=False)); print(json.dumps([{k: r.get(k) for k in ('id','same','first_diff_turn','what')} for r in d['rows']], ensure_ascii=False))" 2>/dev/null | cut -c1-3000
if [ "$FAILED" = 0 ]; then
  echo "JUDGE-CHECK-ALL-GREEN"
else
  echo "JUDGE-CHECK-FAILED"
  exit 1
fi
