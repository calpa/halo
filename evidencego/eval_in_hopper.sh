#!/usr/bin/env bash
# 提交件的 eval_command：評審的映像檔（hopper-1.3.0）裡沒有 vLLM，用 evidencego/serve_transformers.py 起伺服器。
# 協定（miku 2026-12-10 定的）：測試集 300 列、溫度 0（貪心）、base 提示、每一回合上限 2048、一個 seed；
# 牆鐘保護：第一個請求進來以後滿 24 分鐘（EVAL_BUDGET_S）就不再接新的回合；沒跑完的列算 0，總結寫明幾列、為什麼。
#
#   bash evidencego/eval_in_hopper.sh                                  # E0：原始模型
#   EVAL_MODEL=calpaliu/evidencego-e2b-qwen3-4b EVAL_ARM=E2b bash evidencego/eval_in_hopper.sh
#
# stdout 的第一行是給評審看的（幾列沒跑完、原因是什麼），接著是總結的 JSON；評測自己的輸出都在輸出目錄的 run.log。
# 輸出目錄照順序試：EVAL_OUT 指定的、repo 底下的 eval-output、系統暫存目錄；選中的那個會印出來，三個都不能寫才退出 1。
# 沒跑完的列不算失敗：退出碼是 0。評測自己沒跑完（非 0 退出）才退出 1。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENAI_API_KEY=local
MODEL="${EVAL_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
ARM="${EVAL_ARM:-E0}"
BUDGET_S="${EVAL_BUDGET_S:-1440}"
PORT="${EVAL_PORT:-8000}"

choose_out () {   # 印出選中的目錄跟它的來源；三個都不能寫回傳 1
  local candidate
  for candidate in "${EVAL_OUT:-}（EVAL_OUT 指定的）" "$PWD/eval-output（repo 底下）" "${TMPDIR:-/tmp}/evidencego-judge（系統暫存）"; do
    local path="${candidate%（*}"
    local reason="${candidate#*（}"
    reason="${reason%）}"
    [ -n "$path" ] || continue
    if mkdir -p "$path" 2>/dev/null && [ -w "$path" ]; then
      echo "$path|$reason"
      return 0
    fi
  done
  return 1
}

CHOSEN="$(choose_out)" || { echo "[judge] 輸出目錄三個都不能寫（EVAL_OUT、repo 底下、系統暫存）" >&2; exit 1; }
OUT="${CHOSEN%%|*}"
exec 3>&1                                   # 3 是原本的 stdout：最後要給評審看的從這裡出去
exec > "$OUT/run.log" 2>&1                 # 其餘的輸出都進 run.log
echo "[judge] 模型 $MODEL、arm $ARM、輸出目錄 $OUT（${CHOSEN#*|}）、牆鐘 $BUDGET_S 秒"

python -m evidencego.serve_transformers "$MODEL" --name "$MODEL" --port "$PORT" \
  --batch "${EVAL_BATCH:-32}" --slots 2 --wait-ms 1500 --stop-after "$BUDGET_S" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT

ARM_ARGS=()
[ "$ARM" = E0 ] || ARM_ARGS=(--arm "$ARM")
PREFIX=e0
[ "$ARM" = E0 ] || PREFIX="e${ARM:1:1}"
STATUS=0
bash evidencego/eval_e0_e1.sh --model "$MODEL" "${ARM_ARGS[@]+"${ARM_ARGS[@]}"}" --only base --seeds 20261209 \
  --temperature 0 --max-tokens 2048 --max-workers "${EVAL_WORKERS:-64}" --num-examples "${EVAL_ROWS:-300}" \
  --vllm "http://127.0.0.1:$PORT" --out "$OUT" || STATUS=$?

if [ "$STATUS" != 0 ]; then
  echo "[judge] 評測自己沒有跑完（退出碼 $STATUS），run.log 的最後 30 行：" >&3
  tail -n 30 "$OUT/run.log" >&3
  exit 1
fi

STEM="$OUT/$PREFIX-t0-20261209"
python -m evidencego.judge_summary "$STEM.jsonl" --budget-s "$BUDGET_S" > "$OUT/summary.txt"
{ head -n 1 "$OUT/summary.txt"; tail -n +2 "$OUT/summary.txt"; echo "[judge] 評測自己的輸出跟伺服器的 log 在 $OUT（run.log、server.log）"; } >&3
exit 0
