#!/usr/bin/env bash
# 提交件的 eval_command：評審的映像檔（hopper-1.3.0）裡沒有 vLLM，用 evidencego/serve_transformers.py 起伺服器。
# 協定（miku 2026-12-10 00:40 定的）：測試集 300 列、溫度 0（貪心）、base 提示、每一回合上限 2048、一個 seed；
# 牆鐘保護：第一個請求進來以後滿 24 分鐘（EVAL_BUDGET_S）就不再接新的回合，只算跑完的列，輸出寫明幾列沒跑完。
#
#   bash evidencego/eval_in_hopper.sh                                  # E0：原始模型
#   EVAL_MODEL=calpaliu/evidencego-e2b-qwen3-4b EVAL_ARM=E2b bash evidencego/eval_in_hopper.sh
#
# 輸出在 EVAL_OUT（預設 /outputs/evidencego-judge）：e0-t0-20261209.json、.jsonl、-scores.jsonl、.protocol.json、
# .summary.json，跟伺服器的 log。從 repo 根目錄執行；halo 已經裝在映像檔裡。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENAI_API_KEY=local
MODEL="${EVAL_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
ARM="${EVAL_ARM:-E0}"
OUT="${EVAL_OUT:-/outputs/evidencego-judge}"
BUDGET_S="${EVAL_BUDGET_S:-1440}"
PORT="${EVAL_PORT:-8000}"
mkdir -p "$OUT"

python -m evidencego.serve_transformers "$MODEL" --name "$MODEL" --port "$PORT" \
  --batch "${EVAL_BATCH:-32}" --slots 2 --wait-ms 1500 --stop-after "$BUDGET_S" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT

ARM_ARGS=()
[ "$ARM" = E0 ] || ARM_ARGS=(--arm "$ARM")
PREFIX=e0
[ "$ARM" = E0 ] || PREFIX="e${ARM:1:1}"
bash evidencego/eval_e0_e1.sh --model "$MODEL" "${ARM_ARGS[@]+"${ARM_ARGS[@]}"}" --only base --seeds 20261209 \
  --temperature 0 --max-tokens 2048 --max-workers "${EVAL_WORKERS:-64}" --num-examples 300 \
  --vllm "http://127.0.0.1:$PORT" --out "$OUT"

STEM="$OUT/$PREFIX-t0-20261209"
python -m evidencego.judge_summary "$STEM.jsonl" --budget-s "$BUDGET_S"
echo "[judge] 伺服器記憶體的最後兩行："
grep '記憶體' "$OUT/server.log" | tail -n 2 || true
echo "[judge] 評審這一輪的輸出：$STEM.summary.json"
