#!/usr/bin/env bash
# E0、E1 兩個基線的評測：對同一個 network group 裡的 vLLM server，各跑幾個 seed。
# 在 Hugging Face Jobs 的 Halo 映像檔裡、從 repo 根目錄執行（halo 已經裝在映像檔裡）。
#
#   bash evidencego/eval_e0_e1.sh --smoke                 # 5 列、4 個並行、一個 seed，輸出到 /tmp
#   bash evidencego/eval_e0_e1.sh                         # 300 列、32 個並行、三個 seed，輸出到 /outputs/evidencego-eval
#
# E0 是預設的系統提示；E1 多帶 env_kwargs {"prompt_variant": "verify_first"}。
# vLLM server 的網址吃 VLLM_URL，沒設就是 network group 裡別名 vllm 的 8000 埠。
set -euo pipefail

NUM_EXAMPLES=300
MAX_WORKERS=32
OUT=/outputs/evidencego-eval
SEEDS="20261209,20261210,20261211"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
VLLM="${VLLM_URL:-http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000}"

# --temperature T 覆蓋 eval_env.py 的取樣溫度（預設 0.7）。輸出檔名會加上 -tT，例如 e0-t0-20261209.json
TEMPERATURE=""
TAG=""
DATASET=""

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) NUM_EXAMPLES=5; MAX_WORKERS=4; OUT=/tmp/evidencego-eval-smoke; SEEDS="20261209" ;;
    --num-examples) NUM_EXAMPLES="$2"; shift ;;
    --max-workers) MAX_WORKERS="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    --seeds) SEEDS="$2"; shift ;;
    --model) MODEL="$2"; shift ;;
    --vllm) VLLM="$2"; shift ;;
    --temperature) TEMPERATURE="$2"; shift ;;
    --dataset) DATASET="$2"; shift ;;
    *) echo "不認識的參數：$1" >&2; exit 2 ;;
  esac
  shift
done
[ -z "$TEMPERATURE" ] || TAG="-t$TEMPERATURE"
mkdir -p "$OUT"

# 評測用的資料：--dataset 指定的檔案就信它（例如從訓練集切出來的 5% 留出集）。
# 沒指定的時候是測試集：吃 EVIDENCEGO_TEST_DATA，沒設就用 repo 裡的 evidencego_data/test.jsonl。
# 測試集已經不進 git（比賽規則）：檔案不在的時候用產生器重建（同一個 seed 永遠是同一批），再核對 sha256。
if [ -n "$DATASET" ]; then
  TEST_DATA="$DATASET"
  if [ ! -s "$TEST_DATA" ]; then
    echo "[eval] --dataset 指的檔案不存在：$TEST_DATA" >&2
    exit 1
  fi
  echo "[eval] 評測資料 ${TEST_DATA}（--dataset 指定，不核對 sha256）"
else
  TEST_DATA="${EVIDENCEGO_TEST_DATA:-evidencego_data/test.jsonl}"
  if [ ! -s "$TEST_DATA" ]; then
    if [ -n "${EVIDENCEGO_TEST_DATA:-}" ]; then
      echo "[eval] EVIDENCEGO_TEST_DATA 指的檔案不存在：$TEST_DATA" >&2
      exit 1
    fi
    python -m evidencego.generate --families all --n 300 --seed 20261208 --split test --out "$TEST_DATA" --no-manifest
  fi
  TEST_DATA="$TEST_DATA" python - <<'PY'
import hashlib
import os

path = os.environ["TEST_DATA"]
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
expected = "817896827b083fd8329f6d3db1a8734e076deca0559d6b0ce67a1e237f105c89"
if digest != expected:
    raise SystemExit(f"[eval] 測試集的 sha256 不對：{digest}（應該是 {expected}）")
print(f"[eval] 測試集 {path}，sha256 {digest[:16]}")
PY
fi

# 等 vLLM server 起來（下載 8 GB 的權重再載入要幾分鐘）：看時鐘，最多等 15 分鐘。
# server 不認得請求的模型名就停，不要等到評測的時候每一局都回 404
VLLM="$VLLM" MODEL="$MODEL" python - <<'PY'
import json
import os
import time
import urllib.request

base = os.environ["VLLM"]
hostport = base.split("//")[-1]  # 失敗訊息只印 host 跟 port，不印整個 URL
expect = os.environ["MODEL"]
started = time.monotonic()
deadline = started + 15 * 60
last = None
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            ids = [item["id"] for item in json.loads(response.read().decode("utf-8"))["data"]]
        elapsed = time.monotonic() - started
        if expect not in ids:
            raise SystemExit(f"[eval] vLLM 就緒了（等了 {elapsed:.0f} 秒）但不認得模型 {expect!r}，它有：{ids}")
        print(f"[eval] vLLM 就緒，等了 {elapsed:.0f} 秒，模型 {ids}", flush=True)
        break
    except SystemExit:
        raise
    except Exception as error:  # 還沒起來：連線被拒、逾時，或還沒在講 JSON
        last = error
        time.sleep(5)
else:
    raise SystemExit(f"[eval] vLLM 15 分鐘內沒有就緒：{hostport}（最後的錯誤：{last}）")
PY

# 映像檔本來就有 PYTHONPATH=/workspace；在別的地方跑的時候，也讓 repo 根目錄 import 得到（wrapper 會 import evidencego）
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Halo 1.3.0 映像檔裡的 eval_env.py 還沒有 --seed（repo 的文件比映像檔新）：有才帶，沒有就用伺服器端的亂數
SEED_FLAG=0
if python scripts/environments/inference/eval_evidencego.py --help 2>/dev/null | grep -q -- '--seed'; then
  SEED_FLAG=1
else
  echo "[eval] 這個 Halo 的 eval_env.py 沒有 --seed：每個 seed 名稱只是一次重複執行，取樣不可重現" >&2
fi

run() {
  # run <名稱> <seed> [env_kwargs]
  local name="$1" seed="$2" kwargs="${3:-}"
  local args=(
    --env_type evidencego
    --dataset "$TEST_DATA"
    --split test
    --context_fields family
    --group_by family
    --success_threshold 2.0
    --base_url "$VLLM/v1"
    --model "$MODEL"
    --num_examples "$NUM_EXAMPLES"
    --max_workers "$MAX_WORKERS"
    --save_trajectories "$OUT/$name$TAG-$seed.jsonl"
    --output_path "$OUT/$name$TAG-$seed.json"
  )
  [ "$SEED_FLAG" = 1 ] && args+=(--seed "$seed")
  [ -z "$kwargs" ] || args+=(--env_kwargs "$kwargs")
  [ -z "$TEMPERATURE" ] || args+=(--temperature "$TEMPERATURE")
  echo "[eval] ===== $name$TAG seed=$seed ====="
  python scripts/environments/inference/eval_evidencego.py "${args[@]}"
  python -m evidencego.row_scores "$OUT/$name$TAG-$seed.jsonl" "$OUT/$name$TAG-$seed-scores.jsonl"
}

for seed in ${SEEDS//,/ }; do run e0 "$seed"; done
for seed in ${SEEDS//,/ }; do run e1 "$seed" '{"prompt_variant": "verify_first"}'; done
echo "[eval] 全部跑完，輸出在 $OUT"
ls -la "$OUT"
