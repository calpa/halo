#!/usr/bin/env bash
# E0、E1 兩個基線的評測：對同一個 network group 裡的 vLLM server，各跑幾個 seed。
# 在 Hugging Face Jobs 的 Halo 映像檔裡、從 repo 根目錄執行（halo 已經裝在映像檔裡）。
#
#   bash evidencego/eval_e0_e1.sh --smoke                 # 5 列、4 個並行、一個 seed，輸出到 /tmp
#   bash evidencego/eval_e0_e1.sh                         # 300 列、32 個並行、兩種提示，輸出到 /outputs/evidencego-eval
#   bash evidencego/eval_e0_e1.sh --model <E2b 的路徑> --arm E2b --only base --max-tokens 32768 --out <目錄>   # 檔名 e2-<seed>.json
#
# e0 是預設的系統提示（base）；e1 多帶 env_kwargs {"prompt_variant": "verify_first"}。
# 評測別的權重（例如 E2b）的時候一定要給 --arm：檔名會是 e2-<seed>…（--prefix，預設從 --arm 推），arm 的全名放在 protocol 裡。
# server 一律用 evidencego/serve_vllm.sh 啟動（帶釘住的模板）；每一輪的輸出會多一個 protocol（模板的 sha256、上限、溫度、提示）。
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
ARM=""
PREFIX=""
ONLY=both
MAX_TOKENS=""
OVERWRITE=0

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
    --arm) ARM="$2"; shift ;;
    --prefix) PREFIX="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --max-tokens) MAX_TOKENS="$2"; shift ;;
    --overwrite) OVERWRITE=1 ;;
    *) echo "不認識的參數：$1" >&2; exit 2 ;;
  esac
  shift
done
case "$ONLY" in
  base|verify_first|both) ;;
  *) echo "--only 只能是 base、verify_first 或 both，收到：$ONLY" >&2; exit 2 ;;
esac
if [ "$MODEL" != "Qwen/Qwen3-4B-Instruct-2507" ] && [ -z "$ARM" ]; then
  echo "[eval] --model 不是原始模型，一定要給 --arm（檔名才不會被當成 E0、E1）" >&2
  exit 2
fi
[ -z "$TEMPERATURE" ] || TAG="-t$TEMPERATURE"
# 檔名的前綴：summarize_eval.py 只掃 e<數字>-…，所以別的權重的檔名是 e2-<seed>、e2-t0-<seed>（--prefix e2）；
# 沒給 --prefix 的時候從 --arm 推（E2b → e2），arm 的全名只放在 protocol 裡。
if [ -z "$PREFIX" ] && [ -n "$ARM" ]; then
  case "$ARM" in
    [eE][0-9]*) PREFIX="e${ARM:1:1}" ;;
    *) echo "[eval] --arm $ARM 推不出一個數字當檔名的前綴，請給 --prefix（例如 e2）" >&2; exit 2 ;;
  esac
fi
if [ -n "$PREFIX" ] && [ "$ONLY" = both ]; then
  echo "[eval] 給了 --prefix 的時候一次只評一種提示（--only base 或 --only verify_first）" >&2
  exit 2
fi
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

# 等 vLLM server 起來（下載 8 GB 的權重再載入，實測 105 到 155 秒）：看時鐘，預設最多等 7 分鐘（SERVER_WAIT_S 可改）。
# server 不認得請求的模型名就停；401、403、404 是不會自己好的錯誤，也立刻停，不要白等。
VLLM="$VLLM" MODEL="$MODEL" SERVER_WAIT_S="${SERVER_WAIT_S:-420}" python - <<'PY'
import json
import os
import time
import urllib.error
import urllib.request

base = os.environ["VLLM"]
hostport = base.split("//")[-1]  # 失敗訊息只印 host 跟 port，不印整個 URL
expect = os.environ["MODEL"]
started = time.monotonic()
deadline = started + float(os.environ["SERVER_WAIT_S"])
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
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):
            raise SystemExit(f"[eval] server 回 {error.code}，不等待：{hostport}")
        last = error
        time.sleep(5)
    except Exception as error:  # 還沒起來：連線被拒、逾時，或還沒在講 JSON
        last = error
        time.sleep(5)
else:
    raise SystemExit(f"[eval] vLLM {os.environ['SERVER_WAIT_S']} 秒內沒有就緒：{hostport}（最後的錯誤：{last}）")
PY

# 映像檔本來就有 PYTHONPATH=/workspace；在別的地方跑的時候，也讓 repo 根目錄 import 得到（wrapper 會 import evidencego）
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# 先把 help 整個收下再查：pipefail 底下，grep -q 提早離開會讓前面那個指令吃到 SIGPIPE、被當成失敗。
HELP="$(python scripts/environments/inference/eval_evidencego.py --help 2>/dev/null || true)"
SEED_FLAG=0
if printf '%s' "$HELP" | grep -q -- '--seed'; then
  SEED_FLAG=1
else
  echo "[eval] 這個 Halo 的 eval_env.py 沒有 --seed：每個 seed 名稱只是一次重複執行，取樣不可重現" >&2
fi
MAX_TOKENS_FLAG=0
if [ -n "$MAX_TOKENS" ]; then
  if printf '%s' "$HELP" | grep -q -- '--max_tokens'; then
    MAX_TOKENS_FLAG=1
  else
    echo "[eval] 這個 eval 指令沒有 --max_tokens，不能明寫上限" >&2
    exit 2
  fi
fi

run() {
  # run <名稱> <seed> <提示版本> [env_kwargs]
  local name="$1" seed="$2" variant="$3" kwargs="${4:-}"
  local stem="$OUT/$name$TAG-$seed"
  [ -z "$PREFIX" ] || stem="$OUT/$PREFIX$TAG-$seed"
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
    --save_trajectories "$stem.jsonl"
    --output_path "$stem.json"
  )
  [ "$SEED_FLAG" = 1 ] && args+=(--seed "$seed")
  [ "$MAX_TOKENS_FLAG" = 1 ] && args+=(--max_tokens "$MAX_TOKENS")
  [ -z "$kwargs" ] || args+=(--env_kwargs "$kwargs")
  [ -z "$TEMPERATURE" ] || args+=(--temperature "$TEMPERATURE")
  # 同名的輸出已經在的時候不覆蓋：2026-12-09 壞掉的 E2 的留出集就是這樣把 E0、E1 的起點蓋掉的
  if [ "$OVERWRITE" != 1 ] && [ -e "$stem.jsonl" ]; then
    echo "[eval] $stem.jsonl 已經在，不覆蓋（確定要換掉才加 --overwrite）" >&2
    exit 1
  fi
  echo "[eval] ===== $(basename "$stem") ====="
  python scripts/environments/inference/eval_evidencego.py "${args[@]}"
  python -m evidencego.row_scores "$stem.jsonl" "$stem-scores.jsonl"
  STAMP_ARGS=()
  [ -z "${EVAL_LIMITS_JSON:-}" ] || [ ! -f "$EVAL_LIMITS_JSON" ] || STAMP_ARGS=(--limits "$EVAL_LIMITS_JSON")
  python -m evidencego.stamp_eval "$stem.json" "$stem.jsonl" --prompt_variant "$variant" --arm "$ARM" "${STAMP_ARGS[@]+"${STAMP_ARGS[@]}"}"
}

if [ "$ONLY" = base ] || [ "$ONLY" = both ]; then
  for seed in ${SEEDS//,/ }; do run e0 "$seed" base; done
fi
if [ "$ONLY" = verify_first ] || [ "$ONLY" = both ]; then
  for seed in ${SEEDS//,/ }; do run e1 "$seed" verify_first '{"prompt_variant": "verify_first"}'; done
fi
echo "[eval] 全部跑完，輸出在 $OUT"
ls -la "$OUT"
