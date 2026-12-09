#!/usr/bin/env bash
# 在 Hugging Face Jobs 的 Halo 映像檔裡跑 EvidenceGo 的環境回饋 GRPO（一棒）。
# 原始碼快照已經解到 /workspace，從 /workspace 執行：
# 檢查訓練集 → 產生留出驗證集 → 讀「真正會生效的設定」→ 等 network group 裡的 vLLM server 就緒（順便對模型名）
# → torchrun 跑我們的 wrapper（它會註冊 evidencego、訓練完把最後一步的權重推給 server）
# → 核對這一棒的起訖合約 → 有給 --run-dir 的時候，對同一台 server 跑留出集的驗證。
#
#   bash evidencego/grpo_hf_job.sh --config <yaml> --end-step 10 --run-dir DIR -- --key=value …   # DIR 不能在 yaml 的 output_dir 裡面
#   bash evidencego/grpo_hf_job.sh --config <yaml> --end-step 20 --run-dir DIR \
#        --resume-from /outputs/…/checkpoint-10 --expect-step 10
#   EVIDENCEGO_TRAIN_SEED=20261210 bash evidencego/grpo_hf_job.sh --config <probe 的 yaml> --end-step 1 --probe --run-dir DIR
#     探針：另一批訓練集、一步、印事先登記的兩個數（有變異的群、有變異的家族），不核對 checkpoint。
#
# 合約：
#   - 起點一律在 yaml 的 model_name_or_path（每一棒都是同一個 E2：KL 的參照從它載，policy 的權重由 checkpoint 載進來）。
#   - 接棒只接受明確的 checkpoint-N（--resume-from），而且要先說上一步是幾（--expect-step）；不用布林的 resume。
#   - 訓練正常結束、checkpoint-N 完整、最後一步的權重推成功，才跑外部評測；不然停在合約那一步。
#   - 資料、切法、模型、輸出目錄、接棒的 checkpoint 不能從 CLI 覆蓋（evidencego/effective_config.py 會擋）。
#   - 留出驗證的上限要明寫（EVAL_MAX_TOKENS），提示是 base（跟 SFT 的訓練資料、GRPO 的訓練同一個版本）。
# server 一律用 evidencego/serve_vllm.sh 啟動（帶釘住的模板）。
set -euo pipefail

CONFIG="evidencego/configs/grpo-hf-jobs-smoke.yaml"
NPROC=1
RUN_DIR=""
END_STEP=""
RESUME_FROM=""
EXPECT_STEP=""
MODEL_ALIAS=""
PROBE=0
TRAIN_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) CONFIG="evidencego/configs/grpo-hf-jobs-smoke.yaml" ;;
    --config) CONFIG="$2"; shift ;;
    --nproc) NPROC="$2"; shift ;;
    --run-dir) RUN_DIR="$2"; shift ;;
    --end-step) END_STEP="$2"; shift ;;
    --resume-from) RESUME_FROM="$2"; shift ;;
    --expect-step) EXPECT_STEP="$2"; shift ;;
    --model-alias) MODEL_ALIAS="$2"; shift ;;
    --probe) PROBE=1 ;;   # 探針：不存檔，所以不核對 checkpoint，只印最後一步的權重有沒有推成功
    --) shift; TRAIN_ARGS=("$@"); break ;;
    *) echo "不認識的參數：$1" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$END_STEP" ] || { echo "要給 --end-step（這一棒結束時的步數）" >&2; exit 2; }
# -- 以後的參數是給 trainer 的額外設定；這幾個由腳本統一給，重複的鍵 Halo 的解析器會拒絕
for arg in ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"}; do
  case "$arg" in
    --max_steps=*|--save_steps=*|--resume_from_checkpoint=*|--dataset=*|--test_size=*|--model_name_or_path=*|--output_dir=*)
      echo "這個鍵由腳本給，不能放在 -- 以後：$arg" >&2; exit 2 ;;
  esac
done
[ -z "$RESUME_FROM" ] || [ -n "$EXPECT_STEP" ] || { echo "--resume-from 要配 --expect-step" >&2; exit 2; }
cd /workspace
# 映像檔本來就有 PYTHONPATH=/workspace；在別的地方跑的時候，也讓 repo 根目錄 import 得到
export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"
# 開跑以前先用 Halo 的載入器把設定載一遍：重複的鍵會讓 trainer 一載入就倒
python -m evidencego.check_configs "$(dirname "$CONFIG")"
# 對真的 Halo：EVIDENCEGO_HALO 不能是 stub
unset EVIDENCEGO_HALO
VLLM="${VLLM_URL:-http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000}"
HOSTPORT="${VLLM//*\//}"

# 訓練集不進 repo，在 job 裡產生（同一個 seed 永遠是同一批）。EVIDENCEGO_TRAIN_SEED 選哪一批（預設 20261207）；
# 不管是不是這一次產生的，都核對 sha256 跟列數
TRAIN_SEED="${EVIDENCEGO_TRAIN_SEED:-20261207}"
case "$TRAIN_SEED" in
  20261207) TRAIN_SHA="6a53be5289784bacb875a5ed1686a4b520df64a451ba8bc92a86029f7d7cf4ab" ;;
  20261210) TRAIN_SHA="99275fb7d9090794fbbfa99010bf5786338e3399e0a25213c97c49221c0864fe" ;;  # miku 指定的第二批（E3 的探針用）
  *) echo "[grpo] 不認識 EVIDENCEGO_TRAIN_SEED=${TRAIN_SEED}（目前釘了 20261207 跟 20261210）" >&2; exit 2 ;;
esac
if [ ! -s evidencego_data/train.jsonl ]; then
  python -m evidencego.generate --families all --n 3000 --seed "$TRAIN_SEED" --split train --out evidencego_data/train.jsonl --no-manifest
fi
TRAIN_SHA="$TRAIN_SHA" python - <<'PY'
import hashlib
import os

path = "evidencego_data/train.jsonl"
data = open(path, "rb").read()
digest = hashlib.sha256(data).hexdigest()
rows = data.count(b"\n")
print(f"[grpo] 訓練集 {path}：{rows} 列，sha256 {digest[:16]}", flush=True)
if digest != os.environ["TRAIN_SHA"] or rows != 3000:
    raise SystemExit(f"[grpo] 訓練集不對：{rows} 列、sha256 {digest}（應該是 3000 列、{os.environ['TRAIN_SHA']}）")
PY
# 留出驗證集：訓練集的 5%（Halo 的 seed 42 切法，釘固定的 sha256），順便跟 Halo 自己的切法對一次
VAL_DIGEST_ARGS=()
[ "$TRAIN_SEED" = 20261207 ] || VAL_DIGEST_ARGS=(--allow-other-digest)   # 換了訓練集，留出集就不是釘住的那一份
python -m evidencego.make_val_split --train evidencego_data/train.jsonl --out evidencego_data/val.jsonl --check-halo "${VAL_DIGEST_ARGS[@]}"

# trainer 真正會吃到的設定：yaml 加 CLI。--max_steps 跟 --save_steps 由這支腳本給（每 5 步存一次），
# 接棒的 checkpoint 用明確的路徑（Halo 的 resume_from_checkpoint 吃目錄，不吃布林）。
EXTRA=(--max_steps="$END_STEP" --save_steps=5)
[ -z "$RESUME_FROM" ] || EXTRA+=(--resume_from_checkpoint="$RESUME_FROM")
EFFECTIVE="$(python -m evidencego.effective_config "$CONFIG" "${EXTRA[@]}" ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"} | tee /dev/stderr | grep '^\[config\] ' | tail -1 | sed 's/^\[config\] //')"
read -r EXPECT_MODEL EFFECTIVE_OUT EFFECTIVE_RESUME EFFECTIVE_STEPS < <(EFFECTIVE="$EFFECTIVE" python - <<'PY'
import json
import os

values = json.loads(os.environ["EFFECTIVE"])
print(
    values.get("model_name") or values.get("model_name_or_path"),
    values.get("output_dir") or "-",
    values.get("resume_from_checkpoint") or "-",
    values.get("max_steps") or "-",
)
PY
)
[ -z "$RESUME_FROM" ] || [ "$EFFECTIVE_RESUME" = "$RESUME_FROM" ] || { echo "[grpo] 生效的接棒路徑是 ${EFFECTIVE_RESUME}，不是 $RESUME_FROM" >&2; exit 1; }
[ "$EFFECTIVE_STEPS" = "$END_STEP" ] || { echo "[grpo] 生效的 max_steps 是 ${EFFECTIVE_STEPS}，不是 $END_STEP" >&2; exit 1; }
# Halo 要求 output_dir 是空的（或帶 resume_from_checkpoint 接棒）：留出驗證的輸出不能放在它裡面
if [ -n "$RUN_DIR" ] && [ "$EFFECTIVE_OUT" != "-" ]; then
  case "$RUN_DIR/" in
    "$EFFECTIVE_OUT"/*) echo "[grpo] --run-dir 不能在 output_dir 裡面：$RUN_DIR 在 $EFFECTIVE_OUT 裡。放到別的目錄，例如 ${EFFECTIVE_OUT}-runs/<棒次>" >&2; exit 2 ;;
  esac
fi
[ -z "$RESUME_FROM" ] || python -m evidencego.relay_contract --resume-from "$RESUME_FROM" --expect-step "$EXPECT_STEP" --end-step "$END_STEP"
echo "[grpo] config=$CONFIG nproc=$NPROC server=$HOSTPORT 起點=yaml 的 model_name_or_path${RESUME_FROM:+（從 $RESUME_FROM 的 checkpoint 載 policy）} 請求的模型名=$EXPECT_MODEL"

# 等 vLLM server 起來（實測 105 到 155 秒）：看時鐘，預設最多等 7 分鐘（SERVER_WAIT_S 可改）。
# server 不認得請求的模型名就停；401、403、404 是不會自己好的錯誤，也立刻停。
VLLM="$VLLM" EXPECT_MODEL="$EXPECT_MODEL" SERVER_WAIT_S="${SERVER_WAIT_S:-420}" python - <<'PY'
import json
import os
import time
import urllib.error
import urllib.request

base = os.environ["VLLM"]
hostport = base.split("//")[-1]  # 失敗訊息只印 host 跟 port，不印整個 URL
expect = os.environ["EXPECT_MODEL"]
started = time.monotonic()
deadline = started + float(os.environ["SERVER_WAIT_S"])
last = None
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            ids = [item["id"] for item in json.loads(response.read().decode("utf-8"))["data"]]
        elapsed = time.monotonic() - started
        if expect not in ids:
            raise SystemExit(f"[grpo] vLLM 就緒了（等了 {elapsed:.0f} 秒）但不認得模型 {expect!r}，它有：{ids}")
        print(f"[grpo] vLLM 就緒，等了 {elapsed:.0f} 秒", flush=True)
        break
    except SystemExit:
        raise
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):
            raise SystemExit(f"[grpo] server 回 {error.code}，不等待：{hostport}")
        last = error
        time.sleep(5)
    except Exception as error:  # 還沒起來：連線被拒或逾時
        last = error
        time.sleep(5)
else:
    raise SystemExit(f"[grpo] vLLM {os.environ['SERVER_WAIT_S']} 秒內沒有就緒：{hostport}（最後的錯誤：{last}）")
PY

if [ -n "$RUN_DIR" ]; then
  mkdir -p "$RUN_DIR"
  export EVIDENCEGO_FINAL_SYNC="$RUN_DIR/final-sync-step$END_STEP.json"
  export EVIDENCEGO_STEP_DIAG="$RUN_DIR/step-diag.json"
else
  export EVIDENCEGO_FINAL_SYNC="/tmp/evidencego-final-sync.json"
fi
rm -f "$EVIDENCEGO_FINAL_SYNC"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# GPU_SAMPLE=1 的時候，訓練期間每 2 秒記一次卡上用了多少記憶體，結束印出峰值跟牆鐘秒數（探針用）
SAMPLER=""
if [ "${GPU_SAMPLE:-0}" = 1 ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > /tmp/gpu-mem.csv 2>/dev/null &
  SAMPLER=$!
fi
start_ts="$(date +%s)"
status=0
torchrun --nproc_per_node "$NPROC" scripts/training/grpo/environmental_evidencego.py "$CONFIG" \
  --rollout_server_url="$VLLM" "${EXTRA[@]}" ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"} 2>&1 | tee /tmp/evidencego-train.log
status=${PIPESTATUS[0]}
if [ -n "$SAMPLER" ]; then
  kill "$SAMPLER" 2>/dev/null || true
  echo "[grpo] 訓練牆鐘 $(( $(date +%s) - start_ts )) 秒；卡上記憶體峰值 $(sort -n /tmp/gpu-mem.csv | tail -1) MiB（每 2 秒取樣）"
fi
[ "$status" = 0 ] || exit "$status"
# 每一步的指標（Halo 印在 log 裡）：token 截斷率跟格式正確率是 E4 那一段事先登記的條件；arm 的名字用 ARM_NAME 帶進來
python -m evidencego.train_stats /tmp/evidencego-train.log || echo "[grpo] train_stats 沒跑成；不擋後面的驗證"
# 探針事先登記的兩個數：有變異的群占幾成、幾個家族有變異（wrapper 在每一步以後記下每一局）
if [ -n "$RUN_DIR" ]; then
  for diag in "$EVIDENCEGO_STEP_DIAG".step*.json; do
    [ -e "$diag" ] || continue
    python -m evidencego.step_diag "$diag"
  done
fi
if [ "$PROBE" = 1 ]; then
  echo "[grpo] 探針：最後一步的權重同步 $EVIDENCEGO_FINAL_SYNC → $(cat "$EVIDENCEGO_FINAL_SYNC" 2>/dev/null || echo 沒有標記檔)"
fi
[ "$EFFECTIVE_OUT" != "-" ] || EFFECTIVE_OUT="/tmp"
[ "$PROBE" = 1 ] || python -m evidencego.relay_contract --output-dir "$EFFECTIVE_OUT" --end-step "$END_STEP" --marker "$EVIDENCEGO_FINAL_SYNC"

# 留出集的驗證：對 group 裡的 vLLM（已經是最後一步的權重）跑 150 列，base 提示、溫度 0、上限明寫。
if [ -n "$RUN_DIR" ]; then
  : "${EVAL_MAX_TOKENS:?留出驗證要明寫每一回合的生成上限，例如 EVAL_MAX_TOKENS=2048}"
  HELP="$(python scripts/environments/inference/eval_evidencego.py --help 2>/dev/null || true)"
  TIMEOUT_ARGS=()
  printf '%s' "$HELP" | grep -q -- '--request_timeout' && TIMEOUT_ARGS=(--request_timeout "${EVAL_REQUEST_TIMEOUT:-600}")
  # 每個溫度各評一次（EVAL_TEMPERATURES，預設只有 0；E4 的停損看 0.7，0 留著當參考）。
  for temperature in ${EVAL_TEMPERATURES:-0}; do
    STEM="$RUN_DIR/val-after-step$END_STEP"
    [ "$temperature" = 0 ] || STEM="$STEM-t$temperature"
    python scripts/environments/inference/eval_evidencego.py \
      --env_type evidencego \
      --dataset evidencego_data/val.jsonl \
      --split test \
      --context_fields family \
      --group_by family \
      --success_threshold 2.0 \
      --base_url "$VLLM/v1" \
      --model "${MODEL_ALIAS:-$EXPECT_MODEL}" \
      --num_examples 150 \
      --max_workers 16 \
      --temperature "$temperature" \
      --max_tokens "$EVAL_MAX_TOKENS" \
      "${TIMEOUT_ARGS[@]}" \
      --env_kwargs '{"prompt_variant": "base"}' \
      --save_trajectories "$STEM.jsonl" \
      --output_path "$STEM.json" 2>&1 | tail -n 30
    python -m evidencego.row_scores "$STEM.jsonl" "$STEM-scores.jsonl"
    python -m evidencego.stamp_eval "$STEM.json" "$STEM.jsonl" --prompt_variant base --arm "${ARM_NAME:-E3-step$END_STEP}"
    python -m evidencego.holdout_stats "$STEM.jsonl"
    echo "[grpo] 驗證輸出在 $STEM.json"
    # 逐列分數跟協定也印進 log：bucket 的同步是盡力而為，job 結束前沒傳完的檔案會不見（2026-12-10 的 E4 那段），
    # log 平台會留著。
    echo "[grpo] ---- $STEM-scores.jsonl ----"
    cat "$STEM-scores.jsonl"
    echo "[grpo] ---- $STEM.protocol.json ----"
    cat "$STEM.protocol.json"
  done
  echo "[grpo] output_dir 裡的 checkpoint："
  ls -d "$EFFECTIVE_OUT"/checkpoint-* 2>/dev/null || echo "（沒有 checkpoint）"
fi

# bucket 的同步在背景跑，job 一結束還沒傳完的就丟了：最後一批（checkpoint、驗證的檔案）寫完以後等它傳完再退。
# 8 GB 大約要 1 到 2 分鐘，預設等 4 分鐘（EVIDENCEGO_SETTLE_S；確定沒有要留的東西時設 0）。
sync
sleep "${EVIDENCEGO_SETTLE_S:-240}"
echo "[grpo] 收尾：等了 ${EVIDENCEGO_SETTLE_S:-240} 秒讓 bucket 同步"
