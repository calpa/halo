#!/usr/bin/env bash
# 在 Hugging Face Jobs 的 Halo 映像檔裡跑 EvidenceGo 的環境回饋 GRPO。
# 工作流程：原始碼快照已經解到 /workspace（命令列先做 tar）、在 /workspace 執行本腳本：
# 檢查訓練集 → 產生留出驗證集 → 等 network group 裡的 vLLM server 就緒（順便對模型名）
# → 用 torchrun 跑我們的 wrapper（它會註冊 evidencego）→ 有給 --run-dir 的時候，訓練完對同一台 server
# （已經是最新的權重）跑一次留出集的驗證，並多存一份逐列的分數。
#
#   bash evidencego/grpo_hf_job.sh --smoke                       # 3 步、不存檔，只求載得起來、跑得完
#   bash evidencego/grpo_hf_job.sh --config <yaml>               # 正式跑
#     [--run-dir DIR] [--end-step N] [--resume] [--model-path PATH] [--model-alias 別名] -- --key=value …
#
# 正式跑的接棒：每一棒 --end-step 是這一棒結束時的步數，--max_steps 用 CLI 覆蓋成它；--save_steps 固定 5，
# 每 5 步存一次（job 超時也只損失不到 5 步；save_total_limit: 1 只留最新的一個）。
# 第二棒起帶 --resume（resume_from_checkpoint: true，Halo 自己找 output_dir 裡最新的 checkpoint-N）。
# 起點一律寫在 yaml 的 model_name_or_path；要換起點用 --model-path 覆蓋，不要手改 yaml，實際載入的路徑會印進 log。
# 不能用映像檔內建的 halo launch grpo/environmental：它不會註冊 evidencego。
set -euo pipefail

CONFIG="evidencego/configs/grpo-hf-jobs-smoke.yaml"
NPROC=1
RUN_DIR=""
END_STEP=""
RESUME=0
MODEL_PATH=""
MODEL_ALIAS=""
TRAIN_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) CONFIG="evidencego/configs/grpo-hf-jobs-smoke.yaml" ;;
    --config) CONFIG="$2"; shift ;;
    --nproc) NPROC="$2"; shift ;;
    --run-dir) RUN_DIR="$2"; shift ;;
    --end-step) END_STEP="$2"; shift ;;
    --resume) RESUME=1 ;;
    --model-path) MODEL_PATH="$2"; shift ;;
    --model-alias) MODEL_ALIAS="$2"; shift ;;
    --) shift; TRAIN_ARGS=("$@"); break ;;
    *) echo "不認識的參數：$1" >&2; exit 2 ;;
  esac
  shift
done
cd /workspace
# 映像檔本來就有 PYTHONPATH=/workspace；在別的地方跑的時候，也讓 repo 根目錄 import 得到
export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"
# 開跑以前先用 Halo 的載入器把設定載一遍：重複的鍵會讓 trainer 一載入就倒
python -m evidencego.check_configs "$(dirname "$CONFIG")"
# 對真的 Halo：EVIDENCEGO_HALO 不能是 stub
unset EVIDENCEGO_HALO
VLLM="${VLLM_URL:-http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000}"

# 訓練集不進 repo，在 job 裡產生（同一個 seed 永遠是同一批）。不管是不是這一次產生的，都核對 sha256 跟列數
TRAIN_SHA="6a53be5289784bacb875a5ed1686a4b520df64a451ba8bc92a86029f7d7cf4ab"
if [ ! -s evidencego_data/train.jsonl ]; then
  python -m evidencego.generate --families all --n 3000 --seed 20261207 --split train --out evidencego_data/train.jsonl --no-manifest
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
python -m evidencego.make_val_split --train evidencego_data/train.jsonl --out evidencego_data/val.jsonl --check-halo

# yaml 裡請求 vLLM 用的模型名（model_name；沒寫就是 model_name_or_path）。server 不認得這個名字就停，不要等到 404
EXPECT_MODEL="$(MODEL_PATH="$MODEL_PATH" CONFIG="$CONFIG" python - <<'PY'
import os

from ruamel.yaml import YAML

config = YAML(typ="safe").load(open(os.environ["CONFIG"], encoding="utf-8"))
model_path = os.environ.get("MODEL_PATH") or config.get("model_name_or_path")
print(config.get("model_name") or model_path)
PY
)"
export EXPECT_MODEL

# 等 vLLM server 起來：看時鐘，最多等 20 分鐘
VLLM="$VLLM" python - <<'PY'
import json
import os
import time
import urllib.request

base = os.environ["VLLM"]
hostport = base.split("//")[-1]  # 失敗訊息只印 host 跟 port，不印整個 URL
expect = os.environ["EXPECT_MODEL"]
started = time.monotonic()
deadline = started + 20 * 60
last = None
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            ids = [item["id"] for item in json.loads(response.read().decode("utf-8"))["data"]]
        elapsed = time.monotonic() - started
        if expect not in ids:
            raise SystemExit(f"[grpo] vLLM 就緒了（等了 {elapsed:.0f} 秒）但不認得模型 {expect!r}，它有：{ids}")
        print(f"[grpo] vLLM 就緒，等了 {elapsed:.0f} 秒，模型 {ids}", flush=True)
        break
    except SystemExit:
        raise
    except Exception as error:  # 還沒起來：連線被拒或逾時
        last = error
        time.sleep(5)
else:
    raise SystemExit(f"[grpo] vLLM 20 分鐘內沒有就緒：{hostport}（最後的錯誤：{last}）")
PY

EXTRA=()
if [ -n "$END_STEP" ]; then
  EXTRA+=(--max_steps="$END_STEP" --save_steps=5)
fi
if [ "$RESUME" = 1 ]; then
  EXTRA+=(--resume_from_checkpoint=true)
fi
if [ -n "$MODEL_PATH" ]; then
  EXTRA+=(--model_name_or_path="$MODEL_PATH")
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
echo "[grpo] config=$CONFIG nproc=$NPROC server=$VLLM extra=${EXTRA[*]:-} train=${TRAIN_ARGS[*]:-}"
echo "[grpo] 起點：$([ -n "$MODEL_PATH" ] && echo "$MODEL_PATH（--model-path 覆蓋）" || echo "yaml 的 model_name_or_path")；$([ "$RESUME" = 1 ] && echo "從 output_dir 裡最新的 checkpoint 續跑" || echo "從頭開始")；請求的模型名 $EXPECT_MODEL"
# GPU_SAMPLE=1 的時候，訓練期間每 2 秒記一次卡上用了多少記憶體，結束印出峰值跟牆鐘秒數（探針用）
SAMPLER=""
if [ "${GPU_SAMPLE:-0}" = 1 ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > /tmp/gpu-mem.csv 2>/dev/null &
  SAMPLER=$!
fi
start_ts="$(date +%s)"
status=0
torchrun --nproc_per_node="$NPROC" scripts/training/grpo/environmental_evidencego.py "$CONFIG" \
  --rollout_server_url="$VLLM" "${EXTRA[@]}" ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"} || status=$?
if [ -n "$SAMPLER" ]; then
  kill "$SAMPLER" 2>/dev/null || true
  echo "[grpo] 訓練牆鐘 $(( $(date +%s) - start_ts )) 秒；卡上記憶體峰值 $(sort -n /tmp/gpu-mem.csv | tail -1) MiB（每 2 秒取樣）；torchrun 退出碼 $status"
fi
[ "$status" = 0 ] || exit "$status"

# 留出集的驗證：對 group 裡的 vLLM（已經同步到最新的權重）跑 150 列，用 E1 的提示、溫度 0
if [ -n "$RUN_DIR" ]; then
  mkdir -p "$RUN_DIR"
  TAG="val-after"
  [ -z "$END_STEP" ] || TAG="val-after-step$END_STEP"
  # 留出集的驗證用 base 提示：SFT 的訓練資料（expert_to_sft.py 的 --system-prompt 預設）跟 GRPO 的訓練
  # （yaml 的 environment_kwargs 沒有給 prompt_variant，環境的預設是 base）都是 base，三處要同一個版本。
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
    --max_workers 32 \
    --temperature 0 \
    --env_kwargs '{"prompt_variant": "base"}' \
    --save_trajectories "$RUN_DIR/$TAG.jsonl" \
    --output_path "$RUN_DIR/$TAG.json" 2>&1 | tail -n 30
  echo "[grpo] 驗證輸出在 $RUN_DIR/$TAG.json"
  if [ -s "$RUN_DIR/$TAG.jsonl" ]; then
    python -m evidencego.row_scores "$RUN_DIR/$TAG.jsonl" "$RUN_DIR/$TAG-scores.jsonl"
  fi
  echo "[grpo] output_dir 裡的 checkpoint："
  ls -d "$(python - "$CONFIG" <<'PY'
import sys

from ruamel.yaml import YAML

print(YAML(typ="safe").load(open(sys.argv[1], encoding="utf-8"))["output_dir"])
PY
)"/checkpoint-* 2>/dev/null || echo "（沒有 checkpoint）"
  ls -la "$RUN_DIR" | tail -n 12
fi
