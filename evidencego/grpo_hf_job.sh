#!/usr/bin/env bash
# 在 Hugging Face Jobs 的 Halo 映像檔裡跑 EvidenceGo 的環境回饋 GRPO。
# 工作流程：原始碼快照已經解到 /workspace（命令列先做 tar）、在 /workspace 執行本腳本：
# 產生訓練集 → 等 network group 裡的 vLLM server 就緒 → 用 torchrun 跑我們的 wrapper（它會註冊 evidencego）。
#
#   bash evidencego/grpo_hf_job.sh --smoke                       # 3 步、不存檔，只求載得起來、跑得完
#   bash evidencego/grpo_hf_job.sh --config <yaml> [--nproc N]   # 正式跑（yaml 的 output_dir 指到 bucket 的 /outputs）
#
# 不能用映像檔內建的 halo launch grpo/environmental：它不會註冊 evidencego。
set -euo pipefail

CONFIG="evidencego/configs/grpo-hf-jobs-smoke.yaml"
NPROC=1
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) CONFIG="evidencego/configs/grpo-hf-jobs-smoke.yaml" ;;
    --config) CONFIG="$2"; shift ;;
    --nproc) NPROC="$2"; shift ;;
    *) echo "不認識的參數：$1" >&2; exit 2 ;;
  esac
  shift
done
cd /workspace
# 映像檔本來就有 PYTHONPATH=/workspace；在別的地方跑的時候，也讓 repo 根目錄 import 得到
export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"
# 對真的 Halo：EVIDENCEGO_HALO 不能是 stub
unset EVIDENCEGO_HALO
VLLM="${VLLM_URL:-http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000}"

# 訓練集不進 repo，在 job 裡產生（同一個 seed 永遠是同一批）
if [ ! -s evidencego_data/train.jsonl ]; then
  python -m evidencego.generate --families all --n 3000 --seed 20261207 --out evidencego_data/train.jsonl --no-manifest
fi
test -s evidencego_data/train.jsonl

# 等 vLLM server 起來，最多等 20 分鐘
VLLM="$VLLM" python - <<'PY'
import os
import time
import urllib.request

base = os.environ["VLLM"]
for attempt in range(240):
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            body = response.read().decode("utf-8")
        print(f"[grpo] vLLM 就緒，等了 {attempt * 5} 秒：{body[:160]}", flush=True)
        break
    except Exception as error:  # 還沒起來：連線被拒或逾時
        last = error
        time.sleep(5)
else:
    raise SystemExit(f"[grpo] vLLM 20 分鐘內沒有就緒：{base}（最後的錯誤：{last}）")
PY

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
echo "[grpo] config=$CONFIG nproc=$NPROC server=$VLLM"
torchrun --nproc_per_node="$NPROC" scripts/training/grpo/environmental_evidencego.py "$CONFIG" --rollout_server_url="$VLLM"
