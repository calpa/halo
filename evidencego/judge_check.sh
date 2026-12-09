#!/usr/bin/env bash
# 評審環境的檢查：在 hopper-1.3.0 的映像檔裡（沒有 vLLM）用 serve_transformers.py 載併好的權重，量三個數：
#   1. 模型載入到可以接請求要多久（T_READY）
#   2. 從 Hub 下載 8 GB 的原始模型要多久（T_DOWNLOAD；評審拉 E2b 的時候是同一個量）
#   3. 5 局跑完要多久（T_5EP）；再多跑 40 列估整個測試集（300 列乘 3 個 seed）的時間（T_40）
# 三個加起來要留在 15 分鐘以內（評審的 eval_command 有 30 分鐘，評審的 node 不會比這裡快）。
#
#   hf jobs run --flavor h200 … -v hf://datasets/calpaliu/evidencego-halo-src:/src:ro \
#     -v hf://buckets/calpaliu/halo-runs:/outputs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#     bash -c 'tar -xzf /src/evidencego-src.tar.gz -C /workspace && bash /workspace/evidencego/judge_check.sh'
set -uo pipefail
cd /workspace
export PYTHONPATH=/workspace OPENAI_API_KEY=local
MODEL="${1:-/outputs/itsuki-e3/e2b-qwen3-4b-merged-20261209}"

( T0=$(date +%s)
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))" > /tmp/dl.log 2>&1
  echo "T_DOWNLOAD=$(( $(date +%s) - T0 ))" >> /tmp/dl.log ) &
DL=$!

python -m evidencego.serve_transformers "$MODEL" --name e2b --port 8000 --batch "${BATCH:-16}" > /tmp/serve.log 2>&1 &
SP=$!
python - <<'PY'
import time
import urllib.request

started = time.monotonic()
while time.monotonic() - started < 600:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3).read()
        print(f"T_READY={time.monotonic() - started:.0f}", flush=True)
        break
    except OSError:
        time.sleep(2)
else:
    raise SystemExit("server 600 秒內沒有就緒")
PY

python -m evidencego.generate --families all --n 3000 --seed 20261210 --split train --out evidencego_data/train.jsonl --no-manifest > /dev/null 2>&1
python -m evidencego.make_val_split --train evidencego_data/train.jsonl --out evidencego_data/val.jsonl --check-halo --allow-other-digest > /dev/null 2>&1

evaluate () {   # evaluate <列數> <worker 數> <標籤>
  local T0; T0=$(date +%s)
  python scripts/environments/inference/eval_evidencego.py \
    --env_type evidencego --dataset evidencego_data/val.jsonl --split test \
    --context_fields family --group_by family --success_threshold 2.0 \
    --base_url http://127.0.0.1:8000/v1 --model e2b \
    --num_examples "$1" --max_workers "$2" --temperature 0.7 --max_tokens 2048 \
    --env_kwargs '{"prompt_variant": "base"}' \
    --save_trajectories "/tmp/$3.jsonl" --output_path "/tmp/$3.json" 2>&1 | grep -E 'overall:|trajectory:|Error|error' | head -4
  echo "T_$3=$(( $(date +%s) - T0 ))"
}

evaluate 5 5 5EP
evaluate "${ROWS:-40}" 16 "40"

kill "$SP" 2>/dev/null
wait "$DL" 2>/dev/null
tail -n 2 /tmp/dl.log
python - <<'PY'
import re

spans = [float(x) for x in re.findall(r"一批 \d+ 個，([0-9.]+) 秒", open("/tmp/serve.log", encoding="utf-8").read())]
sizes = [int(x) for x in re.findall(r"一批 (\d+) 個", open("/tmp/serve.log", encoding="utf-8").read())]
print(f"server：{len(spans)} 批，生成共 {sum(spans):.0f} 秒，平均一批 {sum(spans) / max(len(spans), 1):.1f} 秒、{sum(sizes) / max(len(sizes), 1):.1f} 個")
PY
echo "JUDGE-CHECK-DONE"
