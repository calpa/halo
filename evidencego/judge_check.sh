#!/usr/bin/env bash
# 評審環境的檢查：在 hopper-1.3.0 的映像檔裡（沒有 vLLM）用 serve_transformers.py 載併好的權重。
#   1. 模型載入到可以接請求要多久（T_READY）
#   2. 從 Hub 下載 8 GB 的原始模型要多久（T_DOWNLOAD；評審拉 E2b 的時候是同一個量）
#   3. 5 局跑完要多久（T_5EP）
#   4. 挑留出集最前面的 10 列、溫度 0，跟 vLLM 同一批列的軌跡逐回合比（工具呼叫的文字、內文、回合數）
#   5. 80 列、64 個 worker、溫度 0 要多久（T_80），用來估測試集 300 列的時間
#
# 記憶體：一批 32 列、兩批輪流，每一列最長是提示加 2048 個 token；64 列乘 7000 個 token 的 KV 大約 64 GB，80 GB 的卡放得下。
# 1 到 3 加起來要留在 15 分鐘以內（評審的 eval_command 有 30 分鐘，評審的 node 不會比這裡快）。
#
#   hf jobs run --flavor h200 … -v hf://datasets/calpaliu/evidencego-halo-src:/src:ro \
#     -v hf://buckets/calpaliu/halo-runs:/outputs:ro public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#     bash -c 'tar -xzf /src/evidencego-src.tar.gz -C /workspace && bash /workspace/evidencego/judge_check.sh'
set -uo pipefail
cd /workspace
export PYTHONPATH=/workspace OPENAI_API_KEY=local
MODEL="${1:-/outputs/itsuki-e3/e2b-qwen3-4b-merged-20261209}"
# vLLM 對同一批留出集列、溫度 0 的軌跡（evidencego/eval_e0_e1.sh 的輸出），第 4 步拿來比
REFERENCE="${REFERENCE:-/outputs/itsuki-e3/e3-start-cap2048/e2-t0-20261209.jsonl}"

( T0=$(date +%s)
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))" > /tmp/dl.log 2>&1
  echo "T_DOWNLOAD=$(( $(date +%s) - T0 ))" >> /tmp/dl.log ) &
DL=$!

python -m evidencego.serve_transformers "$MODEL" --name e2b --port 8000 \
  --batch "${BATCH:-32}" --wait-ms "${WAIT_MS:-1500}" --slots "${SLOTS:-2}" --chunk "${CHUNK:-32}" > /tmp/serve.log 2>&1 &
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

evaluate () {   # evaluate <列數> <worker 數> <溫度> <標籤> <最長秒數>
  local T0; T0=$(date +%s)
  timeout "$5" python scripts/environments/inference/eval_evidencego.py \
    --env_type evidencego --dataset evidencego_data/val.jsonl --split test \
    --context_fields family --group_by family --success_threshold 2.0 \
    --base_url http://127.0.0.1:8000/v1 --model e2b \
    --num_examples "$1" --max_workers "$2" --temperature "$3" --max_tokens 2048 \
    --env_kwargs '{"prompt_variant": "base"}' \
    --save_trajectories "/tmp/$4.jsonl" --output_path "/tmp/$4.json" 2>&1 | grep -E 'overall:|trajectory:|Error|error' | head -4
  echo "T_$4=$(( $(date +%s) - T0 ))（含評測自己啟動；timeout $5）"
}

evaluate 5 5 0.7 5EP 300
evaluate 10 10 0 T10 300
echo "--- 跟 vLLM 逐回合比（溫度 0；兩邊每一回合的文字都印在下面，留檔）---"
if [ -f "$REFERENCE" ]; then
  python -m evidencego.compare_servers "$REFERENCE" /tmp/T10.jsonl --limit 10 --dump > /tmp/T10-compare.txt 2>&1
  cat /tmp/T10-compare.txt
else
  echo "沒有 vLLM 的參考檔：$REFERENCE"
fi
evaluate "${ROWS:-80}" 64 0 T80 240

kill "$SP" 2>/dev/null
wait "$DL" 2>/dev/null
tail -n 2 /tmp/dl.log
python - <<'PY'
import re

log = open("/tmp/serve.log", encoding="utf-8").read()
spans = [float(x) for x in re.findall(r"一批 \d+ 個，這一段 ([0-9.]+) 秒", log)]
sizes = [int(x) for x in re.findall(r"一批 (\d+) 個", log)]
print(f"server：{len(spans)} 段，生共 {sum(spans):.0f} 秒，平均一段 {sum(spans) / max(len(spans), 1):.2f} 秒；一批平均 {sum(sizes) / max(len(sizes), 1):.1f} 個")
PY
echo "--- 記憶體（每一段結束印一次，最後兩行是尖峰）---"
grep '記憶體' /tmp/serve.log | tail -n 2
echo "--- transformers 這一邊的 10 列軌跡（gzip 再 base64；vLLM 那一邊是 $REFERENCE）---"
gzip -9c /tmp/T10.jsonl | base64 -w0
echo
echo "JUDGE-CHECK-DONE"
