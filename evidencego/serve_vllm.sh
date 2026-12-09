#!/usr/bin/env bash
# vLLM server 的啟動器：一律帶釘住的模板（evidencego/chat_templates/qwen3-instruct-2507.jinja）。
# 在 vllm-0.32.0-1.3.0 的 job 裡跑。呼叫端先把原始碼快照裡的 evidencego/ 解到 /t：
#   bash -c "mkdir -p /t && tar -xzf /src/evidencego-src.tar.gz -C /t evidencego && \
#            bash /t/evidencego/serve_vllm.sh <模型路徑或名稱> <served-model-name> --port 8000 --dtype auto …"
# sha256 印進 log；評測輸出的後設資料（evidencego/stamp_eval.py）記的是同一個 sha。
# --chat-template 帶檔案的時候，模型目錄裡的 chat_template.jinja 不會被用到（併好的目錄帶的是訓練時的模板）。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"   # …/evidencego
TPL="$HERE/chat_templates/qwen3-instruct-2507.jinja"
[ -f "$TPL" ] || { echo "[serve] 找不到釘住的模板：$TPL" >&2; exit 2; }
[ $# -ge 2 ] || { echo "用法：serve_vllm.sh <模型路徑或名稱> <served-model-name> [vllm 的其他參數…]" >&2; exit 2; }
model="$1"
name="$2"
shift 2

expected="$(PYTHONPATH="$(dirname "$HERE")" python3 -c 'from evidencego import chat_template; print(chat_template.PINNED_CHAT_TEMPLATE_SHA256)')"
actual="$(sha256sum "$TPL" | cut -d' ' -f1)"
[ "$actual" = "$expected" ] || { echo "[serve] 模板的 sha256 不對：$actual（常數是 $expected）" >&2; exit 2; }
echo "[serve] 模板 $TPL sha256 $actual"

exec vllm serve "$model" --served-model-name "$name" --chat-template "$TPL" "$@"
