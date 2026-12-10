#!/usr/bin/env bash
# 提交件的 eval_command：評審的映像檔（hopper-1.3.0）裡沒有 vLLM，用 evidencego/serve_transformers.py 起伺服器。
#   bash evidencego/eval_in_hopper.sh [模型] [seed]
# 協定：測試集 300 列、base 提示、每一回合上限 2048；牆鐘保護 22 分鐘（從這個指令啟動算），到期以後還沒寫完的列
# 不再生、算 0，總結寫明幾列、為什麼。有給 seed 就照主表的協定：溫度 0.7、這個 seed 當這一輪的名字；沒給是溫度 0（貪心）。
#
# 介面（環境變數；模型跟 seed 也可以用第一、第二個參數給）：
#   EVAL_MODEL      模型：Hub 的 repo 或路徑。預設 Qwen/Qwen3-4B-Instruct-2507。
#   EVAL_SEED       有給：溫度 0.7，seed 當輸出檔名跟 protocol 裡的名字。伺服器啟動的時候下這個種子；一批一起生，
#                   沒辦法逐請求下種子，所以每一輪是獨立的抽樣，跟主表的三個 seed 一樣不能重現。
#   EVAL_ARM        arm 的名字，寫進輸出檔名跟 protocol。沒給就照模型：原始模型是 E0，別的權重是 E2b（E1 要明給）。
#   EVAL_DATA       評測的資料。沒給就是 repo 的 evidencego_data/test.jsonl（沒有就產生，核 sha256）。
#   EVAL_BASE_URL   有值就經我們的轉送用那個端點（主辦自己用 vLLM 服務的時候）：不載模型、只轉送，牆鐘一樣（到期回 400）。
#   EVAL_SERVED_NAME 上游真正的模型名稱（本機路徑或別名）。請求的 model 換成它；預設跟 EVAL_MODEL 一樣。
#   EVAL_ROWS       列數，預設 300。      EVAL_BUDGET_S  牆鐘，預設 1320 秒（外層的硬殺是 27 分鐘）。
#   EVAL_ATTENTION  先試這一種 attention（flash_attention_2 或 sdpa），不行再換；實際用到的寫進 limits.json 跟 protocol。
#   EVAL_WORKERS / EVAL_BATCH / EVAL_SLOTS  沒給就照啟動時的顯示記憶體算（伺服器把選到的值印出來、寫進 limits.json）。
#   EVAL_OUT        輸出目錄的根；每一輪開一個唯一的子目錄（run-時間-亂數）。沒給就用系統暫存（$TMPDIR，沒有就是 /tmp）。
#                   不退到 repo 底下（規則：輸出要在 repo 以外）；EVAL_OUT 或 TMPDIR 指到 repo 裡的不收；兩個都不能用就退出 1。
#   EVAL_HARD_AFTER_S / EVAL_TERM_GRACE_S  硬殺在啟動以後滿幾秒（預設牆鐘加 300）、TERM 以後再等幾秒就 KILL（預設 10）；給測試縮短用。
# stdout 的第一行是給評審看的：量的是哪一個模型（指令帶的名稱或路徑、伺服器載到的 revision）、seed 跟溫度，接著是幾列
# 沒跑完、原因是什麼；之後是 halo 載自哪裡、總結的 JSON。評測自己的輸出都在那一輪目錄的 run.log（量的是哪一個模型也寫
# 在裡面）。沒跑完的列不算失敗：退出碼是 0。評測自己沒跑完（非 0 退出）才退出 1，第一行一樣是量的是哪一個模型。
set -euo pipefail
START=$(date +%s)
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENAI_API_KEY=local
MODEL="${1:-${EVAL_MODEL:-Qwen/Qwen3-4B-Instruct-2507}}"
GIVEN_SEED="${2:-${EVAL_SEED:-}}"
BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
# 沒給 arm 就照模型：原始模型（名稱，或快取目錄那種帶著名字的路徑）是 E0，別的權重是 E2b。eval_e0_e1.sh 擋得掉「不是原始
# 模型卻沒給 --arm」；提交的 run.command 跟評審跑的 eval_command 都沒有帶 arm，預設成 E0 會讓別的權重一啟動就退出 2。
ARM="${EVAL_ARM:-}"
if [ -z "$ARM" ]; then
  case "$MODEL" in
    "$BASE_MODEL"|*[Qq]wen3-4[Bb]-[Ii]nstruct-2507*) ARM=E0 ;;
    *) ARM=E2b ;;
  esac
fi
BUDGET_S="${EVAL_BUDGET_S:-1320}"   # 伺服器的牆鐘，從指令啟動算；到期以後評測收到 400 自己結束，總結跟收尾留 5 分鐘以上
ROWS="${EVAL_ROWS:-300}"
PORT="${EVAL_PORT:-8000}"
if [ -n "$GIVEN_SEED" ]; then
  SEED="$GIVEN_SEED"
  TEMPERATURE_ARGS=(--temperature 0.7)   # 主表的協定，明寫；檔名 e0-<seed>
  SEED_ARGS=(--seed "$GIVEN_SEED")
else
  SEED=20261209
  TEMPERATURE_ARGS=(--temperature 0)   # 檔名 e0-t0-<seed>
  SEED_ARGS=()
fi

choose_root () {   # 印出選中的目錄跟它的來源；不能寫的、在 repo 裡的都不收，兩個都不能用回傳 1
  local candidate path reason repo resolved created
  repo="$(pwd -P)"   # 這一支腳本在 repo 的根目錄下跑（上面 cd 過）；符號連結也解析掉
  for candidate in "${EVAL_OUT:-}（EVAL_OUT 指定的）" "${TMPDIR:-/tmp}/evidencego-judge（系統暫存）"; do
    path="${candidate%（*}"
    reason="${candidate#*（}"
    reason="${reason%）}"
    created=""
    [ -n "$path" ] || continue
    [ -e "$path" ] || created=1
    if ! mkdir -p "$path" 2>/dev/null || [ ! -w "$path" ]; then
      continue
    fi
    resolved="$(cd "$path" 2>/dev/null && pwd -P)" || resolved="$path"
    case "$resolved" in
      "$repo"|"$repo"/*)   # 規則：輸出要在 repo 以外。EVAL_OUT 指到 repo 裡、TMPDIR 在 repo 裡，都不收
        [ -z "$created" ] || rmdir "$path" 2>/dev/null || true   # 剛剛建立的空目錄收回去
        echo "[judge] ${reason}（${path}）在 repo 裡，不收" >&2
        continue ;;
    esac
    echo "$path|$reason"
    return 0
  done
  return 1
}

CHOSEN="$(choose_root)" || { echo "[judge] 輸出目錄兩個都不能用（EVAL_OUT 指定的、系統暫存）：不能寫，或在 repo 裡" >&2; exit 1; }
RUN="$(mktemp -d "${CHOSEN%%|*}/run-$(date +%Y%m%d-%H%M%S)-XXXXXX")"   # 原子地建立：兩個容器共用同一個根目錄也不會撞
exec 3>&1                                   # 3 是原本的 stdout：最後要給評審看的從這裡出去
exec > "$RUN/run.log" 2>&1                 # 其餘的輸出都進 run.log
MODE="溫度 0"
[ -z "$GIVEN_SEED" ] || MODE="溫度 0.7、seed $GIVEN_SEED"
echo "[judge] 模型 ${MODEL}、arm ${ARM}、${MODE}、$ROWS 列、輸出目錄 ${RUN}（${CHOSEN#*|}）、牆鐘 $BUDGET_S 秒（從指令啟動算）"
HALO_WHERE="$(python -c "import halo; print(halo.__file__)")"
echo "[judge] halo 載自 $HALO_WHERE"
HALO_WHERE="$HALO_WHERE" python - <<'PY'
import hashlib, os, pathlib

package = pathlib.Path(os.environ["HALO_WHERE"]).resolve().parent  # …/halo/__init__.py 的上一層是 halo/
for name in ("environments/rollouts/eval_runner.py", "environments/rollouts/episode_loop.py", "entrypoints/eval_contract.py"):
    digest = hashlib.sha256((package / name).read_bytes()).hexdigest()
    print(f"[judge] {digest}  halo/{name}")
PY

SERVER=""
EVAL_PID=""   # 評測那一組的領頭（它在自己的 process group 裡）；wait 收完以後清空
cleanup () {
  if [ -n "$EVAL_PID" ] && kill -0 "$EVAL_PID" 2>/dev/null; then   # 腳本被外面的訊號結束、評測還在跑：那一組一起帶走，不然會留下來
    kill -TERM -- "-$EVAL_PID" 2>/dev/null || true
    kill -KILL -- "-$EVAL_PID" 2>/dev/null || true
  fi
  [ -z "$SERVER" ] || kill "$SERVER" 2>/dev/null || true
}
trap cleanup EXIT
DATA_ARGS=()
[ -z "${EVAL_DATA:-}" ] || DATA_ARGS=(--dataset "$EVAL_DATA")
export EVAL_LIMITS_JSON="$RUN/limits.json"   # stamp_eval 把實際用到的 attention 寫進 protocol

LEFT=$((BUDGET_S - ($(date +%s) - START)))
[ "$LEFT" -gt 60 ] || { echo "[judge] 啟動以前就用掉太多時間，只剩 $LEFT 秒" >&3; exit 1; }
BASE="http://127.0.0.1:$PORT"   # 兩種模式都是我們這邊的伺服器在聽這個位址（自己生的，或是只轉送的）
WORKERS="${EVAL_WORKERS:-}"
if [ -n "${EVAL_BASE_URL:-}" ]; then
  # 主辦給了端點：我們的伺服器只轉送、不載模型，牆鐘跟自己生的時候一樣（到期回 400），不會只剩硬殺
  WORKERS="${EVAL_WORKERS:-32}"
  SERVER_ARGS=(--forward "${EVAL_BASE_URL%/}" --name "$MODEL" --served-name "${EVAL_SERVED_NAME:-$MODEL}" \
    --workers "$WORKERS" --stop-after "$BUDGET_S" --started-at "$START")
  echo "[judge] 用 ${EVAL_BASE_URL}，經我們的轉送（牆鐘一樣是 $LEFT 秒；轉送不會下種子）"
else
  BATCH_ARGS=()
  [ -z "${EVAL_BATCH:-}" ] || BATCH_ARGS=(--batch "$EVAL_BATCH")
  SERVER_ARGS=(--slots "${EVAL_SLOTS:-2}" --wait-ms 1500 --stop-after "$BUDGET_S" --started-at "$START" --limits-file "$RUN/limits.json"
    ${EVAL_ATTENTION:+--attention "$EVAL_ATTENTION"}
    "${SEED_ARGS[@]+"${SEED_ARGS[@]}"}" "${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"}")
  echo "[judge] 自己起伺服器，牆鐘 $LEFT 秒"
fi
python -m evidencego.serve_transformers "$MODEL" --name "$MODEL" --port "$PORT" "${SERVER_ARGS[@]}" > "$RUN/server.log" 2>&1 &
SERVER=$!
python - "$BASE" "$MODEL" "$RUN/limits.json" "$LEFT" "${EVAL_BASE_URL:-}" <<'PY'
import json, sys, time, urllib.request

base, model, limits, budget = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
forwarding = bool(sys.argv[5])
started = time.monotonic()
while time.monotonic() - started < budget:
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            ids = [item["id"] for item in json.loads(response.read().decode("utf-8"))["data"]]
        elapsed = time.monotonic() - started
        if model not in ids:
            raise SystemExit(f"伺服器不認得模型 {model!r}，它有：{ids}")
        print(f"[judge] 伺服器就緒，等了 {elapsed:.0f} 秒" + ("（轉送：上游連得上）" if forwarding else ""), flush=True)
        break
    except OSError:
        time.sleep(3)
else:
    raise SystemExit(f"伺服器 {budget} 秒內沒有就緒" + ("（上游連不上）" if forwarding else ""))
if not forwarding:
    try:
        print("[judge] 伺服器的上限：" + open(limits, encoding="utf-8").read().strip(), flush=True)
    except OSError:
        print("[judge] 伺服器沒有寫 limits.json", flush=True)
PY

# 實際量的是哪一個模型：指令帶的名稱或路徑、伺服器載到的 revision（Hub 的 commit；本機路徑沒有，伺服器沒有寫也沒有）、
# seed 跟溫度。沒給 seed 的那一輪是貪心，沒有取樣的種子（SEED 只是檔名的一部分），所以不寫 seed。
if [ -n "$GIVEN_SEED" ]; then
  SAMPLE="seed ${GIVEN_SEED}、溫度 0.7"
else
  SAMPLE="溫度 0（貪心，沒有取樣的種子）"
fi
if [ -n "${EVAL_BASE_URL:-}" ]; then
  MEASURED="模型 ${EVAL_SERVED_NAME:-$MODEL}（經我們的轉送到 ${EVAL_BASE_URL}，這邊沒有載模型）、${SAMPLE}"
else
  REVISION="$(python -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8')).get('revision') or '')" "$RUN/limits.json" 2>/dev/null || true)"
  if [ -n "$REVISION" ]; then
    MEASURED="模型 ${MODEL}（revision ${REVISION}）、${SAMPLE}"
  else
    MEASURED="模型 ${MODEL}（沒有 revision：本機路徑，或伺服器沒有寫）、${SAMPLE}"
  fi
fi
echo "[judge] 量的是 ${MEASURED}"
if [ -z "${EVAL_BASE_URL:-}" ]; then
  WORKERS="${EVAL_WORKERS:-$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['rows_total'])" "$RUN/limits.json" 2>/dev/null || echo 32)}"
fi

# --arm 一定給得到：別的權重不給會被 eval_e0_e1.sh 擋下，原始模型給路徑的時候也一樣。只有「原始模型、給名稱」維持不帶
# （protocol 裡的 arm 跟以前 E0 那些輪一樣是空的）。
if [ "$ARM" = E0 ] && [ "$MODEL" = "$BASE_MODEL" ]; then
  ARM_ARGS=()
else
  ARM_ARGS=(--arm "$ARM")
fi
PREFIX="e${ARM:1:1}"
STATUS=0
# 硬殺的外層上限：牆鐘加 5 分鐘。不用 timeout 指令（評審的環境不一定有，macOS 就沒有），自己看時鐘。
# 評測放在它自己的 process group 裡（set -m 只在啟動它的時候開）：硬殺的時候連它底下的 python 一起，先 TERM、
# 寬限（EVAL_TERM_GRACE_S，預設 10 秒）過了還活著就 KILL。
# wait 一定要擋：set -e 之下，被殺的評測回 143 會讓這一支腳本直接跳出，走不到下面印 run.log 的尾巴。
set -m
bash evidencego/eval_e0_e1.sh --model "$MODEL" "${ARM_ARGS[@]+"${ARM_ARGS[@]}"}" \
  --only base --seeds "$SEED" "${TEMPERATURE_ARGS[@]+"${TEMPERATURE_ARGS[@]}"}" --max-tokens 2048 \
  --max-workers "$WORKERS" --num-examples "$ROWS" --vllm "$BASE" --out "$RUN" "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}" \
  < /dev/null &
EVAL_PID=$!
set +m
HARD_AT=$((START + ${EVAL_HARD_AFTER_S:-$((BUDGET_S + 300))}))
while kill -0 "$EVAL_PID" 2>/dev/null && [ "$(date +%s)" -lt "$HARD_AT" ]; do
  sleep 2
done
if kill -0 "$EVAL_PID" 2>/dev/null; then
  TERM_GRACE="${EVAL_TERM_GRACE_S:-10}"
  echo "[judge] 啟動 $(( $(date +%s) - START )) 秒評測還沒停（上限 $((HARD_AT - START)) 秒）：整個 process group 先 TERM，${TERM_GRACE} 秒以後 KILL"
  kill -TERM -- "-$EVAL_PID" 2>/dev/null || kill -TERM "$EVAL_PID" 2>/dev/null || true
  TERM_UNTIL=$(( $(date +%s) + TERM_GRACE ))
  while kill -0 "$EVAL_PID" 2>/dev/null && [ "$(date +%s)" -lt "$TERM_UNTIL" ]; do
    sleep 1
  done
  kill -KILL -- "-$EVAL_PID" 2>/dev/null || true   # 不理 TERM 的（評測底下的子行程）在這裡走
  wait "$EVAL_PID" 2>/dev/null || true
  STATUS=124
else
  wait "$EVAL_PID" || STATUS=$?
fi
EVAL_PID=""   # 收完了：以後 cleanup 不會去殺一個已經被回收的 pid
SEED_NOTE="$(grep -m1 '沒有 --seed' "$RUN/run.log" || true)"
[ -z "$SEED_NOTE" ] && SEED_NOTE="評測吃得到 --seed（eval_e0_e1.sh 沒有報說沒有）"

if [ "$STATUS" != 0 ]; then
  echo "量的是 ${MEASURED}" >&3
  echo "[judge] 評測自己沒跑完（退出碼 ${STATUS}），run.log 的最後 30 行：" >&3
  tail -n 30 "$RUN/run.log" >&3
  exit 1
fi

STEM="$RUN/$PREFIX-t0-$SEED"   # 沒給 seed：溫度 0，eval_e0_e1.sh 的檔名帶 -t0
[ -z "$GIVEN_SEED" ] || STEM="$RUN/$PREFIX-t0.7-$SEED"   # 有 seed：溫度 0.7，檔名帶 -t0.7（跟 eval_e0_e1.sh 的 TAG 一樣）
python -m evidencego.judge_summary "$STEM.jsonl" --budget-s "$BUDGET_S" --expect-rows "$ROWS" > "$RUN/summary.txt"
{
  echo "量的是 ${MEASURED}：$(head -n 1 "$RUN/summary.txt")"
  tail -n +2 "$RUN/summary.txt"
  echo "[judge] halo 載自 ${HALO_WHERE}；$SEED_NOTE"
  if [ -n "${EVAL_BASE_URL:-}" ]; then
    echo "[judge] 用的是主辦的端點（${EVAL_BASE_URL}），經我們的轉送；這條路不定同時幾列"
  else
    grep -m1 '伺服器的上限' "$RUN/run.log" || echo "[judge] 伺服器沒有寫 limits.json，worker 數用預設的 32"
  fi
  echo "[judge] 評測自己的輸出跟伺服器的 log 在 ${RUN}（run.log、server.log）"
} >&3
exit 0
