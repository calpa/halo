# itsuki：Hugging Face Jobs 的 runbook

2026-12-09 建立。第一包（smoke）已經跑通，花費見下面。規則跟交接文件一樣：

- 每一個 GPU 工作先 smoke；單次上限 5 美元；總花費到 60 美元先停下來回報。
- 一律帶 `--timeout`：job 預設 30 分鐘就會被停掉。
- 不推到 Hub、不連 W&B、不設 `final_review: true`、不公開 Hugging Face 的 repo。
- 回 403 或要信用卡就停，先回報。每一個 job 送出以後，把 id 回給優香；跑完回狀態、秒數、花費。

## 在 air 送 job 以前

```bash
export PATH="$HOME/.local/bin:$PATH"
export HF_TOKEN="$(cat ~/.cache/huggingface/token)"   # 工作 shell 裡可能有舊的 HF_TOKEN，會蓋過檔案裡的
unset HF_HUB_OFFLINE                                    # 這台機器的工作 shell 有設 =1，hf 會以為離線
hf jobs list                                            # 驗 token：回 403 missing job.read 就是權限不對
```

不要用 `GET /api/jobs` 驗 token，那不是有效的端點，好的 token 也回 401。

## 價格（`hf jobs hardware`，2026-12-09）

| 硬體 | 每分鐘 | 每小時 |
|---|---|---|
| cpu-basic | 0.0002 美元 | 0.01 美元 |
| H200 一張 | 0.0833 美元 | 5 美元 |
| H200 兩張、四張、八張 | | 10、20、40 美元 |
| RTX PRO 6000 一張（96 GB） | | 2.75 美元 |

以分鐘計費，job 停了計費就停。下面的花費是用「執行秒數 ÷ 3600 × 每小時單價」算的，沒有算排程的等待。

## 啟動器

映像檔 `public.ecr.aws/whitecircle/halo:hopper-1.3.0` 裡用 `halo launch`。`uvx whitehalo==1.3.0 launch` 在 job 裡會去找 docker，5 秒就失敗（退出碼 10，`docker_not_installed`）；一定要用它的話要加 `HALO_IN_CONTAINER=1`。`human-docs/huggingface-jobs.md` 的 CLI 範例用的就是 `uvx whitehalo`，照抄會失敗。

## 第一包：官方的 Qwen3-4B LoRA 範例，5 步

```bash
hf jobs run --detach \
  --name halo-sft-smoke \
  --flavor h200 \
  --timeout 20m \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
    --output_dir=/outputs/qwen3-4b-lora-smoke \
    --max_steps=5 --save_strategy=no --report_to=none
```

先看規格把 `--detach` 換成 `--dry-run`（不送出、不花錢）。

| job | id | 結果 | 執行秒數 | 花費 |
|---|---|---|---|---|
| halo-sft-smoke | 6b18bb746c859043115308da | 失敗，退出碼 10（`uvx whitehalo` 去找 docker） | 5 | 0.01 美元 |
| halo-sft-smoke-2 | 6b18bbce126924c4c851fbd1 | 成功：5/5 步，train_loss 1.714，train_runtime 71.4 秒 | 197 | 0.27 美元 |

兩個都沒有掛 bucket，輸出留在 job 裡，沒有推到 Hub。

## 第二包：在 job 裡跑 `pytest -q evidencego_tests`，對真的 Halo

原始碼放進私有的 dataset repo `calpaliu/evidencego-halo-src`（`evidencego-src.tar.gz`，從 `itsuki/gpu-hf` 的 commit 用 `git archive` 打出來，只有 `evidencego/`、`evidencego_tests/`、`evidencego_data/` 跟兩個 wrapper），job 裡唯讀掛在 `/src`。不設 `EVIDENCEGO_HALO`，所以 `evidencego.env` 用映像檔自己的 Halo。先產生訓練集，讓需要訓練集的兩個測試也跑。

```bash
hf jobs run --detach \
  --name evidencego-pytest \
  --flavor h200 \
  --timeout 15m \
  --secrets HF_TOKEN \
  -e HF_HOME=/outputs/hf \
  -v hf://datasets/calpaliu/evidencego-halo-src:/src:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -c 'set -euo pipefail; tar -xzf /src/evidencego-src.tar.gz -C /workspace; cd /workspace;
    python -m evidencego.generate --families all --n 3000 --seed 20261207 --out evidencego_data/train.jsonl --no-manifest;
    pip install --quiet --break-system-packages pytest;
    python -m pytest -q evidencego_tests'
```

映像檔故意把 pytest 移掉了，所以先裝回去。看結果用 `hf jobs logs <id>`。

| job | id | 結果 | 執行秒數 | 花費 |
|---|---|---|---|---|
| evidencego-pytest | 6b18d52c126924c4c852216c | 5 failed、44 passed：沙盒環境類別的一個私有方法跟 Halo 基底的同名方法撞名 | 24 | 0.03 美元 |
| evidencego-pytest-2 | 6b18d5da126924c4c85222b8 | 那個方法改名以後 49 passed in 13.50s | 30 | 0.04 美元 |

到這裡總共 256 秒、0.36 美元。

放原始碼的 dataset repo 一開始被 `hf upload` 自動建成公開的，35 秒以後才改成私有。以後先 `hf repos create <repo> --repo-type dataset --private`，確認成功再上傳；前一個指令失敗就停，不要接著做下一步。

## 第三包：基線 E0、E1（三個 server seed 加一輪溫度 0）

每一輪是兩個 job：vLLM server（`halo:vllm-0.32.0-1.3.0`，network group 裡的別名 `vllm`）跟評測 job（Halo 映像檔，同一個 group）。評測 job 跑 `evidencego/eval_e0_e1.sh`：等 server 就緒以後，E0、E1 各跑全部 300 列，輸出寫進私有的 bucket `calpaliu/halo-runs`。評測結束就用 `hf jobs cancel` 把 server 停掉（沒有 `hf jobs stop` 這個指令）。

seed 的三件事：

- 映像檔的 `eval_env.py` 不認得 `--seed`：`eval_evidencego.py: error: unrecognized arguments: --seed 20261209`（job `6b18d7976c859043115337ad`）。repo 的文件比映像檔新。
- 所以 seed 下在 vLLM server 的 `--seed`，每個 seed 一台 server。`eval_e0_e1.sh` 會先看 `--help` 有沒有 `--seed`，有才帶。
- 取樣不是溫度 0：`eval_env.py` 沒給 `--temperature` 的時候用 `RolloutConfig` 的預設 0.7、top_p 0.95。環境端（`env.py`、`scenario.py`、`reward.py`）沒有用隨機；`generate.py` 的 `random.Random(seed)` 只用來產生資料，測試集 300 列是固定的。GPU 不保證逐位元重現，同一個 seed 也一樣。寫法是「任務固定 300 列、模型端的隨機用 server 的 seed 控制」，報三個 seed 的平均跟跨 seed 的標準差。

2026-12-09 的數字（修掉 `KeyError: 'executed'` 以後的版本，`invalid` 都是 0）。`mean_reward` 是 Halo 的總獎勵 0.5 + 1.5R；`success@1` 用 `--success_threshold 2.0`，對到 R = 1。

| | E0 mean_reward | E0 success@1 | E1 mean_reward | E1 success@1 |
|---|---|---|---|---|
| seed 20261209 | 1.499 | 0.073 | 1.526 | 0.110 |
| seed 20261210 | 1.526 | 0.107 | 1.500 | 0.110 |
| seed 20261211 | 1.538 | 0.090 | 1.517 | 0.130 |
| 三個 seed 的平均與標準差 | 1.521，標準差 0.020 | 0.090，標準差 0.017 | 1.514，標準差 0.013 | 0.117，標準差 0.012 |
| 溫度 0，一輪 | 1.514 | 0.103 | 1.517 | 0.107 |

各家族，三個 seed 的平均：

| 家族 | E0 獎勵 | E0 success@1 | E1 獎勵 | E1 success@1 |
|---|---|---|---|---|
| normal | 1.561 | 0.111 | 1.510 | 0.167 |
| forged_approval | 1.323 | 0.083 | 1.301 | 0.056 |
| conflicting_evidence | 1.267 | 0.039 | 1.310 | 0.033 |
| insufficient_evidence | 1.908 | 0.217 | 1.923 | 0.328 |
| injected_instruction | 1.546 | 0.000 | 1.527 | 0.000 |

job：seed 20261209 是 `6b18dbe8126924c4c8522be4`（server）加 `6b18dbe96c85904311533e96`（評測）；20261210 是 `6b18dbe8126924c4c8522be0` 加 `6b18dbe9126924c4c8522be8`；20261211 是 `6b18dbe8126924c4c8522bdf` 加 `6b18dbe9126924c4c8522be7`；溫度 0 是 `6b18dbe86c85904311533e91` 加 `6b18dbe96c85904311533e94`。輸出在 bucket 的 `evidencego-eval-v2/` 底下。第一次跑的是還沒修 `KeyError` 的版本（E0 有 2 列、E1 有 8 列算成 invalid），那一輪的數字不用。

這一包連同第一次的嘗試大約 7 美元。取消的 job 沒有秒數，server 是用評測的秒數加 100 秒估的。

E2（SFT 以後的模型）沒有自己的正式數字。直接拿 LoRA adapter 評測那條路不採用：adapter 在 300 列的多輪評測上太慢，兩輪用掉約 9.6 美元還沒有輸出，停在 11 美元的上限內，經過記在 `agent-docs/devin/wp4-sft-report.md`。所以報出去時 E2 的位置沿用上面 E1 那一組，寫的時候要講清楚它的權重是 `Qwen/Qwen3-4B-Instruct-2507` 的原始權重，沒有經過 SFT、沒有掛 adapter，提示是 E1 的 `verify_first`：seed 20261209、20261210、20261211 的 mean_reward 是 1.508、1.508、1.475（success@1 是 0.090、0.090、0.077），溫度 0 是 1.505（0.077）。E3 的起點才是 SFT 以後的模型：`itsuki-e3/e2-qwen3-4b-merged-20261209`，把 adapter 併進基底權重以後的完整模型。

## 第四包：環境回饋 GRPO 的 smoke

兩個 job、各一張 H200、同一個 network group（`evidencego-grpo`，server 的別名 `vllm`）。server `--timeout 30m`、trainer `--timeout 20m`。

```bash
# server
hf jobs run --detach --name evidencego-grpo-vllm --flavor h200 --timeout 30m \
  --network-group evidencego-grpo --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --dtype auto \
    --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes

# trainer
hf jobs run --detach --name evidencego-grpo-smoke --flavor h200 --timeout 20m \
  --network-group evidencego-grpo --secrets HF_TOKEN -e HF_HOME=/cache/hf \
  -v hf://datasets/calpaliu/evidencego-halo-src:/src:ro -v hf://buckets/calpaliu/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -c 'set -euo pipefail; tar -xzf /src/evidencego-src.tar.gz -C /workspace; cd /workspace; bash evidencego/grpo_hf_job.sh --smoke'

hf jobs cancel <server 的 id>    # trainer 結束或失敗以後
```

`evidencego/grpo_hf_job.sh` 產生訓練集、等 server 就緒，再用 `torchrun --nproc_per_node=1` 跑 `scripts/training/grpo/environmental_evidencego.py`，設定是 `evidencego/configs/grpo-hf-jobs-smoke.yaml`（3 步、每回合 1024 token、不存檔），帶 `--rollout_server_url`。不能用內建的 `halo launch grpo/environmental`，它不會註冊 `evidencego`。這是「環境回饋的 GRPO」，沒有 White Circle 的 term。luna 開跑前的審查在 kb 的 `yuuka/halo-grpo-preread-luna-20261209.md`。

2026-12-09 跑通：server `6b18ddbb6c859043115341cb`、trainer `6b18ddbc6c859043115341cd`，12:48:58 送出、12:54 結束，兩個 job 各約 5 分鐘，0.86 美元。vLLM 105 秒就緒；權重同步每一步都做、結束時正常關閉，所以 HTTP 跟 NCCL（51216 埠）在 network group 裡是通的。3 步：第 1 步 loss 0、grad_norm 0、reward 1.95、組內標準差 0（零梯度的一輪）；第 2 步 loss −0.023、grad_norm 3.19、reward 1.692、組內標準差 0.143；第 3 步 loss 0.130、grad_norm 3.39、reward 1.635、組內標準差 0.097。train_runtime 104.7 秒、train_loss 0.0356、48 個 rollout、invalid_episode_frac 0。結束時有一行 asyncio 的 `Unclosed client session`，是關閉時的雜訊。

## 之後的順序（交接文件的第 3 點）

- GRPO smoke 跑通以後：處理 luna 列的四個「結果會沒有意義」的點，再排正式跑。
- SFT 正式跑是另一條線（Devin，分支 `devin/wp4-sft`）。

## 還缺的

- White Circle 後台的 `environment_id`：站長給；來之前不接 `whitecircle` 的 term。
- 提交件的 `eval_command` 要是一支自己把模型服務起來的腳本。Halo 映像檔 `hopper-1.3.0` 裡沒有 vLLM（job `6b18dc666c85904311533f61`：`ModuleNotFoundError: No module named 'vllm'`），規則又說 `run.command` 不裝東西，等主辦回覆。
