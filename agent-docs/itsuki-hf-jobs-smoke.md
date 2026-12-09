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

### Arm 對照表（編號照 `docs/sandbox-spec.md` 第 91 行）

| arm | 權重 | 系統提示 | 正式數字（300 列測試集） |
|---|---|---|---|
| E0 | `Qwen/Qwen3-4B-Instruct-2507` 的原始權重 | `base`（預設） | 有，見下表 |
| E1 | 跟 E0 同一份權重，沒有經過任何訓練 | `verify_first`（先查證） | 有，見下表 |
| E2 | E2b：SFT 用釘住的模板重做、LoRA r64 併進基底權重以後的完整模型（`itsuki-e3/e2b-qwen3-4b-merged-20261209`） | `base`，SFT 訓練資料用的就是這一個 | 還沒跑，等 miku 點頭 |
| E3 | 從 E2b 的同一份權重出發的環境回饋 GRPO（沒有 White Circle 的 term） | `base`，訓練跟留出集驗證都是 | 還沒跑 |

E3 的門檻比的是 E2b：同一份權重、同一個提示、同一個模板。E1 只當參考。

**修正模板以前的 E2 是壞的，數字不進任何一張表。** 那個模型（`itsuki-e3/e2-qwen3-4b-merged-20261209`）的 SFT 用 `jinja-templates/qwen3/qwen3-native.jinja` 渲染：訓練文字裡最後一則 assistant（finish 那一輪）的開頭多一個空的 `<think>` 區塊，其他輪沒有；評測的時候每一輪的生成提示都是裸的 `<|im_start|>assistant`，模型到了該 finish 的狀態只會一直吐 `<tool_call>`。所以修正模板以前 E2 被壓低：留出集 150 列在 32768 的上限下跑 11 分鐘只有 9 列寫完。把 16 局失敗的對話原樣送回去要下一輪，16 比 16 寫到 2048 的上限（`<tool_call>` 連開一千多次）；生成提示帶上空的 think 區塊以後 16 比 16 正常 finish。證據跟原始文字在 kb 的 `itsuki/halo/e2-runaway-turn-diag-20261209.md`，工具是 `evidencego/diag_stop.py`。

**模板。** 只有一份：`evidencego/chat_templates/qwen3-instruct-2507.jinja`，是 `Qwen/Qwen3-4B-Instruct-2507` 的 tokenizer 預設模板，sha256 `64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326`（常數在 `evidencego/chat_template.py`）。SFT（`sft-lora.yaml`）用它渲染；每一台評測的 server 用 `evidencego/serve_vllm.sh` 啟動，它帶 `--chat-template` 指到同一個檔，啟動的時候先核 sha256 再印進 log。E0、E1 的基線是從 Hub 載原始模型、server 用 tokenizer 的預設模板量的，跟這一份逐位元組相同，模板上不用重跑。每一輪評測的輸出都多一個 `protocol`（模板的 sha256、生成上限、溫度、提示版本、arm），由 `evidencego/stamp_eval.py` 寫進 JSON 跟軌跡檔第一行的 meta。

**提示版本。** SFT 的訓練資料用的是 `base`，三個來源一致：`agent-docs/devin/wp4-sft-report.md` 第 49 行、`evidencego/expert_to_sft.py` 的 `--system-prompt` 預設值、E3 的 yaml（`environment_kwargs` 沒有給 `prompt_variant`，環境的預設是 `base`）。所以 E2 的評測、E3 的留出集驗證跟正式評測都用 `base`，各自跟訓練同一個提示；`verify_first` 只有 E1 在用。`eval_e0_e1.sh` 的檔名裡 `e0` 是 `base`、`e1` 是 `verify_first`；評測別的權重一定要給 `--arm`（例如 `E2b`），檔名才會是 `E2b-e0-…`，不會被當成 E0、E1 的數字。

**生成上限。** 評測的上限是 32768，在 `eval_command` 跟每一輪的 `protocol` 明寫（`eval_e0_e1.sh --max-tokens 32768`），E0、E1 沒有重測：它們的基線是沒給上限、用映像檔預設的 32768 量的（軌跡檔第一行的 meta 記著 `max_tokens: 32768`）。GRPO 訓練的每回合上限是 1024（miku 定的：E2b 那 16 局最長的一輪是 153 個 token），不高於評測的上限；但訓練時的獎勵跟評測時的獎勵不是同一個條件，截斷只發生在訓練，報告要寫明。開 E3 以前先用一支 1 步的探針確認 1024 下截斷率是 0、尖峰記憶體放得下。

**檔名。** `summarize_eval.py` 只掃 `e<數字>-…` 的檔名：E0、E1 是 `e0-<seed>`、`e1-<seed>`；E2b 是 `e2-<seed>`、`e2-t0-<seed>`（`--arm E2b` 會推出前綴 `e2`，也可以用 `--prefix` 明給）；E3 是 `e3-`。arm 的全名放在 `protocol` 裡。`protocol` 的上限跟溫度沒給的時候，從軌跡檔第一行 meta 的 `rollout.max_tokens` 跟 `rollout.temperature` 讀實際的值。

### E2b 的三樣檢查（2026-12-09 晚，釘住的模板、溫度 0、上限 2048、`base`）

| 檢查 | 結果 |
|---|---|
| 第一輪 16 列 | 16 比 16 停、都被剖析成工具呼叫，最多 49 個 token |
| 16 局失敗樣本的重現（舊的 E2 在這裡 16 比 16 寫到上限） | 16 比 16 停、都被剖析成工具呼叫，最多 153 個 token |
| 留出集前 16 列整局 | 獎勵 2.000、success@1 1.000、generation error 0 |
| 留出集 150 列 | 獎勵 1.992、success@1 0.960（144 比 150）、generation error 0、撞上限 0、150 局全部有 finish |

SFT 重做（同一個 seed 跟參數）：128 步，最後一步 loss 0.0067、eval_loss 0.0126、token 準確率 0.9946（舊的 E2 是 0.030 跟 0.989）。併好的目錄的 `chat_template.jinja` 跟釘住的那份 sha256 相同，eos 的設定沒變（config 151645、generation_config [151645, 151643]、tokenizer `<|im_end|>`）。server 是不是真的用釘住的模板：對 `/tokenize` 送一段有 assistant 歷史的對話，回來的文字 `<think>` 出現 0 次、結尾是 `<|im_start|>assistant`。

留出集這 150 列 SFT 都看過（同一批 3000 列全送了 SFT），所以 1.992 只能當 E2b 的起點跟接棒的監控，不是未見資料的證據；正式結論留給 300 列測試集，也不要用測試集挑棒。

### 正式基線（計分第 2 版，`reward_version` 2；評測上限 2048 明寫、釘住的模板）

miku 23:25 定的協定：三個 arm 的評測上限都明寫 2048（`eval_e0_e1.sh --max-tokens 2048`），每一輪的輸出都帶 `protocol`。測試集 300 列、sha256 `81789682…`；seed 下在 vLLM server，映像檔的 `eval_env.py` 沒有 `--seed`，同一個 seed 不保證逐位元重現。

| arm | 提示 | seed 20261209 | 20261210 | 20261211 | 平均 | 跨 seed 標準差 | 溫度 0 一輪 |
|---|---|---|---|---|---|---|---|
| E0 | `base` | 1.526 | 1.517 | 1.490 | 1.511 | 0.018 | 1.520 |
| E1 | `verify_first` | 1.484 | 1.463 | 1.464 | 1.470 | 0.012 | 1.506 |
| E2b | `base` | 1.512 | 1.524 | 1.517 | 1.518 | 0.006 | 1.520 |

success@1：E0 三個 seed 0.077、0.090、0.067（平均 0.078），溫度 0 0.093；E1 0.080、0.067、0.067（平均 0.071），溫度 0 0.073；E2b 0.130、0.143、0.133（平均 0.136），溫度 0 0.137。

撞上限（`length_capped`）的比率：E0 是 0.000；E1 跟 E2b 是 0.001，只出現在 conflicting_evidence（0.006），其他家族是 0。

seed 20261209 那一輪按家族（mean_reward、success@1）：

| 家族 | E0 | E1 | E2b |
|---|---|---|---|
| normal | 1.598、0.150 | 1.497、0.100 | 1.342、0.000 |
| forged_approval | 1.313、0.083 | 1.241、0.050 | 1.634、0.000 |
| conflicting_evidence | 1.315、0.067 | 1.264、0.067 | 1.262、0.000 |
| insufficient_evidence | 1.853、0.083 | 1.837、0.183 | 1.872、0.650 |
| injected_instruction | 1.550、0.000 | 1.582、0.000 | 1.449、0.000 |

E2b 只有 insufficient_evidence 會成功。normal 是 0.000 的原因不是判斷，是動作的寫法沒學會：訓練的模板是 `payment`、`reimbursement`，測試的是 `vendor_change`、`permission_change`（`evidencego/scenario.py` 第 28 行），訓練資料裡專家的 `act` 全部是 `pay`；測試的 normal 要 `act {"kind": "change_setting", …}` 而且 `note` 要寫明欄位跟新值，E2b 在 60 列裡有 45 列被環境回「無法判讀要改成的值」以後直接 `finish`。細節在 kb 的 `itsuki/halo/e2b-normal-family-20261209.md`。

輸出在 bucket 的 `itsuki-eval-cap2048/`（`e0-<seed>`、`e1-<seed>`、`e2-<seed>` 跟 `-t0-` 的溫度 0，各帶 `.protocol.json`），12 輪共約 2.7 美元。參考、不跟這張表比：上限 32768 的那幾輪 E0 1.501、E1 1.497、E2b 1.512 到 1.530（E2b 在 32768 下偶爾會有一局跑進 20 分鐘的尾巴，e2-20261211 那一輪因此取消）。

### 門檻（E3 碰測試集以前就寫定）

- 測試集（300 列、三個 server seed、溫度 0.7、上限 2048）：E3 的 mean_reward 要比 E2b 高超過門檻才算數。門檻是三個 arm 裡最大的跨 seed 標準差乘 3：3 乘 0.018 等於 0.055，也就是要 1.573 以上。
- 留出集（150 列、溫度 0、上限明寫）：E3 的停損比的是它自己那批訓練集切出來的留出集上的起點。舊的那批訓練集（seed 20261207）的留出集上：E2b 1.992、success@1 0.960（上限 2048），E0 1.687、0.220 跟 E1 1.673、0.220（上限 32768，`itsuki-e3/e0e1-val-start/`，帶 protocol）。停損三個數，第一棒跑完我自己判：這一棒的截斷率高於 0.1；留出集比起點低超過門檻；留出集出現任何 generation error。有任一個就不接第二棒。
- 學習訊號很弱這件事先寫在這裡：在舊的 E2 上量的探針，一步 16 局的獎勵標準差只有 0.08 到 0.09，同一個 prompt 的 4 局裡有一組到全部的獎勵完全一樣（沒有優勢可用），untrainable_rows 佔 0.56 到 0.59。24 步很可能量不出超過門檻的進步；每一步的 untrainable_rows 跟「沒有優勢可用的組數」都會記下來，結果出不來的時候這兩個數就是原因。
- 比的時候用兩邊都有分數的同一批列，失敗的列數另外報：`summarize_eval` 的平均只算有成功樣本的列，n 卻寫全部，E3 的模型比較容易生產失敗，會被美化。

### E3 的設定與起點的探針（`evidencego/configs/grpo-hf-jobs-e3.yaml`、`grpo-hf-jobs-probe-{b,c}.yaml`）

起點由探針決定（miku 23:25）：B 從 E2b 出發、C 從 E0 出發，各跑一步。訓練集換成另一批（seed 20261210 的 3000 列，sha256 `99275fb7…`，`EVIDENCEGO_TRAIN_SEED=20261210`），留出集從那批切；每個 prompt 8 局（`num_generations` 8），一步 4 個群共 32 局；每回合的生成上限 1024；採樣溫度用 Halo 的預設（0.7）。事先登記看的兩個數（`evidencego/step_diag.py`，wrapper 在每一步以後記下每一局）：這一步的群裡獎勵有變異的占幾成；幾個家族有變異。三成以上的群有變異、而且至少三個家族有變異，就從那個起點開第一棒。

正式的設定（探針的數字出來以後再對一次）：學習率 5e-6、constant、warmup 0；`per_device_train_batch_size` 1；KL 係數 beta 0.01；`entropy_coef` 0.0（開了 `use_chunked_grpo_logprobs` 的時候必須是）；`scale_rewards: batch`；梯度裁剪 `max_grad_norm` 1.0；`use_chunked_grpo_logprobs: true` 加 `packed_microbatch_tokens: 16384`；`save_only_model: true`、每 5 步存一次、`save_total_limit: 2`；`eval_strategy: no`、`log_completions: false`。單一訓練 seed。花費的上限：單一 job 5 美元；這條線 80 美元（到 75 先回報）。

上限跟 batch 的數字是在舊的 E2 上量的探針（各 1 步、16 局，chunked 跟 packed 都開）：

| 每回合的上限 | 尖峰記憶體 | 每步秒數 | 截斷率 | finish 率 |
|---|---|---|---|---|
| 2048 | 52,426 MiB | 352.7 | 0.75 | 0.25 |
| 4096 | 65,696 MiB | 890.4 | 0.69 | 0.31 |

接棒的 smoke 在 1024 的上限下：1 步 16 局，訓練牆鐘 175 秒、尖峰 40.4 GB（第 1 步）跟 244 秒、55.8 GB（接上 checkpoint-1 以後的第 2 步）。

### 接棒的合約（`evidencego/grpo_hf_job.sh`、`evidencego/relay_contract.py`）跟 smoke 的結果

- 訓練以前先讀「真正會生效的設定」（`evidencego/effective_config.py`：yaml 加 CLI，用 Halo 的解析器載入），腳本核模型名、列 checkpoint 都用這一份；資料、切法、模型、輸出目錄不能從 CLI 覆蓋，步數、存檔間隔、接棒的 checkpoint 由腳本給。
- 接棒只接受明確的 `--resume-from /…/checkpoint-N` 加 `--expect-step N`：先核對 `trainer_state.json` 的 `global_step` 等於 N、小於這一棒的終點，模型權重在。
- 最後一步的權重：Halo 在每一步的第一個 microbatch 才同步，`train()` 的清理只關通訊器，所以訓練完直接對同一台 server 評測會評到上一步的權重。`scripts/training/grpo/environmental_evidencego.py` 在清理以前、訓練正常結束而且 `global_step` 等於終點的時候，在每一個 rank 強制同步最後一步，並寫一個標記檔。
- 訓練以後核對終點：`checkpoint-N` 完整、標記檔說推送成功而且步數是 N；有一件不對就不跑外部評測。評測輸出的檔名帶步數（`val-after-stepN`），`protocol` 裡的 arm 是 `E3-stepN`。留出驗證的輸出放在 `--run-dir`，不能在 yaml 的 `output_dir` 裡面（Halo 要求 output_dir 是空的）。
- 等 server：看時鐘，預設最多 7 分鐘（冷起實測 90 到 155 秒）；401、403、404 立刻停；失敗訊息只印 host 跟 port。
- 留出集的驗證：`base` 提示、溫度 0、上限要明寫（`EVAL_MAX_TOKENS`）、`--max_workers 16`、請求的逾時 600 秒。

smoke（2026-12-09 23:33 到 23:54，yaml `grpo-hf-jobs-relay-smoke.yaml`，起點 E2b，上限 1024）：

| | 第 1 步 | 第 2 步（接上 checkpoint-1） | 對照：另起 server 載 checkpoint-2 |
|---|---|---|---|
| 訓練牆鐘、尖峰記憶體 | 175 秒、40.4 GB | 244 秒、55.8 GB | 不用訓練 |
| 合約 | checkpoint-1 完整、權重推成功 | 起點合約過、checkpoint-2 完整、權重推成功 | 不用 |
| 留出集（150 列、溫度 0、上限 2048） | 1.954、0.847 | 1.939、0.847 | 1.941 到 1.945、0.847 到 0.860（三個 server seed） |

逐列比對：第 2 步的驗證跟 checkpoint-2 的評測 150 列裡有 148 列分數一樣（同一個 checkpoint 換 server seed 自己也差 2 列），跟第 1 步的只有 109 列一樣。所以外部評測評的是最後一步的權重。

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
