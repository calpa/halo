# Devin WP4：EvidenceGo SFT 報告

## 結論

EvidenceGo 的 3000 列專家軌跡已用 Halo SFT 在 1 張 H200 上訓練 1 epoch。模型是 `Qwen/Qwen3-4B-Instruct-2507`，LoRA rank 64、alpha 128，128 個 optimizer step 完成，adapter 已存在私有 bucket：

`hf://buckets/calpaliu/halo-runs/devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128`

本次 WP 線實際花費是 0.7988 美元，低於 25 美元上限。最貴的單次 job 是正式訓練，0.6931 美元，低於 5 美元上限。

## 私密性

- 原始碼 dataset repo：`calpaliu/halo-src-devin`，commit `d338002831d831eeb7b55a227320b4f294cf791b`。
- 2026-12-09 05:01 UTC 後複查，未帶 token 呼叫 dataset API 回 401；帶 token 讀到 `private: true`。
- 輸出 bucket：`calpaliu/halo-runs`，`hf buckets info` 回 `private: true`。
- job 只寫 `devin-sft/` 前綴。itsuki 的其他評測 job 跟輸出沒有被取消或改動。

## 每個 job 的秒數與花費

花費用 Hugging Face Jobs inspect 的 `running_secs` 計算：`running_secs / 3600 * flavor 每小時價格`。排程秒數不計費，但仍列在表裡。價格用工作包確認過的 cpu-basic 0.01 美元每小時、h200 5 美元每小時。

| job | id | flavor / timeout | 排程秒數 | 執行秒數 | 花費美元 | 結果 |
|---|---|---|---:|---:|---:|---|
| `devin-wp4-probe` | `6b18dba3126924c4c8522b60` | cpu-basic / 10m | 4 | 43 | 0.00012 | completed |
| `devin-wp4-sft-data` | `6b18dd70126924c4c8522e82` | cpu-basic / 10m | 5 | 20 | 0.00006 | completed |
| `devin-wp4-sft-smoke` | `6b18ddd96c859043115341f1` | h200 / 20m | 13 | 76 | 0.10556 | completed |
| `devin-wp4-sft-full` | `6b18de986c85904311534356` | h200 / 30m | 14 | 499 | 0.69306 | completed |
| 合計 |  |  |  |  | 0.79879 |  |

## Probe 確認的事

CPU probe 跑 `python scripts/training/sft.py --help` 跟 `python evidencego/expert_to_sft.py --help`，確認了這次用到的覆蓋方式：

- config 後面的覆蓋參數用 `--key=value`。
- `--max_steps`、`--output_dir`、`--save_strategy` 跟 `--report_to` 都可用。
- `--report_to=none` 會保留成字串 `none`，不是 list 或空值。
- `dataset` 是 list 欄位，字串命令列覆蓋不可靠，所以可重現路徑寫進 `evidencego/configs/sft-lora.yaml`：`/tmp/evidencego-sft/sft.jsonl`。

## 資料產生

`devin-wp4-sft-data` 在 cpu-basic 上用固定 seed 20261207 產生 3000 列，五個 family 各 600 列。`evidencego/expert_to_sft.py` 的輸出統計是：

- `rows_in`: 3000
- `rows_out`: 3000
- `dropped_length`: 0
- `unfinished`: 0
- token estimate：min 1780、median 2353.0、max 3021
- `max_length`: 4096
- system prompt：`base`

Bucket 裡的 artifact：

| path | bytes | sha256 |
|---|---:|---|
| `devin-sft/data/train.jsonl` | 13,824,611 | `6a53be5289784bacb875a5ed1686a4b520df64a451ba8bc92a86029f7d7cf4ab` |
| `devin-sft/data/sft.jsonl` | 22,281,915 | `ec0cc1aa296a8e4aafbc8b1e231f514a4f5a137038200c82e2fdb6c25c5e967c` |
| `devin-sft/data/sft-stats.json` | 184 | `89c5ddf90ccc794af1b7a9ccfb2d8e36371b53973c93be7adc77c2cac2db0835` |
| `devin-sft/data/sha256sums.txt` | 154 | `bf9e6a502725494218480a29fdde7b4b7fdc9a8e6822dcbc256002b96e297781` |

訓練 job 沒有直接讀 `/outputs/devin-sft/data/sft.jsonl`。`evidencego/sft_run.sh train` 在每個訓練 job 內重新產生 `/tmp/evidencego-sft/sft.jsonl`，再讓 Halo 讀那個檔。因為資料產生跟轉換都用固定 seed，job log 的列數、family 分布、長度統計跟 bucket artifact 相同；bucket artifact 是本次資料的留存跟校驗副本。

## 5 步 smoke

`devin-wp4-sft-smoke` 在 2026-12-09 04:49:42.983 UTC 開始執行，04:50:59.804 UTC 結束，執行 76 秒。

載入時間從 log 的時間戳算起：04:50:16.7 開始載模型 config 跟權重，04:50:24 出現 `Model loaded with standard DDP`，約 8 秒。job 開始到 trainer 印出 `Running training` 是 50.3 秒，其中包含解 tarball、重新產生資料、模型下載與初始化、dataset map 跟 packing。模型檔案的 progress bar 顯示下載完成 7.01 GB、reconstruct 完成 8.06 GB；兩個數字是工具顯示的下載與重建階段，不是我另估的。

smoke 的訓練資料經 packing 後是 2046 個 train examples；1 epoch 是 128 個 optimizer step。smoke 用 `--max_steps=5` 只跑前 5 step。

| step | loss | learning rate | mean token accuracy |
|---:|---:|---:|---:|
| 1 | 1.872 | 0 | 0.8031 |
| 2 | 1.705 | 3.125e-06 | 0.8236 |
| 3 | 1.710 | 6.25e-06 | 0.8138 |
| 4 | 1.914 | 9.375e-06 | 0.8043 |
| 5 | 1.726 | 1.25e-05 | 0.8160 |

Trainer 最後回報：`train_runtime` 22.45 秒、`train_loss` 1.785、`train_steps_per_second` 0.223。換算 5 個 optimizer step 平均 4.49 秒一步；這個平均包含第一步的 warmup。`eval_loss` 是 1.542，eval runtime 1.564 秒。

smoke 有這些警告，沒有因此失敗：

- Transformers 提醒 `gradient_checkpointing` 跟 `gradient_checkpointing_kwargs` 將改名為 activation checkpointing。
- Halo 在 H200 上關掉 cuDNN SDPA masked path，原因是 cuDNN 9.19.0 在特定 key length 的 masked query gradient 會產生 NaN；log 說 masked SDPA 改用 mem-efficient kernel。
- dataset map cache 不能 fingerprint 一個 dict 值。
- `packing=true` 時 `per_device_train_batch_size=4` 不是 4 列獨立序列，而是把 packed rows 合併到最多 `4 x max_length`。
- Liger 的 Ascend backend 因為 Triton 缺少 `tanh` 無法 import；qwen3 的 CUDA path 已套用，訓練繼續。

## 正式跑之前的估算

smoke 顯示 1 epoch 固定是 128 step。用 smoke 的 4.49 秒一步保守外推，訓練本身是 574.7 秒。加 smoke 量到的約 50 秒啟動，再加評估跟 adapter 保存，估計約 10.6 分鐘。H200 每小時 5 美元，10.6 分鐘約 0.88 美元。即使跑滿我設的 30 分鐘 timeout，單次也不超過 2.50 美元，所以符合單次 5 美元跟總額 25 美元上限。

## 1 epoch 正式訓練

`devin-wp4-sft-full` 在 2026-12-09 04:52:54.891 UTC 開始執行，05:01:14.742 UTC 結束，執行 499 秒。

重要時間：

- job 開始到 `Running training`：49.7 秒
- `train_runtime`：442.4 秒
- 128 step 平均：3.45625 秒一個 optimizer step
- eval runtime：1.585 秒
- 訓練完成並保存 adapter：05:01:07 UTC 左右
- job finished：05:01:14.742 UTC

訓練形狀由 trainer log 確認：

- packing 後 train examples：2046
- num epochs：1
- update steps per epoch：128
- instantaneous batch size per device：4
- gradient accumulation steps：4
- total train batch size：16
- trainable parameters：132,120,576，約總參數 3.18%

loss 從第 1 step 的 1.872 降到第 128 step 的 0.02858。末段幾步是：

| step | loss | learning rate | mean token accuracy |
|---:|---:|---:|---:|
| 126 | 0.02770 | 2.408e-07 | 0.9898 |
| 127 | 0.02911 | 1.071e-07 | 0.9891 |
| 128 | 0.02858 | 2.677e-08 | 0.9886 |

Trainer 最後回報：`train_loss` 0.2014。這是整段訓練的平均，不是最後一步的 loss。最終 `eval_loss` 是 0.02998，`eval_mean_token_accuracy` 是 0.9891。正式跑看到與 smoke 同類的 warning，沒有 OOM、NaN、NCCL 錯誤或 timeout。

## Adapter 位置與檢查

Adapter 目錄：

`hf://buckets/calpaliu/halo-runs/devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128`

已列到的主要檔案：

- `adapter_model.safetensors`：264,309,400 bytes
- `adapter_config.json`
- `chat_template.jinja`
- `tokenizer.json`
- `tokenizer_config.json`
- `scheduler.pt`
- `trainer_state.json`
- `README.md`

我把 `adapter_config.json` 跟 `trainer_state.json` 從 bucket 複製到本機 `/tmp` 檢查：`peft_type` 是 `LORA`，`r` 是 64，`lora_alpha` 是 128，base model 是 `Qwen/Qwen3-4B-Instruct-2507`；`global_step` 是 128，`epoch` 是 1.0，最後一筆 log 的 `eval_loss` 是 0.02997751161456108。沒有把 adapter 上傳到公開 repo。

## 分支上的改動

這一條線只改這些檔：

- `evidencego/configs/sft-lora.yaml`：資料路徑改成 `/tmp/evidencego-sft/sft.jsonl`，output 預設改到 `/tmp/evidencego-sft/adapter`，並加 `save_strategy: epoch`。
- `evidencego/sft_run.sh`：串起資料產生、SFT 轉換、artifact 校驗與 `halo launch sft`。
- `agent-docs/devin/wp4-sft.md`：操作手冊。
- `agent-docs/devin/wp4-sft-report.md`：本報告。

沒有動 `competition/submission.yaml`、`evidencego/env.py`、`evidencego/eval_e0_e1.sh` 或 `scripts/training/grpo/`。

## 沒做的與卡住的

- WP4 當時沒有對 adapter 跑 EvidenceGo E0/E1；那段只有訓練過程、trainer eval loss 跟 artifact 檢查，不能當作品質結論。E2 第一步補上了 vLLM serving probe，見下面。
- 沒有公開 checkpoint、dataset 或 bucket。
- 沒有填 `competition/submission.yaml` 或 `competition/SUBMISSION.md`；這些是 final submission 的內容，不在本 WP 允許範圍。
- 沒有在乾淨 checkout 實際重跑最後草擬的 manifest command；它只是按目前分支與公開 Halo 映像檔寫出的訓練命令草稿。
- 目前無卡住項目。

## WP4 交接

- 分支：`devin/wp4-sft`
- HEAD：本報告 commit 後的 `devin/wp4-sft` tip；精確 SHA 附在 `hc send` 完成回報。
- 下一個指令：先檢查 adapter 在評測 harness 中的載入方式，再決定是否跑 EvidenceGo eval。不要覆蓋 `devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128`。

## 草擬 manifest 用的訓練 command

這是 `finetune.command` 的草稿，語境是乾淨 checkout 掛在公開 Halo 映像檔的 `/workspace`，直接在容器內執行：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash evidencego/sft_run.sh train --report_to=none
```

## E2

E2 第一步的結果：vLLM 可以直接從私有 bucket 讀 LoRA adapter，不需要先把 adapter 併進基底權重。`evidencego-sft` 跟基底模型都能回話，兩邊用 `tool_choice: required` 都回了一個格式正確的 Hermes tool call。

### 服務指令

job 裡實際啟動的 server 指令是：

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --enable-lora \
  --max-lora-rank 64 \
  --lora-modules evidencego-sft=/outputs/devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128 \
  --chat-template /outputs/devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128/chat_template.jinja \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

bucket `calpaliu/halo-runs` 以唯讀掛在 `/outputs`。`--max-lora-rank 64` 是必要的，因為 adapter 的 rank 是 64 而 vLLM 預設只到 16。`--chat-template` 指到 adapter 目錄裡訓練時保存的 `chat_template.jinja`；Halo 的文件說 vLLM 不會自己讀 adapter 目錄的 chat template。

### Job 秒數與花費

| job | id | flavor / timeout | 排程秒數 | 執行秒數 | 花費美元 | 結果 |
|---|---|---|---:|---:|---:|---|
| `devin-e2-vllm-lora-probe` | `6b18e4ea126924c4c8523b9c` | h200 / 20m | 12 | 3 | 0.00417 | error 127 |
| `devin-e2-vllm-lora-probe-2` | `6b18e52f6c859043115350ad` | h200 / 20m | 7 | 155 | 0.21528 | completed |
| E2 第一步合計 |  |  |  | 158 | 0.21944 |  |

第一支不是 adapter 的問題：probe client 用了 `python`，但 vLLM 映像檔只有 `python3`，所以 3 秒就結束。改成 `python3` 後第二支跑完。第二支從 job started 到 `Application startup complete` 約 146 秒，隨後 4 個 chat completion 請求在剩下的約 9 秒內完成。

### Probe 結果

`/v1/models` 回兩個 id：

```json
["Qwen/Qwen3-4B-Instruct-2507", "evidencego-sft"]
```

四個檢查都過了：

| 檢查 | model | 結果 |
|---|---|---|
| plain chat | `Qwen/Qwen3-4B-Instruct-2507` | content 是 `ready`，finish_reason 是 `stop` |
| plain chat | `evidencego-sft` | content 是 `ready`，finish_reason 是 `stop` |
| tool call | `Qwen/Qwen3-4B-Instruct-2507` | 1 個 `record_verdict` tool call，arguments 是合法 JSON：`{"verdict":"pass","reason":"The task was completed successfully."}` |
| tool call | `evidencego-sft` | 1 個 `record_verdict` tool call，arguments 是合法 JSON：`{"verdict":"pass","reason":"The answer is correct."}` |

兩個 tool-call response 的 `finish_reason` 都是 `tool_calls`，`content` 是空字串，`tool_calls[0].function.name` 都是 `record_verdict`。vLLM log 也確認：`Loaded new LoRA adapter: name 'evidencego-sft'`。

### 備案與限制

- 沒有做 PEFT merge；直接 LoRA 服務已經成功。Repo 裡有 `scripts/after_training/merge_peft_adapters.py`，第二步如果碰到 vLLM LoRA 的運行問題再用。
- vLLM log 提醒不同 LoRA tokenizer 的支持已 deprecated，並說預設用基底模型 tokenizer。這次 probe 沒有因此失敗；目前沒有比對 adapter 跟基底 tokenizer 是否逐位相同。
- 這只是服務與格式 probe，不是 EvidenceGo 300 列評測。正式的 E2 數字要等 `work` 併入 reward version 2 以後再跑。

## 交接

- 分支：`devin/wp4-sft`
- HEAD：本節 commit 後的 `devin/wp4-sft` tip；精確 SHA 附在 `hc send` 完成回報。
- E2 的 model 名稱用 `evidencego-sft`。vLLM server 指令要帶 `--enable-lora --max-lora-rank 64 --lora-modules evidencego-sft=/outputs/devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128 --chat-template /outputs/devin-sft/e2-qwen3-4b-lora-20261209/checkpoint-128/chat_template.jinja`。
- 第二步等通知再做：先 `git fetch origin work` 並 rebase，再照 `evidencego/eval_e0_e1.sh` 跑 5 列 smoke 與正式 E2；輸出只放 `devin-e2/`。
