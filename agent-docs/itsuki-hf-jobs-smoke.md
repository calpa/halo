# itsuki：Hugging Face Jobs 的第一包（smoke）

狀態：2026-12-09 準備好，還沒有送出任何 job（花費 0 美元）。等兩件事：站長親口說開始；token 加上 Jobs 權限（加好以前 `GET /api/jobs` 回 401）。

## 規則

- 每一個 GPU 工作先 smoke；單次上限 5 美元；總上限等站長說。
- 一律帶 `--timeout`：job 預設 30 分鐘就會被停掉。
- 回 401、403 或要信用卡就停，先回報。
- 不設 `final_review: true`、不推公開 fork、不公開 Hugging Face 的 repo。

## 價格（官方文件，2026-12-09 抓）

| 硬體 | 每小時 |
|---|---|
| H200 一張 | 5 美元 |
| H200 兩張、四張、八張 | 10、20、40 美元 |
| RTX PRO 6000 一張（96 GB） | 2.75 美元 |

以分鐘計費，job 停了計費就停。

## 第一個 job：官方的 Qwen3-4B LoRA 範例，5 步

H200 一張、上限 20 分鐘，最貴約 1.67 美元。不推到 hub、不連 W&B。

```bash
export HF_TOKEN="$(cat ~/.cache/huggingface/token)"

# 只看 job 的規格，不送出、不花錢
hf jobs run --dry-run \
  --name halo-sft-smoke \
  --flavor h200 \
  --timeout 20m \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  uvx whitehalo==1.3.0 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --output_dir=/outputs/qwen3-4b-lora-smoke \
    --max_steps=5 --save_strategy=no --report_to=none

# 站長說開始、而且 token 有 Jobs 權限以後，把 --dry-run 換成 --detach
```

送出之後：

```bash
hf jobs list
hf jobs logs <job id>
```

跑完把 job 的 id、狀態、實際的分鐘數回給優香（`hc send calpas-mac-mini/t1c`），再往下一步走。

## 之後的順序（交接文件的第 3 點）

1. 在 job 裡跑 `pytest -q evidencego_tests`，對真的 Halo。
2. 官方的 SFT smoke（就是上面這一個的完整版）。
3. 基線 E0、E1：vLLM server 加 `--enable-auto-tool-choice --tool-call-parser hermes`，各 3 個 seed。
4. SFT 正式跑（`evidencego/configs/sft-lora.yaml`），E2。
5. GRPO（network group 兩個工作），E3。

## 還缺的

- token `lexsi-eval-v2` 的 Jobs 權限：站長到 `huggingface.co/settings/tokens` 加。
- White Circle 後台的 `environment_id`：站長給；來之前不接 `whitecircle` 的 term。
