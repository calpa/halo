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
  halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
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
| evidencego-pytest | 6b18d52c126924c4c852216c | 5 failed、44 passed：`EvidenceGoEnvironment._episode` 跟 Halo 基底的同名方法撞名 | 24 | 0.03 美元 |
| evidencego-pytest-2 | 6b18d5da126924c4c85122b8 | 改名成 `_evidencego_episode` 以後 49 passed in 13.50s | 30 | 0.04 美元 |

到這裡總共 256 秒、0.36 美元。

放原始碼的 dataset repo 一開始被 `hf upload` 自動建成公開的，35 秒以後才改成私有。以後先 `hf repos create <repo> --repo-type dataset --private`，確認成功再上傳；前一個指令失敗就停，不要接著做下一步。

## 之後的順序（交接文件的第 3 點）

3. 基線 E0、E1：vLLM server 加 `--enable-auto-tool-choice --tool-call-parser hermes`，跑 `scripts/environments/inference/eval_evidencego.py`，各 3 個 seed。
4. SFT 正式跑（`evidencego/configs/sft-lora.yaml`，資料用 `python -m evidencego.expert_to_sft` 產生），E2。
5. GRPO（network group 兩個工作），E3。

## 還缺的

- White Circle 後台的 `environment_id`：站長給；來之前不接 `whitecircle` 的 term。
