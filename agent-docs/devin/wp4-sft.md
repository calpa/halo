# Devin WP4：EvidenceGo SFT 在 Hugging Face Jobs

這一份是 `devin/wp4-sft` 的操作手冊。實際跑過的 job、秒數、loss 跟花費在 [wp4-sft-report.md](wp4-sft-report.md)。

## 原始碼封包

Job 不跑 checkout 以外的檔案。把 EvidenceGo 的套件、測試、情境資料跟兩個 Halo wrapper 打成 `evidencego-src.tar.gz`，上傳到私有的 dataset repo `calpaliu/halo-src-devin`：

- `evidencego/`
- `evidencego_tests/`
- `evidencego_data/`
- `scripts/training/grpo/environmental_evidencego.py`
- `scripts/environments/inference/eval_evidencego.py`

repo 必須先建好而且是私有，再上傳：

```bash
hf repos create calpaliu/halo-src-devin --repo-type dataset --private
hf upload calpaliu/halo-src-devin /tmp/halo-src-devin.tar.gz evidencego-src.tar.gz --repo-type dataset
```

上傳後用沒有 token 的請求檢查：`https://huggingface.co/api/datasets/calpaliu/halo-src-devin` 要回 401。

## Job 的共同形狀

每個 job 都用公開映像檔 `public.ecr.aws/whitecircle/halo:hopper-1.3.0`，掛原始碼唯讀、掛私有的 bucket `calpaliu/halo-runs` 到 `/outputs`：

```bash
-v hf://datasets/calpaliu/halo-src-devin:/src:ro
-v hf://buckets/calpaliu/halo-runs:/outputs
```

容器裡先解開原始碼，再從 `/workspace` 執行：

```bash
tar -xzf /src/evidencego-src.tar.gz -C /workspace
cd /workspace
```

`evidencego/sft_run.sh` 做兩層事：`data` 只產生資料；`train` 先產生同一份資料，再呼叫 `halo launch sft evidencego/configs/sft-lora.yaml`。兩者產生的是：

- `/tmp/evidencego-sft/train.jsonl`：3000 列，seed 20261207
- `/tmp/evidencego-sft/sft.jsonl`：3000 列，seed 20261207，`max_length` 4096

設 `EVIDENCEGO_SFT_ARTIFACT_DIR` 時，腳本把 `train.jsonl`、`sft.jsonl`、`sft-stats.json` 跟 `sha256sums.txt` 複製到那個目錄。

## 資料 job

CPU 就夠：

```bash
hf jobs run --detach \
  --name devin-wp4-sft-data \
  --flavor cpu-basic \
  --timeout 10m \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e EVIDENCEGO_SFT_ARTIFACT_DIR=/outputs/devin-sft/data \
  -v hf://datasets/calpaliu/halo-src-devin:/src:ro \
  -v hf://buckets/calpaliu/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -c 'set -euo pipefail; tar -xzf /src/evidencego-src.tar.gz -C /workspace; cd /workspace; bash evidencego/sft_run.sh data'
```

## 5 步 smoke

`dataset` 是 list 欄位，不能用 `--dataset=...` 覆蓋；路徑寫在 `evidencego/configs/sft-lora.yaml`。smoke 覆蓋的是 scalar 欄位：

```bash
hf jobs run --detach \
  --name devin-wp4-sft-smoke \
  --flavor h200 \
  --timeout 20m \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/tmp/hf \
  -v hf://datasets/calpaliu/halo-src-devin:/src:ro \
  -v hf://buckets/calpaliu/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -c 'set -euo pipefail; tar -xzf /src/evidencego-src.tar.gz -C /workspace; cd /workspace; bash evidencego/sft_run.sh train --output_dir=/outputs/devin-sft/smoke --max_steps=5 --save_strategy=no --report_to=none'
```

## 正式跑

`evidencego/configs/sft-lora.yaml` 是 1 epoch，`save_strategy: epoch` 會在最後寫 checkpoint。run 目錄要放在 `/outputs/devin-sft/` 底下：

```bash
hf jobs run --detach \
  --name devin-wp4-sft-full \
  --flavor h200 \
  --timeout 30m \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/tmp/hf \
  -v hf://datasets/calpaliu/halo-src-devin:/src:ro \
  -v hf://buckets/calpaliu/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -c 'set -euo pipefail; tar -xzf /src/evidencego-src.tar.gz -C /workspace; cd /workspace; bash evidencego/sft_run.sh train --output_dir=/outputs/devin-sft/e2-qwen3-4b-lora-20261209 --report_to=none'
```

## 查看跟停止

```bash
hf jobs list -a
hf jobs logs <job-id>
hf jobs inspect <job-id>
hf jobs cancel <job-id>
```

映像檔內建 `halo launch`。不要用 `uvx whitehalo launch`：在 job 裡它會去找 Docker。
