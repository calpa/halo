# 煙霧測試：從 Hub 用 repo 名稱載 E2b，完整一輪（20261210，提交前最後一個 sha）

評審走的那條路：模型是 manifest 的 `finetune.checkpoint`，從 Hub 下載、載入、評測，牆鐘用提交的預設 1320 秒。

| | |
|---|---|
| job | `smoke-hub-e2b-4ecf49f5`（H200），sha `4ecf49f5`，`git archive` 整個 repo 的 tarball |
| 指令 | `EVAL_MODEL=calpaliu/evidencego-e2b-qwen3-4b EVAL_ARM=E2b bash /workspace/evidencego/judge_timing.sh`（裡面跑真的 `evidencego/eval_in_hopper.sh`） |
| repo 那時還是私有的 | job 帶 `HF_TOKEN`；評審那一輪是匿名的，公開以後要用匿名的方式再對一次 |
| 退出碼 | 0 |
| 整支的秒數 | 585 秒（含從 Hub 下載 8 GB、載入、評測），牆鐘 1320 秒 |
| 指令啟動到伺服器就緒 | **21 秒**（`eval_in_hopper.sh` 從啟動到 `/v1/models` 回得動，含下載跟載入；資料評測開始以後才產生，不算在裡面） |
| stdout 第一行 | `量的是 模型 calpaliu/evidencego-e2b-qwen3-4b（revision c18f58a84c36c45b1d9c121e9b42279f90c40732）、溫度 0（貪心，沒有取樣的種子）：300 列全部跑完` |
| 列數 | 300 列計畫、300 列都在、300 列跑完、0 列被牆鐘停下 |
| 結果 | Halo 總獎勵 1.9929、success@1 0.9333（vLLM 對同一批列是 1.9937 跟 0.9267） |
| 伺服器 | attention `flash_attention_2`；同時 68 列（一批 34、兩批）；KV 尖峰 26.9 GB；torch 配置峰值 40.8 GB、保留峰值 84.7 GB |
| 軌跡 | 平均 5.76 回合、5.76 次工具呼叫、每局 346 個產生的 token、撞上限 0% |
| 載到的 revision | `c18f58a84c36c45b1d9c121e9b42279f90c40732`，就是上傳以後模型 repo 的 revision（兩張卡補連結會多一筆 commit，那時要再記一次） |

同一個 sha 的另外兩支：

- `wall-short-4ecf49f5`（H200，150 秒的牆鐘、留出集 150 列）：退出 0、154 秒；stdout 第一行「量的是 模型 /outputs/itsuki-e3/e2b-qwen3-4b-merged-20261209（沒有 revision：本機路徑，或伺服器沒有寫）、溫度 0（貪心，沒有取樣的種子）：108 列沒跑完，原因是牆鐘（滿 150 秒就不再生），這些列照 WP15b 算（獎勵 0.5、成功 False）」；輸出目錄 `/tmp/judge-runs/run-20261210-123712-GazMZp`（repo 以外）；三個檔的 sha256 是 `1020f2f6`、`7ac367aa`、`f7625cec`；伺服器就緒等了 39 秒。
- `timing-e2b-4ecf49f5-rtx`（RTX PRO 6000 Blackwell，預設牆鐘 1320 秒）：退出 0、653 秒；300 列都在、都跑完；Halo 總獎勵 1.9947、success@1 0.9367；attention 是 sdpa（`flash_attention_2` 在這張卡上沒有 kernel，退路真的觸發）；同時 46 列（一批 23、兩批）；KV 尖峰 18.3 GB；torch 配置峰值 30.4 GB、保留峰值 41.8 GB；就緒等了 42 秒；stdout 第一行「量的是 模型 /outputs/itsuki-e3/e2b-qwen3-4b-merged-20261209（沒有 revision：本機路徑，或伺服器沒有寫）、溫度 0（貪心，沒有取樣的種子）：300 列全部跑完」。

三支合計約 1.52 美元（H200 585 秒 0.81、H200 154 秒 0.21、RTX 653 秒 0.50）。全部的計時（含之前的 sha 跟 E0 那兩支）整理在 `judge-timing-20261210.md`，同一份要放進 repo 的 `agent-docs/eval-results/`。
