# 評審環境的計時（20261210，提交的 eval_command 在 hopper-1.3.0 的映像檔裡）

每一支都是在 Hugging Face Jobs 上、`public.ecr.aws/whitecircle/halo:hopper-1.3.0` 的映像檔、`git archive HEAD` 整個 repo 的 tarball，跑真的 `evidencego/eval_in_hopper.sh`。溫度 0、300 列（留出集 150 列跑兩遍，第二份的 id 加後綴）。牆鐘是提交的預設 1320 秒，只有 E0 在 H200 那一支當時腳本還把牆鐘覆寫成 1440 秒。

| 程式的 sha | job | GPU | 模型 | 整支的秒數 | 列數 | Halo 總獎勵、success@1 | attention | 同時幾列 | KV 尖峰 | torch 配置、保留的尖峰 | 就緒 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `4ecf49f5` | `smoke-hub-e2b-4ecf49f5` | H200 | E2b，從 Hub 用 repo 名稱載 | 585 | 300 列都在、都跑完 | 1.9929、0.9333 | flash_attention_2 | 68 | 26.9 GB | 40.8 GB、84.7 GB | 21 秒 |
| `4ecf49f5` | `wall-short-4ecf49f5` | H200 | E2b，從 bucket 的路徑載 | 154（牆鐘 150 秒的短測） | 150 列計畫、42 列跑完、108 列被牆鐘停下 | 照 WP15b 算 | flash_attention_2 | 68 | | | 39 秒 |
| `4ecf49f5` | `timing-e2b-4ecf49f5-rtx` | RTX PRO 6000 Blackwell | E2b，從 bucket 的路徑載 | 653 | 300 列都在、都跑完 | 1.9947、0.9367 | sdpa | 46 | 18.3 GB | 30.4 GB、41.8 GB | 42 秒 |
| `70bedec9` | `judge-rehearsal-final` | H200 | E2b，從 bucket 的路徑載 | 591 | 300 列都在、都跑完 | 1.9929、0.9333 | flash_attention_2 | 68 | 26.8 GB | 40.7 GB、63.6 GB | |
| `70bedec9` | `judge-timing-final-rtx` | RTX PRO 6000 Blackwell | E2b，從 bucket 的路徑載 | 666 | 300 列都在、都跑完 | 1.996、0.943 | sdpa | 46 | 18.2 GB | 30.2 GB、45.9 GB | 51 秒 |
| `d90d03bebc` | `judge-timing-e2b-h200` | H200 | E2b | 605 | 300 列 | 1.993、0.933 | flash_attention_2 | 64 | 26.7 GB | 40.6 GB、64.7 GB | |
| `d90d03bebc` | `judge-timing-e2b-rtx` | RTX PRO 6000 Blackwell | E2b | 639 | 300 列 | 1.997、0.940 | sdpa | 46 | 18.0 GB | 29.9 GB、45.9 GB | |
| 當時的 sha | `judge-timing-h200` | H200 | E0 | 1446（牆鐘 1440 秒） | 294 列跑完、6 列被牆鐘停下 | 1.6151、0.1433（沒跑完的 6 列當時算 0；照 WP15b 算 0.5 是 1.625） | flash_attention_2 | 68 | 34.0 GB | 47.1 GB、110.7 GB | |

- vLLM 對同一批 300 列（溫度 0）是 1.9937、0.9267。
- E0 寫得長（每局 502 個產生的 token，E2b 是 346），所以在 H200 上 22 分鐘跑不完；提交的模型是 E2b，E0 那一支只是參考。
- 「就緒」是 `eval_in_hopper.sh` 從啟動到伺服器的 `/v1/models` 回得動，含模型的下載跟載入。煙霧測試那一支的模型是從 Hub 下載的（repo 當時還是私有的，job 帶 token；載到的 revision 是 `c18f58a84c36c45b1d9c121e9b42279f90c40732`）。
- `flash_attention_2` 在 RTX PRO 6000（Blackwell）沒有 kernel，伺服器依序試到 sdpa；這是預期的退路，不是錯。
- 事先登記的餘量目標：H200 8 分鐘、rtx-pro-6000 16 分鐘。E2b 在 RTX PRO 6000 有過（653 秒）；在 H200 沒過（585 到 605 秒）。
- stdout 的第一行（`4ecf49f5`，煙霧測試那一支）：`量的是 模型 calpaliu/evidencego-e2b-qwen3-4b（revision c18f58a84c36c45b1d9c121e9b42279f90c40732）、溫度 0（貪心，沒有取樣的種子）：300 列全部跑完`。

## H200 的完整排練（`70bedec9`，job `judge-rehearsal-final`，`6b19fd57521aa6716e059afd`）

- 牆鐘短測（150 秒、留出集 150 列）：退出 0、153 秒；stdout 第一行「107 列沒跑完，原因是牆鐘（滿 150 秒就不再生），這些列照 WP15b 算（獎勵 0.5、成功 False）」；三個檔的 sha256 是 `1020f2f6`、`7ac367aa`、`f7625cec`；attention flash_attention_2。
- 10 列逐回合比（溫度 0，對 vLLM 的參考軌跡）：flash_attention_2 下 7 列每一回合都相同、9 列結果相同（不同的是 `ego-f1-train0555`、`ego-f4-train0127`、`ego-f3-train0339`）；sdpa 下 6 列相同、9 列結果相同（多一個 `ego-f5-train0512`）。第一個分岔都在內文，不在工具呼叫。
- 300 列計時：591 秒、300 列都在都跑完、1.9929 跟 0.9333（vLLM 1.9937 跟 0.9267；成功與否逐列相同的占 0.98，事先登記的那條有過）。只有 H200 的 480 秒目標沒過。
