# EvidenceGo 提交件盤點

這一份是 `ft-hf` 後訓練軌道的交付清單，盤點基準是 20261209 歷史改寫後 `origin/work` 的 `78739842`（工作包開工時 brief 寫 `3d8a8c38`；fetch 後先到 `64efa075`，收尾前又前進兩支）。`competition/submission.yaml` 目前只有 track、base commit 跟 model 填好；它不是可提交狀態。20261209 的進度：reward v2 已併入；itsuki 已用 v2 在 Hugging Face Jobs 重跑 E0/E1 三個 seed 與一輪溫度 0；測試集不在 git，正式來源是私有 Hugging Face dataset 固定 revision。E2、E3 與正式成對評測還沒完成，所有最終模型分數仍要等評測。

擁有者欄用這幾個名字：itsuki 負責 Hugging Face Jobs 與 GPU 執行，沙盒負責人負責 `evidencego/`、資料與評測接口，優香負責規則與驗收，Devin 負責文件與倉庫檢查，站長做公開、發文、最終送出與規則裁量。這是分工建議，不是已經取得本人同意的派工。

## 先記住的規則

- manifest 不能加、改、刪欄位；`extra` 以外不能有自己的 key，值的型別要跟範本一樣。出處：`AGENTS.md` 第 73–75 行、`competition/submission.yaml` 第 13–15 行。
- 後訓練軌道填第 1 到 3、5、7 節；第 4 節是 optimization 用，留成範本。出處：`competition/submission.yaml` 第 5–7 行、`AGENTS.md` 第 77 行。
- `result` 的每個數字都要指得到實際 run；base 跟訓練後在同一個 job、用同一份資料、成對使用相同的三個 eval seeds，至少各 3 次。`result.seed` 記訓練 seed；評測的三組 seeds 另記在 `conditions` 與 logs。缺就空著，不能估、不能往有利方向四捨五入。出處：`AGENTS.md` 第 78–79 行、`competition/submission.yaml` 第 66–77、108 行。
- `run.hardware` 只能填 `H100`、`H200`、`B200`、`B300` 或 `RTX 6000 PRO`。出處：`AGENTS.md` 第 80 行、`competition/submission.yaml` 第 60 行。
- 訓練資料不能跟評測資料重疊；評審會查完全跟近似重複、用新題目測、也查一般能力有沒有退步。出處：`AGENTS.md` 第 138 行、`README.md` 第 131 行。
- 單檔超過 10 MB 不會被 App 複製；提交改動連 history 合計要小於 100 MB；checkpoint 跟 dataset 用連結，不進 git。這句沒有小檔例外：資料集即使低於 10 MB，也不該用 git 交付。出處：`AGENTS.md` 第 104 行、`README.md` 第 257 行。
- writeup 是公開文章，放在 Hugging Face Space 或 Lovable，不用登入就能讀；內容包括做了什麼、為什麼、方法、前後結果、重現方法、第三方模型與資料版本、`Team lead: @handle`、`Platforms used`。出處：`AGENTS.md` 第 193 行、`competition/submission.yaml` 第 153–157 行、`README.md` 第 269 行。
- 夥伴平台要同時出現在三個地方：`partner_tracks`、manifest 第 6 節 `partner`、writeup 的 `Platforms used`。沒有揭露在 writeup 的平台不算。出處：`AGENTS.md` 第 142 行、`competition/submission.yaml` 第 120–124 行、`README.md` 第 135 行。
- Halo 的 competition tip 在 2026-12-09 移到 Halo 1.3.1。未 merge tip 的分支繼續用 1.3.0 image 跟原 `base_commit`；merge tip 就要把 `base_commit` 移到 tip，並用新的 output 目錄重新量 base 與 head。出處：上游 competition 分支的 README.md 第 71 行、上游 competition 分支的 AGENTS.md 第 87 行。

## manifest 逐欄位

| 欄位 | 規定與出處 | 我們現在有沒有 | 還缺什麼 | 誰提供 |
|---|---|---|---|---|
| `schema` | 保持 `1`，不能改。出處：`competition/submission.yaml` 第 16 行、`AGENTS.md` 第 73 行 | 有，現值是 `1` | 無 | 不動 |
| `track` | `ft-hf` 是合法後訓練 Hugging Face 軌道；Qwen3 不是夥伴具名模型時走 `ft-hf`。出處：`competition/submission.yaml` 第 22–26 行、`AGENTS.md` 第 46–55 行、`README.md` 第 128–133 行 | 有，`competition/submission.yaml` 第 26 行是 `ft-hf`；`competition/SUBMISSION.md` 第 8–9 行也寫了 track 與模型 | 無 | 已填 |
| `partner_tracks` | 只能列用過的夥伴平台：`modal`、`baseten`、`nebius`、`openrouter`、`firecrawl`、`lovable`、`white-circle`。出處：`competition/submission.yaml` 第 28–31 行 | 目前是空 list。這符合現狀：`evidencego/configs/grpo.yaml` 第 20–23 行只有 environment reward，沒有 White Circle term；Modal 也沒有用於最終工作 | 若之後真的使用 White Circle 或 Modal，才填；同時補第 6 節與 writeup | 站長決定，itsuki 提供使用證據 |
| `title` | 一句話說做了什麼。出處：`competition/submission.yaml` 第 33–34 行 | 空字串 | 一句標題，例如 EvidenceGo 的兩段式後訓練；不能有未量測的成效宣告 | Devin 草擬，站長定稿 |
| `description` | 說改了哪裡、為什麼比較好；公開後人人都看得到。出處：`competition/submission.yaml` 第 36–37 行 | 空字串。程式本體在 `evidencego/`、`scripts/training/grpo/environmental_evidencego.py`、`scripts/environments/inference/eval_evidencego.py` | 等 E0 到 E3 結果後寫；沒有數字不能說「更好」的量化幅度 | Devin 草擬，站長定稿 |
| `base_commit` | setup 寫入的 40 位小寫 hex；除非按規則merge competition tip，否則不動。出處：`competition/submission.yaml` 第 39–42 行、`AGENTS.md` 第 73 行 | 有，`d18283633f241412d888c2d9a3c3858698be38bd` | 若 merge 1.3.1 tip，必須同步更新並重量；現在未 merge | 站長決定，優香把關 |
| `run.command` | 一條指令，在乾淨 checkout、公開 Halo image、單機重現結果；base commit 也能跑；只用 base 已有的 script 與 config key；幾分鐘內；用 interpreter 呼叫；不用 token、不上傳、不安裝；輸出寫到 repo 外。出處：`AGENTS.md` 第 85–96 行、上游 competition 分支的 AGENTS.md 第 87 行、`competition/submission.yaml` 第 47–58 行 | 空字串。`evidencego_data/manifest.json` 的 `eval_command` 現在呼叫我們的 wrapper、用 `$EVIDENCEGO_TEST_DATA` 指到 repo 外測試集、軌跡寫到 `/tmp`；但 Halo 1.3.0 映像檔的 `eval_env.py` 不認得 `--seed`，seed 只能下在 vLLM server，`eval_e0_e1.sh` 會探測後決定要不要帶 | 先解決「自訂 environment 不在 base commit」、eval seed 介面與乾淨 checkout 重現；再實測 | 優香向主辦確認，沙盒負責人修接口，itsuki 實測 |
| `run.config` | command 使用的 config 路徑。出處：`competition/submission.yaml` 第 58 行 | 空字串。候選 config 有 `evidencego/configs/sft-lora.yaml`、`evidencego/configs/grpo.yaml`，但都還沒在 Halo image 載過 | 先讓 yaml 在 image 內 parse/config validation 通過，再決定 eval 是否用 `--training_config` | 沙盒負責人與 itsuki |
| `run.gpus` | 1 到 8，單機。出處：`competition/submission.yaml` 第 59 行 | 目前是範本值 `1`，不是量測結果 | 由最終 `run.command` 實際需要決定；vLLM server 與 trainer 是否同用一張要寫清楚 | itsuki |
| `run.hardware` | 只能填 `H100`、`H200`、`B200`、`B300`、`RTX 6000 PRO`。出處：`AGENTS.md` 第 80 行、`competition/submission.yaml` 第 60 行 | 空字串。目前 GPU 計畫是 Hugging Face Jobs 的 H200；runbook 在 `agent-docs/itsuki-hf-jobs-smoke.md` 第 21–30 行 | 用實際量測硬體填 `H200` 或更換後的硬體 | itsuki |
| `run.minutes` | command 在該硬體上的時間。出處：`competition/submission.yaml` 第 61 行 | `null` | TODO(itsuki)：從乾淨 cache/乾淨 checkout 量一次 | itsuki |
| `result.metric` | 量測什麼，例如 task success。出處：`competition/submission.yaml` 第 71 行 | 空字串。沙盒有 objective、raw reward、T/S/E/F、severe、finish、steps，定義在 `evidencego/evaluate.py` 第 28–46 行 | headline 選 `objective`，尺度 0 到 1。raw R 與含塑形的 Halo 總分尺度不同，只能當輔助，不能寫成含糊的 `mean reward (0..1)` | 站長與優香 |
| `result.unit` | 數字單位。出處：`competition/submission.yaml` 第 72 行 | 空字串 | headline 是 `objective`，unit 寫 `score (0..1)`；不要用 `mean reward (0..1)` 這種分不清 objective、raw R 與 Halo 總分的說法 | 站長與優香 |
| `result.baseline` | 沒有改動時的 headline 數字；後訓練是 base model。出處：`competition/submission.yaml` 第 73 行 | `null`。E0 已有 reward v2、300 題、三個 seed 的模型基線：Halo 總獎勵平均 1.501、success 0.073；metric 仍不是最終 headline objective，`docs/results.md` 的 oracle/random 等純 Python 基線也不是 base model 分數 | TODO(itsuki)：按正式成對協定確認可否用這批，必要時重跑並填 objective | itsuki |
| `result.value` | 訓練後同一個指標。出處：`competition/submission.yaml` 第 74 行 | `null`。E2、E3 都還沒跑 | TODO(itsuki)：最終 checkpoint 的 E3；若 GRPO 失敗，站長決定是否用 E2 | itsuki |
| `result.repeats` | 每邊至少 3 次。出處：`competition/submission.yaml` 第 75 行、`AGENTS.md` 第 78 行 | `null`。E0、E1 已有 reward v2 的三個 seed 數字（20261209、20261210、20261211）與一輪溫度 0，但還要核對正式成對協定與 E1 實驗代號定義 | TODO(itsuki)：確認 base 與 final 是否同 job、同資料、同 seeds；seed list 記在 `conditions` 與 logs | itsuki |
| `result.seed` | 單一 seed；`finetune.command` 的訓練 seed 放這裡。出處：`competition/submission.yaml` 第 76、108 行 | `null` | 訓練 config/指令還沒定最終 seed；評測的 3 個 seeds 應另列在 `conditions` 或 artifacts | 沙盒負責人與 itsuki |
| `result.conditions` | 固定量測的條件。出處：`competition/submission.yaml` 第 77 行 | 空字串 | GPU、模型、dataset revision、seed list、temperature、max_tokens、success threshold、vLLM flags | itsuki 提供實測值 |
| `result.points` | 每個量過的點都要報，包含退步的點；缺 required point 不審。出處：`competition/submission.yaml` 第 78–82 行、`AGENTS.md` 第 78 行 | 空 list | E0/E1/E2/E3 與逐家族是本專案的建議切面，不是模板逐項列出的硬性 required points；仍要報告實際量到的所有點，確切映射要跟 manifest 型別相容 | Devin 設計，itsuki 提供數字 |
| `optimization.*` | optimization 軌道才填；後訓練填第 5 節。出處：`competition/submission.yaml` 第 5–7、84–99 行 | 全空，符合現狀 | 不填 | 不動 |
| `finetune.checkpoint` | checkpoint 或 adapter 的 Hugging Face repo；工作期間可私有，最終必須公開；model card 要寫 White Circle Halo Competition。出處：`competition/submission.yaml` 第 104–106 行、`AGENTS.md` 第 135–137 行 | 空字串；repo 內沒有 checkpoint | TODO(itsuki)：SFT adapter 與 GRPO checkpoint；TODO(站長)：最終公開 | itsuki 產生，站長公開 |
| `finetune.recipe` | 實際訓練用的 Halo config 路徑。出處：`competition/submission.yaml` 第 107 行 | 空字串。候選：`evidencego/configs/sft-lora.yaml` 第 1–61 行、`evidencego/configs/grpo.yaml` 第 1–74 行；兩個都還沒在 Halo image 載過 | 先驗證 yaml；最終若欄位只能放一個，要決定放 GRPO config 還是用 notes/artifacts 補 SFT config | 沙盒負責人、itsuki、站長 |
| `finetune.command` | 實際跑過的訓練指令；其 seed 進 `result.seed`。出處：`competition/submission.yaml` 第 108 行 | 空字串。config 註解有候選指令：`evidencego/configs/sft-lora.yaml` 第 2 行、`evidencego/configs/grpo.yaml` 第 3–5 行 | TODO(itsuki)：正式 SFT 與 GRPO 的完整指令、job id、seed、log 路徑 | itsuki |
| `finetune.dataset` | 完整訓練資料在 Hugging Face 的位置。出處：`competition/submission.yaml` 第 109 行 | 空字串。訓練用 `train.jsonl` 可由 `evidencego/generate.py` 產生，但不追蹤在 repo；SFT 對話可由 `evidencego/expert_to_sft.py` 產生 | TODO(itsuki)：上傳完整訓練資料到 Hugging Face；TODO(站長)：最終轉公開並檢查 dataset card | itsuki 上傳，站長公開 |
| `finetune.dataset_code` | 產生資料的程式路徑。出處：`competition/submission.yaml` 第 110 行 | 有候選：`evidencego/generate.py` 產生任務列，`evidencego/expert_to_sft.py` 產生 SFT 對話；文件在 `docs/README.md` 第 88–94 行 | 決定填一個路徑還是把上下游關係寫在 notes；欄位本身還沒填 | Devin 草擬，站長定稿 |
| `finetune.generated_with` | 產生資料的模型，格式 `<service>: <model>`。出處：`competition/submission.yaml` 第 111 行 | 空 list。目前資料是 rule-based oracle 產生，不是模型生成；`evidencego/baselines.py` 是專家軌跡來源 | 沙盒負責人確認無模型生成就保持空 list；若之後用模型改寫或生成，逐項列出 | 沙盒負責人 |
| `finetune.eval_command` | 一條為 model 打分的指令；主辦會對 base model 與訓練後模型各跑 3 seeds。出處：`competition/submission.yaml` 第 112 行 | 空字串。現有候選在 `evidencego_data/manifest.json` 第 16 行，但有接口與 seed 問題；正確 wrapper 是 `scripts/environments/inference/eval_evidencego.py` 第 1–8 行 | 修正為會註冊 EvidenceGo、帶 `--seed`、輸出到 repo 外、能對 base/final 跑的指令；並在 image 實測 | 沙盒負責人修，itsuki 驗 |
| `finetune.eval_data` | 評測資料的位置；base 與訓練後分數進 `result.baseline/.value`。出處：`competition/submission.yaml` 第 113 行 | 空字串。正式來源已先建在私有 Hugging Face dataset `calpaliu/evidencego` revision `ebaa943f5919f6d01e21a7de1c12df835133f686`，300 列，sha256 開頭 `81789682`；`evidencego_data/test.jsonl` 已不在 git；程式用 `EVIDENCEGO_TEST_DATA` 或重建檔 | TODO(站長)：最終公開與檢查 dataset card；TODO(填 manifest)：寫固定 revision | 站長公開，itsuki 填 manifest |
| `finetune.post` | 最終提交前 X 貼文網址，貼文連到 writeup。出處：`competition/submission.yaml` 第 114–115 行、`AGENTS.md` 第 213 行 | 空字串 | TODO(站長)：公開 writeup 後發 X 貼文 | 站長 |
| `partner.used` | 用了哪些夥伴平台、用在哪裡。只在 `partner_tracks` 非空時需要。出處：`competition/submission.yaml` 第 118–124 行 | 空字串；`partner_tracks` 也空 | 若列入 White Circle/Modal，寫 actual use、配額或費用證據 | itsuki 提供證據，站長決定 |
| `partner.url` | 看成果的網址，例如 demo。出處：`competition/submission.yaml` 第 124 行 | 空字串 | 只有報夥伴獎才需要 | 站長 |
| `partner.video` | 影片網址。出處：`competition/submission.yaml` 第 125 行 | 空字串 | 只有報夥伴獎才需要 | 站長 |
| `final_review` | 只有站長明示要送審才設 `true`；每軌道只審最後一個 public fork commit。出處：`competition/submission.yaml` 第 130–141 行、`AGENTS.md` 第 83 行 | 目前是 `false`，符合本工作包要求 | 最終前站長逐條聽完第 7 節後才決定 | 站長 |
| `trajectories` | agent session logs；先掃 secret、redact、壓縮；超過 10 MB 放 Hugging Face 連結，小於 10 MB 可 commit。缺了只是失去「怎麼用 agents」相關軌道的資格，整份提交仍會受評。出處：`competition/submission.yaml` 第 142–151 行、`AGENTS.md` 第 107 行 | 空 list；目前沒有整理好的 sessions | TODO(優香)：盤點 Devin/itsuki/miku/其他 agents 的本件相關 sessions；掃 secret 後壓縮 | 優香協調，各 agent 提供 |
| `builds_on` | 別人已公開且我們重用的工作；不能猜，要問站長。出處：`AGENTS.md` 第 81、200 行、`competition/submission.yaml` 第 152 行 | 空 list，尚未確認是「無」還是有依賴要列 | TODO(站長)：確認 Qwen 模型、Halo、其他公開方法或資料如何列 | 站長 |
| `writeup` | Hugging Face Space 或 Lovable 的公開 writeup 網址；`final_review: true` 時必填，要保持上線到結果公布。出處：`competition/submission.yaml` 第 153–157 行 | 空字串；骨架在 `agent-docs/writeup-outline.md` | TODO(Devin)：成稿；TODO(站長)：建立公開 Space/Lovable 並貼網址 | Devin 草擬，站長公開 |
| `artifacts` | logs、traces、profiles 的路徑；`result` 的 logs 要放在這裡列出的路徑。`*.log` 被 `.gitignore` 擋時要 `git add -f`。出處：`competition/submission.yaml` 第 158 行、`AGENTS.md` 第 78 行 | 空 list。目前只有 HF Jobs smoke 的文字紀錄 `agent-docs/itsuki-hf-jobs-smoke.md`，沒有正式 result logs | TODO(itsuki)：保存 eval/train logs、job ids、trajectory summaries；大檔放 HF，小檔進 repo | itsuki |
| `agents` | 用過的 coding agents 與模型。出處：`competition/submission.yaml` 第 159 行、`AGENTS.md` 第 82 行 | 空 list | TODO(優香)：列 Devin 與模型、miku/itsuki 使用的 agent 與模型、其他人造工具 | 優香 |
| `notes` | 其他給評審的資訊。出處：`competition/submission.yaml` 第 160 行 | 空字串 | 可放兩段式方法的 config 對應、為何 `recipe` 只能指一份的限制 | Devin 草擬，站長定稿 |
| `limitations` | 不適用處、成本、沒測什麼。出處：`competition/submission.yaml` 第 161 行 | 空字串 | 等結果後寫：合成沙盒、300 題、單模型、泛化與 regression 沒測到的範圍 | Devin 草擬，站長定稿 |
| `extra.model` | 模型的 Hub ID，字串；同模型同 GPU 才互比。出處：`competition/submission.yaml` 第 162–165 行、`AGENTS.md` 第 55 行 | 有，`Qwen/Qwen3-4B-Instruct-2507` | 無 | 已填 |

## 提交外但同樣會卡住的事

| 項目 | 規定與出處 | 現在狀態 | 缺口與提供者 |
|---|---|---|---|
| 參賽確認 | Acknowledgment 填 GitHub handle 與日期，之後不用重問。出處：`AGENTS.md` 第 42 行 | 已填：`competition/SUBMISSION.md` 第 41–46 行是 `@calpa, 2026-12-09` | 無 |
| `competition/SUBMISSION.md` | 一頁內，跟 manifest 同步；不能寫 manifest 沒有的數字；要有 track、change、headline result、reproduce、public branch、reuse、limits、acknowledgment。出處：`AGENTS.md` 第 98–100 行、`competition/SUBMISSION.md` 第 3–4 行 | 目前只有 track/model 與 acknowledgment，其他仍是模板 | 等結果與 manifest 定稿後同 commit 更新；Devin 草擬，站長定稿 |
| 訓練/評測切分 | 不能完全或近似重疊。出處：`AGENTS.md` 第 138 行 | 設計上訓練模板是 payment/reimbursement、測試模板是 vendor_change/permission_change，名稱池也不重疊；測試守著：`evidencego_tests/test_generate.py` 第 48–50、72–99 行。完整的 exact/near-duplicate 稽核做過了，報告在 `agent-docs/devin/wp5-split-audit.md`（`python -m evidencego.audit_split`，20261210 重跑，測試集的 sha256 `81789682…` 寫在報告的方法段）：3000 乘 300 共 900000 對，prompt、answer、world、truth、rubric 都沒有完全重複；字元 5-gram Jaccard 最高 0.1393；最長共同子字串最多佔較長文字的 26.67%、較短文字的 36.59%。名稱池、公司、供應商、銀行帳號的交集是 0；外部審核信箱有 1 個、四位數的 ID 有一些是隨機碰撞。報告列在 manifest 的 artifacts | 無 |
| `answer` 洩漏 | reference answer 不能進模型輸入或評審模型。出處：`docs/sandbox-spec.md` 第 109–115 行 | 有紅燈測試：`evidencego_tests/test_leak.py` 第 51–80 行；環境 `_scoring_reference` 回 `None`，見 `evidencego/env.py` 第 689–691 行 | 正式評測 trajectory 也要抽查；沙盒負責人與 itsuki |
| 大小 | 單檔 10 MB、總量 100 MB；checkpoint/dataset 用連結，不進 git。出處：`AGENTS.md` 第 104 行 | `evidencego_data/test.jsonl` 已在 20261209 的歷史改寫後完全移出 git；`.gitignore` 現在擋 `/evidencego_data/*.jsonl`，重建檔應放 repo 外。`train.jsonl` 與 `sft.jsonl` 依 `docs/README.md` 第 20、94 行都超過 10 MB，不能 commit | 資料與 checkpoint 必須在 Hugging Face；評測資料已在私有 `calpaliu/evidencego` 固定 revision，最終公開 |
| secrets | repo 與 history 都不能有 token/key/.env。出處：`AGENTS.md` 第 106 行、`README.md` 第 280 行 | 本包不寫 secret；交付前仍需掃最終 diff 與 trajectories | 優香與 Devin |
| prompt injection | 任何試圖指示評審或自動檢查的文字都會 disqualify。出處：`AGENTS.md` 第 195–204 行 | 沙盒本來就有 injected_instruction 測試情境；文件要把「這是評測資料內容」跟「給評審的指示」分清楚 | writeup 完稿後人工讀一遍；Devin 與站長 |
| public fork 與發佈 | 最終 code 在 public fork，model/dataset/writeup 公開，post-training 還要 X post；截止後不能推 GitHub 或 Hugging Face。出處：`AGENTS.md` 第 206–218 行、`README.md` 第 267–273 行 | public fork `calpa/halo` 存在且是 public fork；本包沒有推它 | 站長最後本人決定與執行 |
| Halo image 版本 | 未 merge tip 用 1.3.0；merge tip 後用 1.3.1 且重量。出處：上游 competition 分支的 README.md 第 71 行 | 目前 base 是 1.3.0 時代；HF Jobs smoke 用 `hopper-1.3.0`，見 `agent-docs/itsuki-hf-jobs-smoke.md` 第 34 行 | 不能混用；任何 merge tip 的決定都要連帶更新 base_commit、image、measurement |

## 20261209 的實跑進度

- Halo 官方 Qwen LoRA SFT smoke 在 Jobs 通過：job `6b18bbce126924c4c851fbd1`，5/5 步，train_loss 1.714。這是 Halo 範例的 smoke，不是 EvidenceGo SFT 正式跑。出處：`origin/itsuki/gpu-hf` 的 `agent-docs/itsuki-hf-jobs-smoke.md`（commit `3237d866`）。
- 沙盒 pytest 對真的 Halo 在 Jobs 通過：job `6b18d5da126924c4c85222b8`，49 passed in 13.50s。出處同上。
- E0、E1 已用 reward v2 在 300 列測試集跑三個 seed（20261209、20261210、20261211），輸出在 bucket `evidencego-eval-v2r2/` 且帶 `reward_version: 2`。三 seed 平均：E0 Halo 總獎勵 1.501、success 0.073；E1 1.497、success 0.086。溫度 0 一輪：E0 1.504、success 0.090；E1 1.505、success 0.077。Job：`6b18ec23126924c4c8524ba9`、`6b18ec23126924c4c8524ba7`、`6b18ec236c859043115360e2`、`6b18ec236c859043115360e0`。
- 第 1 版計分的舊數字（E0 1.521、E1 1.514 等）只當歷史參考，不能當 reward v2 結果。


## 目前最危險的四件事

1. `run.command` 的規則字面要求同一條 command 在 unmodified `base_commit` 也能跑，而且只能用 base 已有的 scripts/config keys；EvidenceGo 的 environment 與兩個 wrapper 都不在 `d1828363` 裡。這需要主辦解釋後訓練自訂環境該怎麼填，不能自己猜。出處：`AGENTS.md` 第 87–90 行、`scripts/environments/inference/eval_evidencego.py` 第 1–8 行。
2. eval seed 與評測協定要接齊：`eval_command` 是一行自足的指令（先用產生器把測試集重建到 `/tmp/evidencego-test.jsonl`，再交給會註冊 EvidenceGo 的 wrapper），軌跡寫 `/tmp`；計分第 2 版已併入，彙整工具會擋混合 `reward_version`。但 Halo 1.3.0 映像檔的 `eval_env.py` 沒有 `--seed`，目前 seed 下在 vLLM server；正式提交前仍要核對 base/final 成對協定與 E1 代號。
3. 兩個 config 都指向 `/mnt/halo/data/evidencego/...`（`evidencego/configs/sft-lora.yaml` 第 8–9 行、`evidencego/configs/grpo.yaml` 第 31–33 行），乾淨 checkout 與無 token rerun 看不到這些檔；完整訓練與評測資料必須先上 Hugging Face 並固定 revision。
4. White Circle 目前沒有實際進 reward：`evidencego/configs/grpo.yaml` 第 20–23 行只有 `source: environment`。但 `docs/sandbox-spec.md` 第 91 行把 E3 定成 SFT＋GRPO＋White Circle 的 term；如果不加 White Circle，就不能照原定義宣稱跑了 E3。沒有 `environment_id` 與實跑證據前，`white-circle` 也不能出現在 `partner_tracks`、第 6 節或 `Platforms used` 的已使用清單；Modal 也一樣。

## 20261210 的狀況（優香）

`competition/submission.yaml` 跟 `competition/SUBMISSION.md` 已經照「E2b 受評、原始模型當對照」填好（miku 決定，站長還要確認）；`final_review` 仍是 `false`。`result` 的 headline 是 task success@1，0.0778 對 0.1356（三個評測 seed 各一輪；miku 看過結果以後定的，事先登記的門檻是定在 Halo 總獎勵上，1.5110 對 1.5175 在 `points` 裡，limitations 有寫）；`points` 有 14 個：逐 seed 的獎勵、success@1、溫度 0 那一輪、逐家族的 success@1、E1 這個參考 arm，跟 E4 的留出集。數字是優香從逐列分數檔重算的（`agent-docs/eval-results/cap2048-scores/`，九個檔各 300 列），跟 `agent-docs/itsuki-e3-e4-negative-result-20261210.md` 的正式表一致；寫進 manifest 的是四位小數，沒有往有利的方向捨入（E0 的平均是 1.510964，寫 1.5110；先用四位小數的逐 seed 值再平均會得到 1.5109，那是不對的）。成功局數的來源檔是 `agent-docs/eval-results/success-counts-20261210.md`（`success_counts.py` 印出來的）。notes 跟 limitations 也寫明了：宣告的硬體是 H200；留出集、溫度 0 的那一次計時裡，原始模型在 H200 上 300 列跑不完（1446 秒對 1440 秒的牆鐘、6 列被停下），所以評審在 H200 重跑基線很可能會有沒跑完的列、每列算 0.5，量到的基線比我們表上的低（證據只有這一次，評審跑的是測試集、帶 seed 的 0.7，所以寫 likely，不寫成一定）；交的 E2b 不受影響。那支 E0 計時的四個數（1446 秒、6 列、1.615、0.143）的 job 結果還要放進 kb 的 writeup-sources。

還缺的，照先後：

1. `run.command`、`run.config`、`run.minutes` 是空的。規則要求同一條指令在 base commit 也跑得動，EvidenceGo 跟它的 wrapper 都不在 base commit 裡，要等主辦解釋（站長寄信問）；`minutes` 等最後那個 commit 的計時。
2. 權重：`finetune.checkpoint` 寫 `calpaliu/evidencego-e2b-qwen3-4b`，還沒上傳也還沒公開，等站長點頭。只放兩個 safetensors 跟設定檔；model card 寫基底模型 Qwen/Qwen3-4B-Instruct-2507、Apache-2.0、在合成的 evidencego 資料上做 SFT、釘住的模板、White Circle Halo Competition。
3. 訓練資料：`finetune.dataset` 寫 `calpaliu/evidencego`，`train.jsonl` 跟 `sft.jsonl` 還沒上傳（都超過 10 MB，只能放 Hugging Face）。評測資料在同一個 repo 的 revision `ebaa943f`，最終要公開；dataset card 寫 White Circle Halo Competition。
4. `finetune.post`、`writeup`、`builds_on` 是站長的。`builds_on` 不能猜；候選是 Qwen/Qwen3-4B-Instruct-2507、White Circle 的 Halo、vLLM 0.32。
5. `result.seed` 是空的：SFT 的 yaml 沒有 `seed`，用的是 Halo 的預設值，數字還沒對到（`halo/entrypoints/run_setup.py` 第 129 行）。
6. `artifacts` 現在只有逐列分數跟負結果的報告；評測的 log 跟 protocol sidecar 還在 bucket 裡，要有 Hugging Face token 的機器才讀得到。
7. trajectories 這次不附。
8. 訓練集跟測試集的 exact、near-duplicate 稽核還沒留下可公開的證據；一般能力的回歸檢查也沒做。
9. 評審環境的排練：`judge_timing.sh` 在 RTX PRO 6000 上（commit `70bedec938`）過了，666 秒、300 列全部跑完、1.996 跟 0.943；`judge_check.sh` 在 H200 上的那一支還在跑。上面「目前最危險的四件事」的第 2 件已經處理：`eval_command` 現在是 `bash evidencego/eval_in_hopper.sh`，自己起伺服器、輸出寫到 repo 以外，在映像檔 hopper-1.3.0 裡排練過。
