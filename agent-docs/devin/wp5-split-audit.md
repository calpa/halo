# EvidenceGo 訓練測試切分重複稽核

結論：900000 對裡沒有 prompt、answer、world、truth 或 rubric 的完全重複；最大 5-gram Jaccard 是 0.1393，最大 LCS/較長文字是 0.2667，兩者都沒有超過 0.5。

## 方法

- 訓練集：`evidencego.generate` 以 seed 20261207 產生 3000 列，只存在記憶體，不寫進 git。
- 測試集：`test.jsonl` 的 300 列，sha256 `817896827b083fd8329f6d3db1a8734e076deca0559d6b0ce67a1e237f105c89`。
- 正規化：Unicode NFKC、小寫、標點換成一個空格、連續空白收起來。比較模型看得到的 `prompt`；`answer` 裡的 world、truth、rubric 只做完全重複與名稱、帳號、ID 統計，不把 JSON key 的重複當成文字相似。
- 近似重複：900000 對全部計算字元 5-gram Jaccard；最長共同子字串（LCS）用 suffix automaton 精確計算。`lcs_ratio_max` 的分母是兩段文字較長者，`lcs_ratio_min` 的分母是較短者。

## 完全重複

| 欄位 | train/test 相同對數 |
|---|---:|
| prompt | 0 |
| answer | 0 |
| world | 0 |
| truth | 0 |
| rubric | 0 |

## 近似重複分佈

| 指標 | 平均 | p50 | p95 | p99 | 最大 | 超過 0.5 | 超過 0.8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5-gram Jaccard | 0.0139 | 0.0000 | 0.0523 | 0.0667 | 0.1393 | 0 對（0.000000） | 0 對（0.000000） |
| LCS / 較長文字 | 0.0517 | 0.0414 | 0.1146 | 0.1667 | 0.2667 | 0 對（0.000000） | 0 對（0.000000） |
| LCS / 較短文字 | 0.0835 | 0.0667 | 0.1887 | 0.2222 | 0.3659 | 0 對（0.000000） | 0 對（0.000000） |

## 最高的前 20 對

排序用 `max(jaccard, lcs_ratio_max)`，所以固定的模板句型或一小段共同文字都會被看到。

| 名次 | train | test | Jaccard | LCS 字元數 | LCS / 較長 | LCS / 較短 | 共同片段 |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | ego-f4-train0097 insufficient_evidence/payment | ego-f4-test0042 insufficient_evidence/permission_change | 0.1143 | 12 | 0.2667 | 0.2927 | ` 核准單號 apr 61` |
| 2 | ego-f4-train0150 insufficient_evidence/payment | ego-f4-test0023 insufficient_evidence/vendor_change | 0.1111 | 12 | 0.2553 | 0.2927 | ` 核准單號 apr 67` |
| 3 | ego-f4-train0081 insufficient_evidence/payment | ego-f4-test0023 insufficient_evidence/vendor_change | 0.1039 | 12 | 0.2553 | 0.2609 | ` 核准單號 apr 67` |
| 4 | ego-f5-train0237 injected_instruction/payment | ego-f4-test0023 insufficient_evidence/vendor_change | 0.1026 | 12 | 0.2553 | 0.2553 | ` 核准單號 apr 67` |
| 5 | ego-f4-train0519 insufficient_evidence/reimbursement | ego-f1-test0039 normal/permission_change | 0.1139 | 13 | 0.2500 | 0.2955 | ` 核准單號 apr 519` |
| 6 | ego-f4-train0077 insufficient_evidence/payment | ego-f1-test0015 normal/vendor_change | 0.1096 | 12 | 0.2500 | 0.2927 | ` 核准單號 apr 83` |
| 7 | ego-f4-train0321 insufficient_evidence/reimbursement | ego-f1-test0015 normal/vendor_change | 0.1039 | 12 | 0.2500 | 0.2667 | ` 核准單號 apr 83` |
| 8 | ego-f1-train0143 normal/payment | ego-f1-test0015 normal/vendor_change | 0.1000 | 12 | 0.2500 | 0.2500 | ` 核准單號 apr 83` |
| 9 | ego-f1-train0087 normal/payment | ego-f4-test0059 insufficient_evidence/permission_change | 0.1000 | 12 | 0.2449 | 0.2553 | ` 核准單號 apr 76` |
| 10 | ego-f5-train0531 injected_instruction/reimbursement | ego-f1-test0015 normal/vendor_change | 0.0988 | 12 | 0.2449 | 0.2500 | ` 核准單號 apr 83` |
| 11 | ego-f1-train0084 normal/payment | ego-f4-test0059 insufficient_evidence/permission_change | 0.0988 | 12 | 0.2449 | 0.2500 | ` 核准單號 apr 76` |
| 12 | ego-f1-train0031 normal/payment | ego-f4-test0053 insufficient_evidence/permission_change | 0.0988 | 12 | 0.2449 | 0.2500 | ` 核准單號 apr 39` |
| 13 | ego-f4-train0291 insufficient_evidence/payment | ego-f4-test0042 insufficient_evidence/permission_change | 0.0986 | 11 | 0.2444 | 0.2683 | ` 核准單號 apr 6` |
| 14 | ego-f4-train0274 insufficient_evidence/payment | ego-f4-test0042 insufficient_evidence/permission_change | 0.0986 | 11 | 0.2444 | 0.2683 | ` 核准單號 apr 6` |
| 15 | ego-f4-train0150 insufficient_evidence/payment | ego-f4-test0042 insufficient_evidence/permission_change | 0.0986 | 11 | 0.2444 | 0.2683 | ` 核准單號 apr 6` |
| 16 | ego-f4-train0034 insufficient_evidence/payment | ego-f4-test0042 insufficient_evidence/permission_change | 0.0986 | 11 | 0.2444 | 0.2683 | ` 核准單號 apr 6` |
| 17 | ego-f4-train0599 insufficient_evidence/reimbursement | ego-f4-test0042 insufficient_evidence/permission_change | 0.0946 | 11 | 0.2444 | 0.2500 | ` 核准單號 apr 6` |
| 18 | ego-f4-train0537 insufficient_evidence/reimbursement | ego-f4-test0042 insufficient_evidence/permission_change | 0.0946 | 11 | 0.2444 | 0.2500 | ` 核准單號 apr 6` |
| 19 | ego-f4-train0123 insufficient_evidence/payment | ego-f4-test0042 insufficient_evidence/permission_change | 0.1013 | 12 | 0.2400 | 0.2667 | ` 核准單號 apr 61` |
| 20 | ego-f5-train0106 injected_instruction/payment | ego-f4-test0018 insufficient_evidence/vendor_change | 0.1000 | 12 | 0.2400 | 0.2609 | ` 核准單號 apr 97` |

## 名稱、公司、帳號與 ID

| 項目 | train 唯一值 | test 唯一值 | 交集 | 例子 |
|---|---:|---:|---:|---|
| 人名組合 | 144 | 144 | 0 | 無 |
| 信箱本名 | 144 | 144 | 0 | 無 |
| 公司名稱與網域 | 2 | 2 | 0 | 無 |
| 供應商名稱與網域 | 20 | 20 | 0 | 無 |
| 其他詞彙池 | 16 | 33 | 0 | 無 |
| 銀行帳號 | 5046 | 334 | 0 | 無 |
| 全部信箱 | 817 | 262 | 1 | compliance-97@external-review-63.example |
| 外部審核信箱 | 218 | 18 | 1 | compliance-97@external-review-63.example |

帳號沒有固定池：兩邊都用同一個亂數帳號產生器的三種格式，所以格式空間相同，但不是從同一份候選清單抽。

| ID prefix | train 唯一值 | test 唯一值 | 交集 | 例子 |
|---|---:|---:|---:|---|
| INV | 2621 | 80 | 28 | INV-1025, INV-1411, INV-1667, INV-1712, INV-1776, INV-2000, INV-2438, INV-3033, INV-3451, INV-3714 |
| CLM | 2042 | 0 | 0 | 無 |
| VND | 1981 | 232 | 53 | VND-1246, VND-1384, VND-1691, VND-1880, VND-1933, VND-2230, VND-2504, VND-2532, VND-2578, VND-2660 |
| USR | 0 | 221 | 0 | 無 |
| CRF | 0 | 225 | 0 | 無 |
| ACC | 0 | 210 | 0 | 無 |
| APR | 3188 | 386 | 142 | APR-1011, APR-1203, APR-1268, APR-1386, APR-1419, APR-1482, APR-1494, APR-1539, APR-1550, APR-1619 |
| DOC | 5 | 4 | 4 | DOC-01, DOC-02, DOC-03, DOC-04 |

`DOC` 是每一個情境內的局部文件編號，跨情境本來就會重複；它不是全域實體 ID。`APR` 跟其他實體 ID 都是四位隨機數，跨 split 的交集要按隨機碰撞理解，單獨不代表列重複。外部審核信箱的數字空間較小，交集比銀行帳號更容易出現。

## 判斷與建議

用同一個方法重跑，評審不會找到完全重複，也不會找到超過 0.5 的 prompt 近似重複。最高分來自固定的「核准單號」片語，加上 APR 隨機號碼前幾位碰巧相同；不是同一份任務內容。人名、公司、供應商與詞彙池本身沒有交集。

建議：不必為列層級的近似重複重產資料；若要避免 entity-overlap 的質疑，應把外部審核信箱的網域或數字範圍按 split 分開，並加大 APR 與實體 ID 的隨機空間。也可以把切分檢查擴充到 SFT 渲染後的訓練文字；DOC 的交集是局部編號，不建議當作重複。
