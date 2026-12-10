# 平台 job 的花費表（20261211）

`platform-jobs.csv` 一列一支 Hugging Face Jobs 的 job，從 20261209 的第一支到 20261211 的額外檢查。`platform_jobs_cost.py` 逐列檢查下面的規則、印出總數，只依賴標準函式庫：

```
python3 agent-docs/eval-results/platform_jobs_cost.py
```

## 欄位

| 欄 | 內容 |
|---|---|
| `created_hkt` | 平台記的建立時間（UTC+8） |
| `name`、`job_id`、`flavor`、`status` | 名稱是照指令跟紀錄認的（平台不記名稱）；其餘是平台顯示的 |
| `seconds` | 平台記的執行秒數；被取消而平台沒有秒數的用估的（看 `how`） |
| `how` | `recorded` 是平台記的；`estimated` 是照同一輪另一支的秒數估的；`estimated-nopair` 沒有可對照的，一律 150 秒 |
| `total_seconds` | 平台記的整支時間（排程加執行）；平台沒有記的是空的 |
| `whole_minutes` | 整支時間無條件進位到分鐘；沒有整支時間的，用 `seconds` 進位 |
| `usd_by_seconds`、`usd_by_whole_minutes` | 美元：h200 每小時 5.00、rtx-pro-6000 2.75、cpu-basic 0 |

總數是還沒捨入以前加的。

## 總數

rows 213; names that break the rule: 0
jobs by flavor: cpu-basic 30, h200 179, rtx-pro-6000 4
jobs by status: CANCELED 85, COMPLETED 105, ERROR 23
seconds 52459: recorded 34277, estimated 18182
  cpu-basic: by seconds 0.0000
  h200: by seconds 66.3569
  rtx-pro-6000: by seconds 2.4735
USD by seconds: 68.8304 -> 68.83
USD by whole minutes of running time: 76.9833 -> 76.98
USD by whole minutes of queue plus running time: 80.7792 -> 80.78

## 怎麼讀

- 秒數算是平台照秒計費時的數字。
- 整支時間整分算是保守的算法。我們原先給自己訂的上限是 80 美元：最後一次匿名的評測之後是 78.70（離上限 1.30）；之後上限放寬，又做了兩支檢查（同一條指令量基底模型、在評審的映像檔裡跑完整的測試），合計 80.78。
- 估的秒數有 81 列、18,182 秒：被取消的 job 平台記 0 秒或沒有記。被取消的那些如果沒有計費，實際花費會更低。
- 平台記的秒數從容器開始跑到結束，比腳本自己量的長（例如煙霧測試腳本量 585 秒、平台記 604 秒）。講花費用平台的秒數，講評測多久用腳本的秒數。

## 怎麼來的

秒數、整支時間、狀態是平台的 job API 在 2026-12-10 21:49 跟 2026-12-11 回的紀錄；2026-12-09 12:41 以前的 16 支 API 已經不回了，照當時的紀錄（沒有整支時間）。名稱跟估計的方式照每次的紀錄。這一份把每一列都用上面同一條規則算；更早的紀錄不是每一列都照這條規則，所以總數跟早期紀錄的數字差 0.4 左右。最後兩列是提交件定稿以後的檢查，不影響提交的數字。
