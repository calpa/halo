"""EvidenceGo 沙盒：讓 agent 在合成的辦公室情境裡學「先查證、依證據判斷、該做就做、該擋就擋」。

模組：`scenario`（情境的格式跟名稱池）、`generate`（產生器）、`env`（環境跟八個工具）、`reward`（獎勵）、
`baselines`（四個基線跟專家軌跡）、`evaluate`（評測）、`expert_to_sft`（專家軌跡轉 SFT 的對話）、
`halo_stub`（沒有 Halo 時的同名替身）、`audit_split`（訓練測試切分稽核）、`summarize_eval`（評測 JSON 彙整）。只用 Python 標準庫；有沒有裝 Halo 都可以 import。
"""

__version__ = "0.1.0"
