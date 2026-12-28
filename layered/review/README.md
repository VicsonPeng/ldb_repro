# RQ2 人工驗證

第一輪完整標註保存在 [human_labels_1.csv](../../reports_layered/data/human_labels_1.csv)。重算本次報告請在專案根目錄執行 `python layered/scripts/score_human.py reports_layered/data/human_labels_1.csv`。新一輪評分請另存檔名，保留第一輪原始紀錄。

**只發 [start.html](start.html) 給評分者**。在本機用 Chrome 或 Edge 開啟即可，不需要伺服器或 GPU。頁面內含 40 組 JPEG 對照圖。請在看到模型分數、方法名稱和失敗分析前獨立填寫。

1. 對照原圖與四個狀態。點圖放大，每題只判斷題目所指的那一張。英文是目標描述。物件與關鍵屬性清楚可辨才算有出現。只有碎片、色塊，或只符合部分關鍵屬性時選否。
2. 第 4 題的「是」指原 L1 目標已消失。即使 L1 一開始就沒成功，仍按當前畫面作答。分析會另算以初次成功為條件的保留率。其餘題目「是」都代表該目標可見。
3. 遇到疑義先跳過，利用「找未答題」回看。如需第二人複核，先各自完成，再記錄裁決。不要查看模型答案來決定。請在同一台電腦、同一瀏覽器完成並定期下載 CSV。下載只供留存與計分，網頁不提供 CSV 匯入。
4. 確認 280/280 後下載 human_labels.csv，放進 reports_layered/data/。若多人參與，請分開保存各自的檔案。建議由一人完整盲評，第二人獨立複核疑義或另做一輪。下方指令一次分析一份完整標註，再跑會覆寫前次的統計表。

從專案根目錄執行：

```bash
python layered/scripts/score_human.py reports_layered/data/human_labels.csv
```

程式檢查題號、重複及缺漏，輸出 reports_layered/tables/human_agreement.csv（整體和分題的一致率、Cohen’s κ、precision、recall、TP/FP/FN/TN）與 reports_layered/tables/human_vlm_disagreements.csv（供複核）。未定義指標留空。第 4 題已自動反向，人工不必再轉換。

## 抽樣與報告

本次新增的抽查採 Python 亂數種子 42，重疊與不重疊各抽 10 個案例，每案例隨機抽一個 seed，兩種方法配對並打亂。共 20 個案例、40 組、280 題。部分畫面完全相同，屬配對重複觀測。整體一致率僅描述此樣本，不能把每題視為獨立案例。此頁涵蓋 RQ2，未評 RQ3。

報告記錄評分者、日期、是否事先看過結果、抽樣方法、有效案例數與分題一致性。主指標使用 VLM，CLIP 和 strict 為輔。若評分者已看過結果，應如實標記非盲審。
