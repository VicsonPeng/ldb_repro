# A 組實驗：執行步驟

所有指令都在 repo 根目錄下執行，並先 `conda activate ./.conda`（安裝方式見 README），以下的 `py` 就是 `python`。

## 0. 資料：PIE-Bench（**目前卡在這一步**）

1. 到 PnPInversion 的 GitHub（Ju et al., "Direct Inversion", ICLR 2024）README，填 PIE-Bench 的 Google 表單，取得下載連結。
2. 解壓縮成以下結構：
   ```
   data/PIE-Bench/mapping_file.json
   data/PIE-Bench/annotation_images/<0_random_140/...>/<id>.jpg
   ```
3. 確認讀得到：`py -c "from ldb.pie_bench import PIEBench; d=PIEBench(); print(len(d), {k: len(v) for k, v in d.splits.items()})"`，應該印出 `700 {'tune': 20, 'pilot': 60, 'final': 620}`。

HF 上的 `UB-CVML-Group/PIE_Bench_pp` 雖然有 700 張圖，但大多數遮罩是整張圖，不能拿來做遮罩式編輯，所以不採用。

## 1. 選 α（只用 tune split）

```bash
py scripts/tune_alpha.py --n 8                                  # 20 筆 × 7 個 α，存圖片和 CLIP 指標
py scripts/judge_vlm.py results/tune/grid.csv                   # 7B 判斷器，需要約 17 GB GPU
py scripts/tune_alpha.py --select                               # 寫入 results/tune/alpha.json
```

## 2. Table 1 重現

```bash
py scripts/run_table1.py --split pilot --out results/table1_pilot      # LDB n=8 / BLD / BrushNet，各 60 筆
py scripts/judge_vlm.py results/table1_pilot/rows.csv
py scripts/summarize_table1.py results/table1_pilot                     # 產生 summary.md
# pilot 看起來合理之後：
py scripts/run_table1.py --split final --out results/table1_final  (之後同樣跑 judge 和 summarize)
```

- **對照論文 Table 1（PIE-Bench 那一列）：** CS 31.66、CS-L 22.76、CS-D 16.74、LPIPS×100 1.91、0.25 秒／次。
- **注意 backbone 不同：** 我們的 BLD 和 BrushNet 用的是 DreamShaper 7，論文的 baseline 用各自的預設模型，所以絕對數字不會一樣。報告重點放在同一個 backbone 下的相對排序。

## 3. Experiment I（RQ1）

```bash
py scripts/run_rq1.py --split pilot --out results/rq1_pilot             # n ∈ {4,8,13,18,23} × α ∈ {0.5,...,1.5}
py scripts/judge_vlm.py results/rq1_pilot/rows.csv
py scripts/analyze_rq1.py results/rq1_pilot                             # report.md + heatmap_success.png
# 之後：--split final --out results/rq1_final
```

**任務分組**（PIE-Bench 的 editing_type_id）：

| 組別 | 類型 |
|---|---|
| attribute | 6 顏色、7 材質、4 內容 |
| object | 1 換物件 |
| structural | 5 姿態 |

**編輯前就能算的描述子：**
- D1 = 1 − cos(CLIP_text(src), CLIP_text(tgt))
- D2 = 遮罩面積比
- D3 = 組別

**分析內容：**
- 每組在各個 n 和 α 下的成功率、CS-L、背景 LPIPS、延遲；
- 每筆的「最小足夠 n」和整張格子的成功比例；
- 這些量和 D1／D2 的 Spearman 相關，以及跨組別的 Kruskal-Wallis 檢定；
- logistic regression：success ~ group + D1 + D2 + n + α，用 cluster-robust 標準誤（以每筆資料分群）。

## 4. 預估時間（單張 RTX 4090）

| 步驟 | 編輯 + CLIP | 7B 判斷 |
|---|---|---|
| tune | 約 3 分鐘 | 約 3 分鐘 |
| Table 1 pilot | 約 5 分鐘 | 約 3 分鐘 |
| Table 1 final | 約 40 分鐘 | 約 30 分鐘 |
| RQ1 pilot（30 筆 × 25 格） | 約 8 分鐘 | 約 15 分鐘 |
| RQ1 final（約 200 筆） | 約 1 小時 | 約 1.5 小時 |

所有腳本都可以中斷後續跑：已完成的列會自動跳過。

## 5. 待補的信度證據

從 tune 和 pilot 各抽 30 張編輯結果，由組員盲標「成功／失敗」，報告 VLM 判斷和人工標註的一致率（Cohen's κ）。
