# 單次編輯實驗（Table 1 與 RQ1）：做了什麼、怎麼重跑

**狀態：全部完成（2026-12-13）。** 結果、圖表、範例圖都在 [reports/README.md](../reports/README.md)。這份文件記錄每一步的指令、設定和花費的時間，讓別人可以從頭重跑。

所有指令都在 repo 根目錄下執行，並先 `conda activate ./.conda`（安裝方式見 README）。

## 0. 資料：PIE-Bench

1. 下載方式見 `data/README.md`。官方 Google 表單沒有回覆，我們用的是 HF 上驗證過的鏡像。
2. 放成以下結構：
   ```
   data/PIE-Bench/mapping_file.json
   data/PIE-Bench/annotation_images/<0_random_140/...>/<id>.jpg
   ```
3. 確認讀得到：`python -c "from ldb.pie_bench import PIEBench; d=PIEBench(); print(len(d), {k: len(v) for k, v in d.splits.items()})"`，應該印出 `700 {'tune': 20, 'pilot': 60, 'final': 620}`。

切分是固定的（`ldb/pie_bench.py`）：tune 只用來選 α；pilot 用來檢查流程、選「依任務的 n」；final 只用來報告數字。

HF 上的 `UB-CVML-Group/PIE_Bench_pp` 雖然有 700 張圖，但大多數遮罩是整張圖，不能拿來做遮罩式編輯，所以不採用。

## 1. 一鍵重跑全部

```bash
nohup setsid bash scripts/run_all.sh   > logs/queue.log 2>&1 &   # 第 1 段：tune、Table 1、RQ1 的編輯 + VLM 判斷
nohup setsid bash scripts/run_final.sh > logs/final.log 2>&1 &   # 第 2 段：會等第 1 段結束；依任務選 n、IR/HPS/AS、ViT-B CLIP、報告
```

- 兩支腳本都會自己等到有足夠空閒顯存的 GPU 才開始每個工作，適合共用的機器。
- 完成的工作在 `logs/done_<名稱>` 留下標記，中斷後重新執行會跳過已完成的部分；每個工作的輸出在 `logs/<名稱>.log`。
- IR／HPS／AS 的模型檔約 2.7 GB，預設存在 `~/.cache`。如果 `/home` 空間不夠，執行前設 `METRIC_CACHE=/其他磁碟/路徑`。
- 這些指標套件會把 transformers 升到 5.x，所以裝在另一個環境：
  ```bash
  .conda/bin/python -m venv --system-site-packages .venv_metrics     # 沿用 .conda 裡的 torch 等套件
  .venv_metrics/bin/pip install image-reward hpsv2 "transformers==4.51.3" "huggingface_hub<1.0" "tokenizers<0.22" \
      git+https://github.com/openai/CLIP.git
  ```
  主環境 `.conda` 完全不受影響。
- 最後由 `scripts/make_report.py` 把所有東西收進 `reports/`。

## 2. 各步驟

### 2.1 選 α（tune split，20 張）

```bash
python scripts/tune_alpha.py --n 8                                                    # results/tune
python scripts/tune_alpha.py --n 13 --alphas 0.25,0.5,0.75,1,1.25 --out results/tune_n13
python scripts/tune_alpha.py --n 18 --alphas 0.25,0.5,0.75,1,1.25 --out results/tune_n18
python scripts/judge_vlm.py results/tune_n18/grid.csv --max-gpu-gb 9
python scripts/tune_alpha.py --select --out results/tune_n18                           # → alpha.json：α = 0.25
```

- 選法：success_strict 最高；只差 1 張以內算平手，平手時取背景 LPIPS 最小。
- n = 8 和 n = 13 的 alpha.json 是早期用 CLIP margin 選的，已不採用。
- eta 對照（`results/eta_check/`）：n = 8 改用隨機 DDIM（eta = 1）也救不回來，見 IMPLEMENTATION_NOTES 第 2.5 節。

### 2.2 Table 1

```bash
python scripts/run_table1.py --split final --out results/table1_final                                  # LDB n=8 α=0.5、BLD、BrushNet
python scripts/run_table1.py --split final --methods ldb --n 18 --alpha 0.5  --out results/table1_final_n18
python scripts/run_table1.py --split final --methods ldb --n 18 --alpha 0.25 --out results/table1_final_n18sel
python scripts/select_adaptive_n.py results/rq1_pilot results/adaptive_n.json                          # 依任務選 n（只看 pilot）
python scripts/run_table1.py --split final --methods ldb --n-map results/adaptive_n.json --out results/table1_final_adapt
# 每個資料夾：
python scripts/judge_vlm.py results/<dir>/rows.csv --max-gpu-gb 9
python scripts/clip_b_metrics.py results/<dir>                     # CLIP ViT-B/16 版 CS（和論文同尺度）
.venv_metrics/bin/python scripts/quality_metrics.py results/<dir>  # IR、HPS v2、LAION aesthetic
python scripts/summarize_table1.py results/<dir>
python scripts/report_table1.py                                    # → results/table1_report.md，和論文並排
```

- 依任務選 n 的規則：每個群組在 pilot 上，先找成功率和最佳格子差 1 張以內的格子，再取最小的 n，然後取成功率最高的，最後取背景 LPIPS 最小的。
- 選出的結果：attribute n = 18、α = 0.25；object 和 structural n = 18、α = 0.5；其他類型 n = 23、α = 0.75。
- **backbone 統一：** BLD 和 BrushNet 都用 DreamShaper 7。論文的 baseline 用各自的預設模型，所以 baseline 的絕對數字不會一樣，比較重點放在同一個 backbone 下的排序。

### 2.3 RQ1（Experiment I）

```bash
python scripts/run_rq1.py --split final --out results/rq1_final      # 200 張 × n ∈ {4,8,13,18,23} × α ∈ {0.25,...,1.25}
python scripts/judge_vlm.py results/rq1_final/rows.csv --max-gpu-gb 9
python scripts/analyze_rq1.py results/rq1_final                     # report.md + heatmap_success.png
```

pilot 也是同樣流程（30 張）。

**任務分組**（PIE-Bench 的 editing_type_id）：

| 組別 | 類型 | final 張數 |
|---|---|---|
| attribute | 6 顏色、7 材質、4 內容 | 96 |
| object | 1 換物件 | 72 |
| structural | 5 姿態 | 32 |

**編輯前就能算的描述子：**
- D1 = 1 − cos(CLIP_text(src), CLIP_text(tgt))
- D2 = 遮罩面積比
- D3 = 組別

**分析內容：**
- 每組在各個 n 和 α 下的成功率、CS-L、背景 LPIPS、延遲；
- 每張圖的「最小足夠 n」和整張格子的成功比例；
- 這些量和 D1／D2 的 Spearman 相關，以及跨組別的 Kruskal-Wallis 檢定；
- logistic regression：success ~ group + D1 + D2 + n + α，用 cluster-robust 標準誤（以每張圖分群）。

### 2.4 判斷器和人工標註

```bash
python scripts/review_server.py          # http://localhost:8765：並排看圖、篩選、標註（存到 results/human_labels.csv）
python scripts/judge_agreement.py        # → results/judge_agreement.md
```

主判準：`success_strict =（p_vlm ≥ 0.5）且（p_art < 0.5）且（dmask ≥ 0.1）`。判準怎麼來的、為什麼這樣定、人工驗證的結果，見 IMPLEMENTATION_NOTES 第 4 節。

### 2.5 收集報告

```bash
python scripts/make_report.py          # results/ → reports/（data、tables、fig）
```

## 3. 實際花費（RTX 4090，和其他人共用）

「純編輯時間」是各 CSV 的 `sec` 欄位加總，不含模型載入、反轉和指標計算。

| 步驟 | 圖片數 | 純編輯時間 | 整個工作的牆上時間（log 實測） |
|---|---|---|---|
| Table 1 final：LDB n=8、BLD、BrushNet | 1,860 | 19.3 分鐘（每張 0.24／0.67／0.96 秒） | – |
| Table 1 final：每一種 LDB 變體 | 620 | 約 5 分鐘（每張 0.47–0.56 秒） | 編輯＋CLIP 約 13 分鐘；VLM 判斷約 22 分鐘 |
| RQ1 pilot | 750 | 4.4 分鐘 | – |
| RQ1 final | 5,000 | 29.9 分鐘（每張 0.36 秒） | – |
| IR／HPS／AS、ViT-B CLIP（每個 Table 1 資料夾） | 620–1,860 | – | 各 1.5–2.5 分鐘 |

- 完整的 VLM 判斷（成功題正反各一次＋雜訊題）每張約 2.2 秒（`--max-gpu-gb 9`，約 10.5 GB 顯存），例如 620 張約 22 分鐘。以這個速度估，全部約 1 萬張圖判一次約 6 小時。
- 「–」是早期分好幾次跑、中途改過判斷器的工作，沒有單一的牆上時間可以引用。

## 4. 已知限制

- **判斷器：** RQ1 上和人工 κ = 0.82；Table 1 上 κ = 0.63，判斷器偏寬（只有誤判成功，沒有漏判）。人工標註沒開盲審，只有一位標註者。
- **tune 只有 20 張：** 選出的 α = 0.25 在 final 上比 α = 0.5 差，不穩定。
- **反轉方式：** 我們用 DDIM inversion，論文用 Direct Inversion；兩者在數學上等價的部分見 IMPLEMENTATION_NOTES。
- **硬體共用：** 計時數字是在有其他人同時使用 GPU 的情況下量的，秒數可能偏高；LDB n = 8 的 0.24 秒和論文 0.25 秒一致。
