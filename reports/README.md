# 單次編輯結果：Table 1 與 RQ1（2026-12-13 完成）

這個資料夾收齊了單次編輯所有實驗的**數據、統計表、圖表和範例圖**，會進 git。原始輸出在 `results/`（約 3 GB，不進 git），每張圖片的路徑都記錄在 `reports/data/` 的 CSV 裡（`img`、`src_img` 欄位，從 repo 根目錄算起的相對路徑）。

整個資料夾由 `python scripts/make_report.py` 從 `results/` 重新產生；實驗本身怎麼跑見 [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)。

## 1. 結論

1. **照論文設定（n = 8、α = 0.5）在 PIE-Bench 上重現不出論文的編輯效果。** 背景保留和速度都和論文一致（背景 LPIPS 2.08、每次 0.24 秒；論文 1.91、0.25 秒），但編輯幾乎沒發生：strict 成功率 8%，ImageReward 13.6（論文 86.0），CLIP 方向分數 8.4（論文 16.7）。
2. **把 n 提高到 18 之後 LDB 才能用，但仍輸給同 backbone 的 BLD 和 BrushNet。** LDB 最好的兩個設定成功率約 0.49–0.50，BLD 0.68、BrushNet 0.70。
3. **RQ1：成功率主要由 n 決定。** 在 cluster-robust logistic regression 中，n 的係數 +0.17／步（z = 17.7）；α 越大越差（−0.61，z = −4.3）；遮罩面積越大越差（D2，−2.0，z = −4.8）。prompt 語意距離 D1 不顯著（p = 0.12）。各組在 n = 23 時才到 0.52–0.69。
4. **依任務選 n 沒有比固定 n = 18 好**（0.495 對 0.490），因為在 pilot 上三個群組都選到 n = 18。
5. **判斷器可信度：** 人工標註和 `success_strict` 在 RQ1 上 κ = 0.82（84 張），在 Table 1 上 κ = 0.63（43 張），判斷器偏寬（只有誤判成功，沒有漏判）。在那 43 張上，人工判的成功率 BLD 0.50、BrushNet 0.80、LDB n = 8 0.14，「LDB 輸給 baseline」的結論在人工標註下一樣成立，差距更大。

## 1.5 為什麼 LDB 輸這麼多？逐一排除的可能原因

| 可能原因 | 怎麼檢查 | 結果 |
|---|---|---|
| **實作和論文不同** | 逐句對照論文 LaTeX 原始碼（docs/IMPLEMENTATION_NOTES.md 第 2.5 節）；反轉方式對照 Direct Inversion 官方程式碼；eta、Eq. 3 的 W 都實測過 | 已知差異都測過，都不影響「n = 8 改不動」。**論文自己的 PIE-Bench 輸出圖和我們 n = 18 的結果幾乎一樣**（下圖，老鼠 → 豬連構圖都相同），代表演算法本身重現正確 |
| **backbone 用錯** | 論文附錄寫 DreamShaper 7 + DDIM | 相同；上圖也印證 |
| **prompt 不同** | 論文範例標的是短詞（"pig"），我們用整句描述。pilot 60 張改用方括號內的短詞重跑 | **不是原因**：n = 8 成功率完全一樣（0.067 對 0.067），n = 18 反而略差（0.55 → 0.48）。[tables/prompt_phrase_test.md](tables/prompt_phrase_test.md) |
| **判斷方式不對** | 人工標註（RQ1 κ 0.82）；改看不靠判斷器的指標 | **不是原因**：CLIP 方向分數（CS_D_B）n = 8 只有 8.4，論文 16.7；ImageReward 13.6，論文 86.0。遮罩內平均變化量 dmask：LDB n = 8 為 0.077，BLD 0.263，就是沒改到 |
| **量測方法有誤** | 同一套程式量 baseline，看是否和論文同尺度 | **不是原因**：我們 BLD、BrushNet 的 CS_B 32.2–32.3、CS_D_B 16.5–16.6，和論文的 31.4–31.5、16.9–17.2 同尺度 |
| **論文 Table 1 用的 n 不是 8** | 論文第 4 節原文只說 "Inference times … with N = 25 for baseline methods and n = 8 for LDB"，品質數字用的設定只寫 "default editing settings" | **最可能的解釋。** 論文的範例圖對得上我們的 n = 18、對不上 n = 8；論文自己的 r 消融實驗也說 r = 12（n = 13）的 HPS 最好 |

另外兩點：
- **論文自己的 Table 1 裡，LDB 的文字對齊本來就是三者最低**：CS_D 16.74，BLD 17.22，BrushNet 16.88。LDB 的優勢是背景保留、影像品質（IR、AS）和速度，不是編輯成功率。我們的結果在「編輯強度輸給 baseline」這點和論文方向一致，只是差距大很多。
- **論文的 baseline IR 比我們低很多**（BLD 50.7 對 73.9）。論文的 baseline 用各自的預設模型，我們統一換成 DreamShaper 7，baseline 變強了，所以 LDB 在 IR 上的優勢也消失了。

![paper vs ours](fig/paper_vs_ours.jpg)

圖中 8 張是論文附錄（arXiv LaTeX 原始碼 `figures/pie/`）裡的 PIE-Bench 例子，全部在我們的 final split 裡。由 `scripts/compare_paper.py` 產生。

## 2. Table 1（PIE-Bench final split，620 張）

全部用 DreamShaper 7 作為 backbone。IR、HPS ×100；CS_B 系列用 CLIP ViT-B/16（和論文同尺度）；LPIPS ×100 只算背景；sec 是在 RTX 4090 上每次編輯的秒數。

| 方法 | IR ↑ | HPS ↑ | AS ↑ | LPIPS_bg ↓ | PSNR_bg ↑ | CS_B ↑ | CS_L_B ↑ | CS_D_B ↑ | success_vlm | **success_strict** | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BLD | 73.94 | 27.88 | 5.81 | 2.06 | 44.92 | 32.20 | 29.75 | 16.56 | 0.698 | **0.681** | 0.67 |
| BrushNet | 82.50 | 28.03 | 5.96 | 3.29 | 42.81 | 32.33 | 29.24 | 16.48 | 0.708 | **0.703** | 0.96 |
| LDB n=8, α=0.5（論文設定） | 13.58 | 27.29 | 5.70 | 2.08 | 45.45 | 30.29 | 26.82 | 8.45 | 0.421 | **0.081** | 0.24 |
| LDB n=18, α=0.5 | 67.78 | 27.88 | 5.78 | 2.28 | 44.75 | 31.82 | 28.82 | 14.62 | 0.655 | **0.490** | 0.48 |
| LDB n=18, α=0.25（tune 選出） | 65.78 | 27.91 | 5.89 | 2.14 | 44.94 | 31.71 | 28.66 | 14.26 | 0.621 | **0.371** | 0.47 |
| LDB 依任務選 n（RQ1 pilot 選出） | 65.77 | 27.76 | 5.58 | 2.56 | 44.21 | 31.88 | 29.14 | 14.81 | 0.635 | **0.495** | 0.56 |
| *論文 BrushNet* | *72.77* | *26.66* | *6.17* | *8.67* | – | *31.50* | *22.80* | *16.88* | – | – | *7.51* |
| *論文 BLD* | *50.68* | *26.36* | *6.11* | *4.19* | – | *31.35* | *22.78* | *17.22* | – | – | *1.47* |
| *論文 LDB* | *86.02* | *26.60* | *6.51* | *1.91* | – | *31.66* | *22.76* | *16.74* | – | – | *0.25* |

- 論文的 PSNR（172–185）不是標準 dB 值，不比較。論文沒有成功率指標。
- CS 和 CS_D 用 ViT-B/16 時尺度和論文對得上。CS_L 例外：論文約 22.8，我們的 ViT-B 版 27–30，反而 ViT-L 版（22.1–25.1）比較接近。我們的 CS-L 定義是「編輯後影像乘上遮罩再算 CLIP 分數」（docs/IMPLEMENTATION_NOTES.md 第 4 節）；論文沒寫細節，差距原因無法確認。
- 論文的 baseline 用各自的預設模型，我們統一用 DreamShaper 7，所以 baseline 的絕對數字不同；重點看同一 backbone 下的排序。
- ViT-L/14 版的 CS／CS_L／CS_D 在 [tables/table1_report.md](tables/table1_report.md)。
- 依任務選 n 的設定：attribute n = 18、α = 0.25；object 和 structural n = 18、α = 0.5；其他類型 n = 23、α = 0.75（`data/adaptive_n.json`）。

![Table 1 metrics](fig/table1_metrics.png)

**各編輯類型的 strict 成功率**（[tables/table1_success_by_type.md](tables/table1_success_by_type.md)）：

| 類型 | 張數 | BLD | BrushNet | LDB n=8 | LDB n=18 α=.5 | LDB n=18 α=.25 | LDB 依任務 |
|---|---|---|---|---|---|---|---|
| add_object | 72 | 0.64 | 0.69 | 0.06 | 0.39 | 0.22 | 0.49 |
| change_attribute_color | 32 | 0.84 | 0.88 | 0.06 | 0.34 | 0.31 | 0.31 |
| change_attribute_content | 32 | 0.53 | 0.63 | 0.09 | 0.44 | 0.31 | 0.31 |
| change_attribute_material | 32 | 0.56 | 0.56 | 0.13 | 0.31 | 0.19 | 0.19 |
| change_attribute_pose | 32 | 0.66 | 0.63 | 0.06 | 0.44 | 0.34 | 0.44 |
| change_background | 72 | 0.86 | 0.88 | 0.04 | 0.42 | 0.24 | 0.58 |
| change_object | 72 | 0.65 | 0.69 | 0.17 | 0.64 | 0.57 | 0.64 |
| change_style | 72 | 0.53 | 0.50 | 0.01 | 0.40 | 0.19 | 0.21 |
| delete_object | 72 | 0.71 | 0.64 | 0.03 | 0.54 | 0.49 | 0.71 |
| random | 132 | 0.72 | 0.80 | 0.13 | 0.63 | 0.53 | 0.59 |
| **全部** | 620 | 0.68 | 0.70 | 0.08 | 0.49 | 0.37 | 0.50 |

LDB 最接近 baseline 的是換物件（change_object，0.64 對 0.65–0.69）；差最多的是改顏色（0.34 對 0.84–0.88）。

**範例**：每種編輯類型取 final split 的第 2 張，6 種方法並排。

![Table 1 examples](fig/table1_examples.jpg)

## 3. RQ1：需要幾步編輯（n）、多強的雜訊（α）

200 張（attribute 96、object 72、structural 32），每張跑 n ∈ {4, 8, 13, 18, 23} × α ∈ {0.25, 0.5, 0.75, 1.0, 1.25}，共 5,000 張。主判準 `success_strict`。完整報告：[tables/rq1_final_report.md](tables/rq1_final_report.md)；pilot（30 張，750 張圖）：[tables/rq1_pilot_report.md](tables/rq1_pilot_report.md)。

**全部 200 張的成功率：**

| n \ α | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 |
|---|---|---|---|---|---|
| 4 | 0.00 | 0.04 | 0.06 | 0.04 | 0.02 |
| 8 | 0.04 | 0.12 | 0.20 | 0.11 | 0.06 |
| 13 | 0.18 | 0.25 | 0.26 | 0.18 | 0.14 |
| 18 | 0.41 | 0.46 | 0.43 | 0.32 | 0.18 |
| 23 | 0.56 | **0.60** | 0.58 | 0.52 | 0.38 |

![RQ1 success vs n](fig/rq1_success_vs_n.png)

![RQ1 heatmap](fig/rq1_final_heatmap_success.png)

**統計：**
- 39 / 200 張在整個格子裡從來沒成功過。
- 「最小足夠 n」的中位數：attribute 18、object 15.5、structural 13。組間差異不顯著（Kruskal-Wallis p = 0.48）。
- 格子成功比例在組間有差（Kruskal-Wallis H = 7.62，p = 0.022），和遮罩面積 D2 負相關（Spearman −0.22，p = 0.002）；和 D1 無關（p = 0.23）。
- Logistic regression（以每張圖分群的 robust SE）：

| 變數 | 係數 | SE | p |
|---|---|---|---|
| group = object（相對 attribute） | +0.50 | 0.22 | 0.026 |
| group = structural | +0.51 | 0.28 | 0.068 |
| D1（prompt 語意距離） | +2.36 | 1.53 | 0.12 |
| D2（遮罩面積比） | −2.01 | 0.42 | < 0.001 |
| n | +0.173 | 0.010 | < 0.001 |
| α | −0.61 | 0.14 | < 0.001 |

**範例（同一張圖的整個 n × α 格子）：**
- object：[fig/rq1_example_object_111000000008.jpg](fig/rq1_example_object_111000000008.jpg)（猴子 → 人：n ≤ 8 沒改，α ≥ 1 變碎片，n = 23、α ≤ 0.75 最好）
- attribute：[fig/rq1_example_attribute_412000000003.jpg](fig/rq1_example_attribute_412000000003.jpg)
- structural：[fig/rq1_example_structural_512000000003.jpg](fig/rq1_example_structural_512000000003.jpg)

## 4. 判斷器和人工標註的一致性

[tables/judge_agreement.md](tables/judge_agreement.md)，腳本 `scripts/judge_agreement.py`，標註在 `data/human_labels.csv`。

| 資料 | 張數 | CLIP margin κ | VLM v2 κ | strict κ | strict 一致率 |
|---|---|---|---|---|---|
| RQ1 final | 84 | 0.21 | 0.77 | **0.82** | 0.93 |
| Table 1 final | 43 | 0.40 | 0.45 | 0.63 | 0.81 |
| tune | 43 | 0.09 | 0.51 | −0.09 | 0.84 |

- Table 1 上判斷器說成功、人工判失敗的有 8 張：BLD 4、LDB 3、BrushNet 1；沒有判斷器說失敗、人工判成功的。圖在 [fig/judge_disagreements_table1.jpg](fig/judge_disagreements_table1.jpg)。
- 2026-12-14 複查後 BLD id 19、20 改判成功，id 10 維持失敗；上面是複查後的數字。
- 限制：標註時沒開盲審；只有一位標註者；Table 1 那 43 張是連續 id（8–23，全是 random 類型），不是隨機抽樣；tune 是定 dmask 門檻用的資料，不算獨立驗證。

## 5. 調參（tune split，20 張）

| 資料 | n | 選出的 α | 選法 | 備註 |
|---|---|---|---|---|
| `data/tune__alpha.json` | 8 | 1.25 | CLIP margin | 舊判準，已不採用：n = 8 在任何 α 都幾乎改不動或變碎片 |
| `data/tune_n13__alpha.json` | 13 | 0.75 | CLIP margin | 舊判準，只作參考 |
| `data/tune_n18__alpha.json` | 18 | 0.25 | success_strict 最大，平手取背景 LPIPS 最小 | 用在 Table 1「n=18, α=0.25」那一列；在 final 上反而比 α = 0.5 差（0.37 對 0.49），tune 只有 20 張，選擇不穩 |

eta = 1（隨機 DDIM）在 n = 8 也救不回來，結果在 `data/eta_check__grid.csv`。

## 6. 檔案索引

### data/（每張圖一列）

| 檔案 | 內容 | 列數 | 圖片位置（`results/` 底下） |
|---|---|---|---|
| `table1_final__rows.csv` | Table 1 final：BLD、BrushNet、LDB n=8 α=0.5 | 1,860 | `table1_final/{bld,brushnet,ldb}/<id>.png`，原圖 `table1_final/source/<id>.png` |
| `table1_final_n18__rows.csv` | LDB n=18 α=0.5 | 620 | `table1_final_n18/ldb/<id>.png` |
| `table1_final_n18sel__rows.csv` | LDB n=18 α=0.25 | 620 | `table1_final_n18sel/ldb/<id>.png` |
| `table1_final_adapt__rows.csv` | LDB 依任務選 n | 620 | `table1_final_adapt/ldb/<id>.png` |
| `table1_pilot*__rows.csv` | 同上三種，pilot split（60 張） | 180 / 60 / 60 | `table1_pilot*/…` |
| `rq1_final__rows.csv` | RQ1 final | 5,000 | `rq1_final/img/<id>/n<n>_a<α>.jpg`，原圖 `source.png` |
| `rq1_pilot__rows.csv` | RQ1 pilot | 750 | `rq1_pilot/img/<id>/…` |
| `tune__grid.csv`、`tune_n13__grid.csv`、`tune_n18__grid.csv` | α 調參（n = 8 / 13 / 18） | 140 / 100 / 100 | `tune*/img/<id>/a<α>.jpg` |
| `eta_check__grid.csv` | eta 對照 | 320 | `eta_check/img/…` |
| `human_labels.csv` | 人工標註（S／F／U） | 197 | `key` 欄位就是圖片路徑 |
| `adaptive_n.json` | 依任務選 n 的設定 | – | – |

**主要欄位：** `id`（PIE-Bench id）、`type`／`group`（編輯類型／RQ1 群組）、`n`、`alpha`、`sec`（編輯秒數）、`CS`／`CS_L`／`CS_D`（CLIP ViT-L/14 ×100）、`CS_B`／`CS_L_B`／`CS_D_B`（ViT-B/16）、`LPIPS_bg`（×100）、`PSNR_bg`、`IR`／`HPS`／`AS`、`margin`／`success`（CLIP margin 判準）、`p_vlm`（VLM 成功機率）、`p_art`（雜訊機率）、`dmask`（遮罩內平均變化量）、`success_vlm`、`success_strict` =（p_vlm ≥ 0.5 且 p_art < 0.5 且 dmask ≥ 0.1）。

### tables/、fig/

| 檔案 | 內容 |
|---|---|
| `tables/table1_report.md`、`.csv` | Table 1 全部欄位（含 ViT-L 版 CLIP）和論文並排 |
| `tables/table1_success_by_type.md` | 各編輯類型的成功率 |
| `tables/rq1_final_report.md`、`rq1_pilot_report.md` | RQ1 完整分析 |
| `tables/judge_agreement.md` | 人工 vs 自動判斷 |
| `fig/table1_metrics.png` | Table 1 四項指標長條圖 |
| `fig/table1_examples.jpg` | 10 種編輯類型 × 6 種方法 |
| `fig/rq1_success_vs_n.png` | RQ1 成功率對 n（α = 0.5、最佳 α） |
| `fig/rq1_final_heatmap_success.png`、`rq1_pilot_heatmap_success.png` | 各群組 n × α 熱度圖 |
| `fig/rq1_example_*.jpg` | 每個群組一張圖的完整 n × α 格子 |
| `fig/judge_disagreements_table1.jpg` | Table 1 判斷器和人工不一致的圖 |
| `fig/paper_vs_ours.jpg` | 論文附錄的 PIE-Bench 輸出 vs 我們的輸出（8 張） |
| `tables/prompt_phrase_test.md` | 編輯 prompt 用整句 vs 只用短詞（pilot） |

想看任何一張圖：`python scripts/review_server.py`，開 http://localhost:8765，選實驗即可並排瀏覽、篩選。
