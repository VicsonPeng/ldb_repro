# 測試：怎麼證明這份實作是對的

```bash
cd ldb_repro && conda activate ./.conda
CUDA_VISIBLE_DEVICES=1 python -m pytest tests -v -s -p no:cacheprovider -W ignore      # 約 1 分鐘
CUDA_VISIBLE_DEVICES=1 python -m pytest tests/test_8_vlm_judge.py -s -p no:cacheprovider  # 需要 10.5 GB（不到 17 GB 時自動部分放 CPU），單獨跑
```

**設計原則：** 盡量拿**獨立的參照**來對照，包括 diffusers 官方 pipeline、diffusers 的反轉 scheduler、torchmetrics，以及 PIE-Bench 官方的解碼程式；不只檢查程式碼和自己一致。演算法本身則從 `edit()` 回傳的快取 latent，逐條核對論文 Algorithm 2 的每一行。

**最近一次結果（2026-12-10，RTX 4090）：32 項全部通過**；其中 31 項一起跑，VLM 那一項單獨跑。

## [1] 取樣器與反轉 vs diffusers（`test_1_sampler_vs_diffusers.py`）

| 測試 | 證明什麼 | 實測 |
|---|---|---|
| `generate` vs `StableDiffusionPipeline` | 我們的 DDIM + CFG 迴圈等同官方 pipeline；`traj[i]` 就是第 i 步之後的 latent，沒有 off-by-one | 第 1、8、17、23、25 步的 latent 都一致；影像差 0.014/255 |
| `invert` vs `DDIMInverseScheduler` | 反轉公式和 timestep 對齊方式等同 diffusers 的實作 | 最大差 0.03（fp16 誤差） |
| index 慣例 | 從快取的 Z_r 開始跑到底能還原原圖，而且用正確 index 的誤差最小，r−1 和 r+1 都比較大 | r = 7、12、17，有沒有 CFG 都成立。正確 index 的誤差 0.05–0.10 |
| VAE 來回誤差 | 圖片經過 decode → encode 後 latent 會變 | 相對誤差 0.16。這解釋了真實影像大約 4/255 的重建誤差 |

## [2] 論文 Algorithm 2 逐行檢查（`test_2_algorithm2.py`）

| 論文 | 測試結果 |
|---|---|
| Z′_r = Z_r + α·√Var(Z_r)·ε′ ⊙ m | 和手算結果逐位元相同。遮罩外注入的噪聲剛好是 0；遮罩內的標準差除以 α·std(Z_r) = 0.996 |
| 只跑 n 步（r → N） | 用 hook 數 UNet 呼叫次數 = n（13 次）；所有 n 下，快取都從 r = N − n 開始 |
| 在 b 步：Z′_b ← Z′_b ⊙ m + Z_b ⊙ (1 − m) | 和公式誤差 0；遮罩外 Z′_b − Z_b = 0 |
| Eq. 3（α* 對應到 α） | 和手算一致，誤差 < 1e-6 |
| α = 0 而且 P′ = 來源 prompt | 輸出等於原圖，差異只有 fp16 進位 |

## [3] 論文描述的行為（`test_3_paper_behaviour.py`，每項平均 3 個 seed）

| 論文出處 | 預期 | 實測 |
|---|---|---|
| Fig. 12 | α 越大，遮罩內改變越多 | 20 → 22 → 36 → 68 → 80，Spearman 1.0 |
| Fig. 6 | n 越大（r 越早），改變越多 | 21 → 25 → 36 → 46 → 46（n = 18 之後飽和） |
| Fig. 7 | b 越晚，遮罩外越少被誤改 | 13.1 → 8.9 → 6.3 → 5.0，Spearman −1.0 |
| locality（latent） | b = N 時，遮罩外的 latent 完全不動 | 差異剛好是 0 |
| locality（像素） | 有效的 α 範圍內，遠處（40 px 外）幾乎不變 | 1.8 和 3.3/255（α = 0.25 和 0.5）。和 BLD 同一個量級 |
| Sec. 4 速度 | 耗時和 n 成線性；n = 8 約是完整重生成的 8/25 | R² = 1.000；n = 8 時 0.22 秒；比例 0.36 |
| 已知現象 | α 太大會讓整張圖偏色 | 遠處變化 2.6 → 6.0 → 8.1（α = 0.5、1.0、1.5） |

## [4] 指標（`test_4_metrics.py`）

- **CS vs torchmetrics `CLIPScore`：** 27.956 對 27.956、10.687 對 10.687，完全一致。
- **PSNR_bg vs torchmetrics：** 33.2257 對 33.2257，完全一致。
- **LPIPS_bg：** 兩張相同的圖 → 0；只改遮罩內 → 0；改遮罩外 → 3.66。也就是背景指標確實只看遮罩外。
- **CS-D：** 前後對調（圖和 prompt 同時對調）時值不變；沒有編輯時是 0。編輯沒變化時 margin = 0，判為不成功。

## [5] PIE-Bench 讀取器（`test_5_pie_bench_loader.py`，用合成資料，不需要真實資料集）

- **RLE 解碼：** 和官方 PnPInversion 評估程式的解碼結果逐像素相同，包含邊框規則，以及碰到緩衝區結尾的 run。
- **切分：** 總共 700 = 20 + 60 + 620。三個 split 不重疊、每次結果相同，而且每類固定 2 筆 tune、6 筆 pilot。
- **其他：** 括號清理正確；任務組別對應正確。

## [6] Baseline（`test_6_baselines.py`）

- **BLD：** 遮罩外和 VAE 重建只差 1.37/255；遮罩內改變 50.9/255。符合 BLD 的定義：遮罩外就是原圖的 latent。
- **BrushNet 權重：** 所有權重的 key 都完整載入，數值也和檔案一致。
- **BrushNet 分支有作用：** conditioning scale 1 對 0 的輸出相差 59.6/255。
- **BrushNet 背景：** 不做像素貼回時，遠處漂移 8.8/255。這是 BrushNet 本身的特性，論文 Table 1 裡 BN 的 LPIPS 也最差。開了 `blend=True` 之後，遮罩外完全不變。

## [7] 圖層 API（`test_7_layers_api.py`），也就是圖層系統依賴的語意

- **可重現：** 同樣的參數和 seed，輸出完全相同。
- **`apply_layers`：** 結果和手動一層一層串接完全相同。
- **快取重用：** 後一層會重用前一層的快取（不需要重新反轉），而且前一層的區域只漂移 3.3/255。
- **隱藏圖層：** 隱藏 L1 的結果，等於只套 L2，完全相同；L1 的編輯會消失。
- **重新反轉：** 後一層的 n 比較大時會自動重新反轉，並回報；前一層的區域漂移 3.5/255。

## [8] VLM 判斷器（`test_8_vlm_judge.py`）

| 案例 | P(success) |
|---|---|
| 乾淨的成功編輯（狗 → 貓，n = 23） | 0.50、0.56、0.51 |
| 沒有改變 | 0.37 |
| 碎片（confetti） | 0.34–0.37 |

排序正確，但成功案例只是剛好過 0.5，**邊際很窄**。所以門檻 0.5 要先在 tune split 上用人工標註校準，再正式使用，見 EXPERIMENTS.md 第 5 節。

## 測試過程中發現並記錄的事

1. **遠處像素會跟著變：** 遮罩外的 latent 完全不動，但 SD 的 VAE decoder 有 GroupNorm 和 self-attention，所以遮罩內內容改變時，遠處像素會跟著小幅變化。α 太大時，遮罩內的 latent 沒去噪乾淨（標準差 1.2–1.4，自然值約 0.72），就會造成整體偏色。這和碎片是同一個成因。
2. **25 步 DDIM 反轉本身不精確：** 還原誤差約 5–10%。我們的實作和 diffusers 一致，所以這是方法本身的限制。真實影像的背景誤差（約 4/255）來自這裡，加上 VAE 來回的誤差。
3. **α = 0 不代表沒有編輯：** 只要 P′ 和來源 prompt 不同，重新去噪就會改變遮罩內的內容。
