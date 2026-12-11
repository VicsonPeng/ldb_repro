# Layered Diffusion Brushes 重現（ICCV 2025）

重現 Gholami & Xiao, *Layered Diffusion Brushes*（ICCV 2025, arXiv 2405.00313）。論文沒有公開程式碼，這裡是從頭實作的版本。

- **A 組（已完成）：** 核心演算法、給 B 組的 API、baseline（BLD、BrushNet）、評估指標、Table 1 與 RQ1 的實驗腳本。
- **B 組（接手）：** 圖層管理、編輯器 UI、MagicBrush 資料、圖層操作案例、RQ2、RQ3。

> **B 組請照這份 README 由上往下做：** 安裝 → 跑測試確認環境沒問題 → 跑示範 → 讀 [docs/API.md](docs/API.md) → 開始寫圖層系統。

---

## 1. 安裝（第一次，約 15 分鐘）

需求：Linux、NVIDIA GPU（≥ 8 GB 即可跑編輯；VLM 判斷器需要約 17 GB）、CUDA 12.x 驅動、conda（Miniconda 即可）。

```bash
git clone <這個 repo 的網址> ldb_repro
cd ldb_repro
conda create -p ./.conda python=3.11 -y      # 環境建在 repo 裡的 .conda/（已被 .gitignore 排除）
conda activate ./.conda
pip install -r requirements.txt              # torch 2.6.0（CUDA 12.4 版）+ diffusers 0.32.2 等，版本全部固定
```

- 之後每次開新 terminal 都要先 `cd ldb_repro && conda activate ./.conda`。下面所有指令都假設你在 repo 根目錄、環境已啟用。
- 模型（DreamShaper 7、CLIP、BrushNet、Qwen2.5-VL）第一次用到時會自動下載到 `~/.cache/huggingface`，總共約 25 GB；只用 `LDBEditor` 的話約 2 GB。
- **GPU 是共用的：** 執行前先 `nvidia-smi` 看哪張卡有空，再 `export CUDA_VISIBLE_DEVICES=0`（或 1）。

## 2. 確認環境沒問題（約 1–2 分鐘）

```bash
python -m pytest tests -q -p no:cacheprovider -W ignore
```

應該看到 **31 passed, 1 skipped**（被跳過的是 VLM 測試，GPU 剩不到 17 GB 時會自動跳過）。
這 32 項測試把我們的實作逐項對照 diffusers、torchmetrics 和 PIE-Bench 官方程式碼，每項在證明什麼見 [docs/TESTS.md](docs/TESTS.md)。
**只要有任何一項 failed，先不要往下做，回報 A 組。**

## 3. 跑圖層示範（約 30 秒）

```bash
python scripts/demo_layers.py
```

流程：生成海灘 → 圖層 1 加船 → 圖層 2 加石頭 → 隱藏圖層 1 → 修改圖層 1（改成紅色漁船）。結果存在 `out/demo_layers/`，終端機會印出每一步的秒數。應該長這樣：

![demo](docs/img/demo_layers.png)

這支腳本只有 30 行，就是 B 組圖層系統要做的事情的最小版本，建議先讀懂它。

## 4. 最小用法

```python
import numpy as np
from ldb import LDBEditor, EditParams

ed = LDBEditor()                                         # DreamShaper 7 + DDIM，N = 25 步，512×512，fp16
base = ed.generate("photo of a beach", seed=0)           # 文生圖；真實照片用 ed.invert(pil_image, "描述這張圖的 prompt")

mask = np.zeros((512, 512), np.float32)
mask[250:340, 60:260] = 1                                # 1 = 要編輯的區域，0 = 保持不變

L1 = EditParams(mask=mask, prompt="a white sailing boat on the sea", seed=3, strength=0.75, n=18)
out = ed.edit(base, L1)                                  # 回傳新的 EditState，base 本身不會被改動
out.image.save("boat.png")
print(out.info["sec"], out.info["reinverted"])           # 這次編輯花的秒數；有沒有觸發重新反轉

states = ed.apply_layers(base, [L1, L2])                 # 多個圖層依序疊加（L2 也是一個 EditParams），回傳每層之後的 state
```

完整的參數表、`info` 計時欄位、圖層語意、隱藏／刪除／修改圖層時該從哪裡重算，全部在 **[docs/API.md](docs/API.md)**。

## 5. B 組要做的事，以及可以直接用的東西

| B 組工作 | 直接用 | 說明 |
|---|---|---|
| 圖層管理（新增、隱藏、刪除、修改、重排） | `LDBEditor.edit`、`apply_layers`、`EditState` | 建議資料結構和重算規則見 API.md 第 4 節。重新反轉是自動的，不用自己處理。 |
| 編輯器 UI | 同上；`gradio` 已在 requirements 裡 | α 滑桿建議 0–1.5；n 選項建議 {4, 8, 13, 18, 23}（API.md 第 6 節） |
| MagicBrush 資料（IoU ≥ 0.10 判定重疊） | `ldb/pie_bench.py` 可以當讀取器的寫法參考 | 資料放 `data/MagicBrush/`（不進 git，見 [data/README.md](data/README.md)） |
| RQ2、≥ 20 個圖層操作案例 | `ldb.metrics.Evaluator` | **評估必須用同一份程式碼**，數字才能和 A 組的 Table 1 比較 |
| RQ3（快取 vs 全部重算的成本） | `ldb.baselines.full_regen`；`info["sec"]`、`info["reinvert_sec"]` | 計時前先跑一次 warm-up 丟掉；重新反轉的時間要算進重建成本 |
| 編輯是否成功 | `ldb.vlm_judge.EditJudge`，或 `scripts/judge_vlm.py` 批次跑 CSV | 需要約 17 GB GPU，建議先把圖存下來，最後一次判斷 |

評估器的用法：

```python
from ldb.metrics import Evaluator
ev = Evaluator()
m = ev(src_img, edit_img, mask, src_prompt, tgt_prompt)
# m 的欄位：CS, CS_L, CS_D, LPIPS_bg（×100）, PSNR_bg, margin, success
```

### 兩組共用的固定設定（不要改）

| 項目 | 值 |
|---|---|
| Backbone | `Lykon/dreamshaper-7`，fp16，512×512 |
| Scheduler | DDIM，eta = 0，N = 25，CFG = 7.5 |
| 反轉 | DDIM inversion（論文用 Direct Inversion，差異見 IMPLEMENTATION_NOTES.md） |
| Seed | 每個圖層自己的 `seed`；同參數 + 同 seed → 結果完全相同 |
| 指標 | `ldb/metrics.py`（CLIP ViT-L/14、LPIPS squeeze、PSNR），兩組都用這份 |
| 硬體 | RTX 4090；計時數字都以這張卡為準 |

如果真的需要改核心（`ldb/editor.py`、`ldb/metrics.py`），請先跟 A 組說，改完要確認 `pytest` 全部還是通過。

## 6. 目錄

```
ldb/
  editor.py            LDBEditor / EditParams / EditState：生成、反轉、快取 Z_r 和 Z_b、筆刷編輯、圖層串接
  baselines.py         BLD（同 backbone）、full_regen（RQ3 的「全部重算」對照）
  brushnet_baseline.py BrushNet（同 backbone，程式碼取自 IOPaint，Apache-2.0，見 brushnet_src/LICENSE）
  metrics.py           CS / CS-L / CS-D / 背景 LPIPS 與 PSNR / CLIP margin
  vlm_judge.py         編輯成功判斷（Qwen2.5-VL-7B）
  pie_bench.py         PIE-Bench 讀取器與固定切分（tune 20 / pilot 60 / final 620）
  datasets.py          資料集入口（pie；toy 只用來測試腳本）
scripts/
  demo_layers.py       給 B 組的圖層示範
  tune_alpha.py        A：在 tune split 上選 α
  run_table1.py        A：Table 1，LDB vs BLD vs BrushNet
  run_rq1.py           A：Experiment I，n × α × 任務類型
  judge_vlm.py         對任何結果 CSV 補上 VLM 判斷（A、B 都可用）
  summarize_table1.py  A：彙整 Table 1
  analyze_rq1.py       A：RQ1 的表格、熱度圖、統計檢定
tests/                 32 項測試（docs/TESTS.md）
docs/
  API.md               ★ B 組必讀：介面、圖層語意、計時欄位、參數經驗值
  IMPLEMENTATION_NOTES.md  論文沒寫清楚的地方怎麼決定、baseline 和指標的定義、VLM 校準
  TESTS.md             每項測試證明什麼、實測數字
  EXPERIMENTS_A.md     A 組實驗的執行步驟與預估時間
data/                  資料集（不進 git）
out/, results/         輸出（不進 git，可重新產生）
```

建議 B 組的程式放在新的資料夾（例如 `layers/`、`ui/`、`scripts/b_*.py`），不要改動 `ldb/` 裡的檔案，這樣兩組不會衝突。

## 7. 進度與已知限制

- [x] 編輯 pipeline：每次編輯 0.23 秒（n = 8，RTX 4090），論文報告 0.25 秒。
- [x] API、圖層串接、自動重新反轉、計時欄位；32 項測試通過。
- [x] BLD 和 BrushNet baseline、評估指標、VLM 判斷器。
- [x] Table 1、α 調參、RQ1 腳本，已在 toy 資料上從頭到尾跑通。
- [ ] PIE-Bench 原始資料申請中（官方 Google 表單）。拿到後 A 組跑 Table 1 和 RQ1，結果會補進 `results/` 和這份 README。

已知限制（細節見 [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md)）：

- **α 太大或 n 太小會出現彩色碎片（confetti）。** 加入或替換物件時 n = 8 常常改不動，用 n = 13–18、α = 0.5–0.75 比較穩。
- **α 很大時遮罩外也會有輕微色偏**（約 3–8/255）。latent 層級的遮罩外是完全不變的，色偏來自 VAE decoder，是方法本身的性質。
- **真實照片經過反轉再重建，背景誤差約 4/255**（DDIM 反轉的固有誤差），背景 LPIPS 可能比論文的 1.91 差。
- **VLM 判斷器的成功分數貼近門檻 0.5**，要用人工標註校準（EXPERIMENTS_A.md 有說明）。
