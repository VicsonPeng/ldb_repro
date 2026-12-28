# LDB 核心 API

這份文件說明圖層系統、編輯器和 RQ2／RQ3 實驗中要呼叫的介面。程式碼在 `ldb/editor.py`，全部經過 `tests/` 的測試驗證（說明見 `docs/TESTS.md`）。

## 1. 環境

```bash
cd ldb_repro && conda activate ./.conda          # 安裝方式見 README
python -m pytest tests -q -p no:cacheprovider -W ignore   # 約 1 分鐘，32 項測試，見 docs/TESTS.md
```

- **conda 環境：** repo 內的 `.conda/`（Python 3.11），安裝步驟見 README。套件版本見 `requirements.txt`。
- **模型：** 第一次執行時會自動下載到 `~/.cache/huggingface`。
- **GPU 是共用的：** 執行前用 `nvidia-smi` 看哪張卡有空，再設定 `CUDA_VISIBLE_DEVICES=0` 或 `1`。

| 元件 | GPU 記憶體 |
|---|---|
| `LDBEditor`（DreamShaper 7, fp16） | 約 2.6 GB |
| `BrushNetBaseline` | 約 +3 GB |
| CLIP 評估器 | 約 1.7 GB |
| VLM 判斷器（7B） | 全放 GPU 約 17 GB；`max_gpu_gb=9` 部分放 CPU 約 10.5 GB（分數相同，較慢） |

## 2. 最小範例

```python
import numpy as np
from ldb import LDBEditor, EditParams

ed = LDBEditor()                                   # DreamShaper 7 + DDIM，N = 25，512×512
base = ed.generate("photo of a beach", seed=0)     # 或 ed.invert(pil_image, "描述這張圖的 prompt")
mask = np.zeros((512, 512), np.float32); mask[250:340, 60:260] = 1   # 1 = 要編輯的區域

out = ed.edit(base, EditParams(mask=mask, prompt="a white sailing boat on the sea",
                               seed=3, strength=0.75, n=18))
out.image.save("boat.png"); print(out.info["sec"])
```

## 3. 型別

### `EditParams`：一個圖層或一筆畫

全部是純值，可以直接存成 JSON。`mask` 要另外存成 PNG 或 npy。

| 欄位 | 意義 | 預設 |
|---|---|---|
| `mask` | (H, W) float，值在 [0, 1]，1 = 編輯區。任何解析度都可以，內部會縮到 64×64 latent。 | 必填 |
| `prompt` | 編輯 prompt P′ | 必填 |
| `seed` | 圖層 seed S′。同一個 seed 加上同樣的參數，結果完全一樣。 | 0 |
| `strength` | 筆刷強度 α | 1.0 |
| `n` | 編輯步數。r = N − n，n 越大改變越多、也越慢。 | 8 |
| `b` | blending 步，None 代表 N − 2 = 23 | None |
| `guidance` | CFG scale | 7.5 |
| `negative_prompt` | 負向 prompt | "" |
| `strength_mode` | `"raw"`（α 直接使用）或 `"eq3"`（論文 Eq. 3，α* ∈ [0, 100]） | "raw" |
| `hard_mask` | 是否把 latent 遮罩二值化 | False |
| `eta` | 編輯那 n 步的 DDIM eta。0 = 確定性（預設，對應論文的 DDIM）；> 0 時每步的噪聲由 `seed` 產生 | 0.0 |

### `EditState`：一張圖和它的快取

| 欄位 | 意義 |
|---|---|
| `image` | PIL 512×512 |
| `traj` | `{i: Z_i}`，每個 latent 是 (1, 4, 64, 64) fp16，在 GPU 上，每個約 32 KB |
| `N` | 25 |
| `prompt` | 描述這張圖的 prompt，重新反轉時會用到 |
| `origin` | `"generate"`、`"invert"` 或 `"edit"` |
| `info` | 計時和參數，見第 5 節 |

快取內容依來源不同：
- 生成或反轉得到的 state 有完整軌跡 Z_0…Z_25。
- 編輯得到的 state 只有 i ≥ r 的 latent。這些就是論文說的「包含先前編輯的 cached latents」。

### `LDBEditor` 方法

| 方法 | 作用 |
|---|---|
| `generate(prompt, seed, guidance=7.5)` | 文生圖，快取完整軌跡 |
| `invert(image, prompt)` | 真實圖片做 DDIM 反轉，快取完整軌跡 |
| `edit(state, params)` | 對 `state` 套一筆 LDB 編輯，回傳新的 `EditState` |
| `apply_layers(base, [p1, p2, ...])` | 依序套用多個圖層，回傳每層之後的 state 列表 |
| `ensure_index(state, r)` | 內部用：`state` 缺少 Z_r 時，自動反轉它的圖片（論文 Sec. 3.3.1） |

`ldb/baselines.py` 另外提供 `full_regen(ed, state, prompt)`，也就是不用快取、從 Z_0 重新生成，給 RQ3 當「全部重算」的對照。

## 4. 圖層語意與實作方式

- **疊加方式：** 第 k 層編輯的是第 k−1 層的輸出（論文 Eq. 2）。`apply_layers` 就是這個迴圈。
- **建議的資料結構：** 保存 `layers: list[EditParams]`、`visible: list[bool]`，以及 `states[k]`（第 k 個可見圖層之後的 state）。
- **隱藏、刪除或修改第 i 層時：** 從 i 之前最後一個沒變的 state 開始，只要它在 i 之前；如果沒有就從 base 開始。然後對 i 之後所有可見圖層重新呼叫 `edit`。i 之前的 state 都不必重算。
- **什麼時候會重新反轉：** 後一層的 n 比前一層大（r 比較小）時，前一層輸出裡沒有 Z_r，`edit` 會自動反轉那張圖。這要多花約 0.6 秒，會記在 `info["reinverted"]` 和 `info["reinvert_sec"]`。RQ3 量重建成本時要把這段算進去。
- **實測的示範**（`scripts/demo_layers.py`，RTX 4090）：
  - 流程：base → L1 船 → L2 石頭 → 隱藏 L1 → 修改 L1。
  - 生成 0.87 秒；L1 0.47 秒（n = 18）；L2 0.35 秒（n = 13）。
  - 隱藏 L1 後重建 L2：0.35 秒。修改 L1 後重建 L1 和 L2：0.81 秒。

![demo](img/demo_layers.png)

## 5. `info` 欄位（RQ3 計時用）

| 來源 | 欄位 |
|---|---|
| `generate` | `sec`、`seed`、`guidance` |
| `invert` | `sec` |
| `edit` | `sec`：只算這次編輯，從注入噪聲到 decode，有做 CUDA 同步，等同論文的 time per edit |
| `edit` | `r`、`b`、`alpha`（實際使用的 α）、`reinverted`、`reinvert_sec`、`params` |

計時注意事項：
- 第一次呼叫有 warm-up 成本，正式計時前先跑一次丟掉。
- 參考數字（RTX 4090）：n = 8 時每次編輯 0.24 秒（Table 1 final 620 張平均），論文報告 0.25 秒。

## 6. 參數建議（依 RQ1 final 結果，200 張 × 25 種設定）

| 用途 | 參數 | RQ1 成功率（strict） | 每次秒數 |
|---|---|---|---|
| **預設** | **n = 18，α = 0.5** | 0.46 | 0.48 |
| 成功率優先 | n = 23，α = 0.5 | 0.60 | 0.60 |
| 想要更快 | n = 13，α = 0.5–0.75 | 0.25–0.26 | 0.35 |
| n = 8（論文 Table 1 的設定） | 最多 0.20（α = 0.75） | | 0.23 |

- α 越大越容易失敗；α > 1 時遮罩內常變成彩色碎片（confetti），和論文 Fig. 12 描述的現象一致。
- 遮罩面積越大越難成功（RQ1 logistic regression 顯著）。
- 換物件最容易，改顏色、材質最難：Table 1 中 n = 18 時換物件 0.64、改顏色 0.34（各類型見 reports/tables/table1_success_by_type.md）。
- 編輯器 UI 的 α 滑桿建議範圍 0–1.25，n 的選項建議 {8, 13, 18, 23}，預設 n = 18。
- 完整數字見 [reports/README.md](../reports/README.md) 第 3 節。
